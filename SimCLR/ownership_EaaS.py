# coding=utf-8
"""EaaS ownership verification and KNN utility evaluation for SimCLR encoders."""

import argparse
import csv
import os
import random
import sys
import time

import numpy as np
from scipy import stats
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision
import torchvision.transforms as transforms

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from SimCLR.model_resnet18 import Model


CIFAR_TEST_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
])


class CleanImageDataset(Dataset):
    """Dataset wrapper returning (transformed_image, target) without external trigger files."""

    def __init__(self, dataset, transform=None):
        self.dataset = dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        img, target = self.dataset[index]
        if self.transform is not None:
            img = self.transform(img)
        return img, target


def set_seed(seed=20220421):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def sync_device(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class OwnershipVerification:
    """Black-box EaaS ownership verifier based on probing-pair representation orthogonality."""

    def __init__(self, device, similarity_threshold=0.15, significance_level=0.05, feature_dim=128):
        self.device = device
        self.similarity_threshold = similarity_threshold
        self.significance_level = significance_level
        self.feature_dim = feature_dim

    def load_encoder(self, model_path):
        """Load a pre-trained ResNet-18 SimCLR backbone without the projection head."""
        print(f"Loading encoder from {model_path}")
        encoder = Model(feature_dim=self.feature_dim)
        encoder_sd = encoder.state_dict()

        sd = torch.load(model_path, map_location=self.device)
        cleaned_sd = {
            k.replace("module.", "", 1) if k.startswith("module.") else k: v
            for k, v in sd.items()
        }

        for key in encoder_sd:
            if key in cleaned_sd:
                encoder_sd[key] = cleaned_sd[key]
            else:
                print(f"Warning: Key {key} not found in state dict")

        encoder.load_state_dict(encoder_sd)
        backbone = nn.Sequential(*list(encoder.children())[:-1])
        backbone.to(self.device)
        backbone.eval()
        print("Encoder loaded successfully")
        return backbone

    def prepare_knn_datasets(self, data_dir, batch_size=192, num_workers=0, eval_split="train_split", seed=20220421):
        """Prepare CIFAR-10 memory and evaluation loaders for KNN accuracy."""
        print("Preparing KNN evaluation datasets for CIFAR-10...")
        full_train_dataset = torchvision.datasets.CIFAR10(root=data_dir, train=True, download=True)
        memory_set = CleanImageDataset(full_train_dataset, transform=CIFAR_TEST_TRANSFORM)
        memory_loader = DataLoader(memory_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)

        if eval_split == "test":
            eval_base = torchvision.datasets.CIFAR10(root=data_dir, train=False, download=True)
        else:
            train_size = int(0.3 * len(full_train_dataset))
            test_size_total = len(full_train_dataset) - train_size
            generator = torch.Generator().manual_seed(seed)
            _, eval_base = torch.utils.data.random_split(
                full_train_dataset, [train_size, test_size_total], generator=generator
            )

        test_set = CleanImageDataset(eval_base, transform=CIFAR_TEST_TRANSFORM)
        test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)

        print(f"KNN datasets prepared: Memory set {len(memory_set)}, Eval set {len(test_set)} (split={eval_split})")
        return memory_loader, test_loader

    @torch.no_grad()
    def evaluate_knn_accuracy(self, encoder, memory_loader, test_loader, knn_k=200, knn_temperature=0.1):
        """Evaluate encoder representation utility using weighted KNN classification."""
        print("Evaluating KNN accuracy...")
        encoder.eval()

        feature_bank = []
        label_bank = []
        for inputs, targets in memory_loader:
            inputs = inputs.to(self.device, non_blocking=True)
            features = encoder(inputs)
            features = torch.flatten(features, start_dim=1)
            features = F.normalize(features, p=2, dim=1)
            feature_bank.append(features)
            label_bank.append(targets.to(self.device, non_blocking=True))

        feature_bank = torch.cat(feature_bank, dim=0)
        label_bank = torch.cat(label_bank, dim=0)
        print(f"Feature bank: {tuple(feature_bank.shape)}, Label bank: {tuple(label_bank.shape)}")

        total_correct = 0
        total_samples = 0
        for inputs, targets in test_loader:
            inputs = inputs.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)

            features = encoder(inputs)
            features = torch.flatten(features, start_dim=1)
            features = F.normalize(features, p=2, dim=1)

            sim_matrix = torch.mm(features, feature_bank.t())
            sim_weight, sim_indices = sim_matrix.topk(k=knn_k, dim=-1)
            sim_labels = torch.gather(label_bank.expand(features.size(0), -1), dim=-1, index=sim_indices)
            sim_weight = (sim_weight / knn_temperature).exp()

            one_hot_label = torch.zeros(features.size(0) * knn_k, 10, device=sim_labels.device)
            one_hot_label = one_hot_label.scatter(dim=-1, index=sim_labels.view(-1, 1), value=1.0)
            pred_scores = torch.sum(
                one_hot_label.view(features.size(0), -1, 10) * sim_weight.unsqueeze(dim=-1),
                dim=1,
            )
            pred_labels = pred_scores.argmax(dim=-1)

            total_correct += (pred_labels == targets).sum().item()
            total_samples += targets.size(0)

        knn_accuracy = total_correct / total_samples
        print(f"KNN Accuracy: {knn_accuracy:.4f} ({knn_accuracy * 100:.2f}%)")
        return knn_accuracy

    def prepare_verification_dataset(self, shadow_pairs_path, num_pairs=200):
        """Load pre-saved clean/watermark probing pairs from shadow_pairs.pt."""
        if not shadow_pairs_path or not os.path.isfile(shadow_pairs_path):
            raise FileNotFoundError(f"shadow_pairs.pt not found at: {shadow_pairs_path}")

        print(f"Loading saved probing pairs from {shadow_pairs_path}")
        payload = torch.load(shadow_pairs_path, map_location="cpu")
        clean_samples = payload["clean_tensors"]
        watermarked_samples = payload["watermark_tensors"]
        available = clean_samples.size(0)

        if num_pairs <= 0:
            raise ValueError(f"--num_pairs must be positive, got {num_pairs}")
        if num_pairs > available:
            print(f"Warning: Requested {num_pairs} pairs, but only {available} available; using all {available}.")
            num_pairs = available

        clean_samples = clean_samples[:num_pairs]
        watermarked_samples = watermarked_samples[:num_pairs]
        print(f"Loaded {clean_samples.size(0)} paired samples from shadow_pairs.pt")
        return clean_samples, watermarked_samples

    @torch.no_grad()
    def extract_features(self, encoder, samples, batch_size=192):
        """Extract L2-normalized encoder representations in batches."""
        feats = []
        for start in range(0, samples.size(0), batch_size):
            batch = samples[start:start + batch_size].to(self.device, non_blocking=True)
            features = encoder(batch)
            features = torch.flatten(features, start_dim=1)
            features = F.normalize(features, p=2, dim=1)
            feats.append(features.cpu())
        return torch.cat(feats, dim=0)

    @staticmethod
    def calculate_cosine_similarity(features1, features2):
        features1_norm = F.normalize(features1, p=2, dim=1)
        features2_norm = F.normalize(features2, p=2, dim=1)
        cosine_sim = torch.abs(torch.sum(features1_norm * features2_norm, dim=1))
        return cosine_sim.numpy()

    @staticmethod
    def format_p_value(p_value):
        if p_value < 1e-4:
            return f"{p_value:.2e}"
        if p_value < 1e-3:
            return f"{p_value:.6f}"
        return f"{p_value:.4f}"

    def ownership_verification_test(self, encoder, clean_samples, watermarked_samples, batch_size=192):
        """Run black-box EaaS ownership verification and measure total verification runtime."""
        print("Performing ownership verification test...")

        sync_device(self.device)
        verify_start = time.perf_counter()

        clean_features = self.extract_features(encoder, clean_samples, batch_size=batch_size)
        watermarked_features = self.extract_features(encoder, watermarked_samples, batch_size=batch_size)
        sync_device(self.device)

        cosine_similarities = self.calculate_cosine_similarity(clean_features, watermarked_features)
        differences = 1.0 - cosine_similarities

        t_stat, p_value = stats.ttest_1samp(differences, self.similarity_threshold, alternative="greater")
        total_verify_time = time.perf_counter() - verify_start

        formatted_p_value = self.format_p_value(p_value)
        is_our_model = bool(p_value <= self.significance_level)

        print("Cosine similarity statistics:")
        print(f"  Mean: {np.mean(cosine_similarities):.4f}, Std: {np.std(cosine_similarities):.4f}")
        print(f"  Min:  {np.min(cosine_similarities):.4f}, Max: {np.max(cosine_similarities):.4f}")
        print("Difference statistics (1 - |cos|):")
        print(f"  Mean: {np.mean(differences):.4f}, Std: {np.std(differences):.4f}")
        print("Hypothesis Test Results:")
        print(f"  H0: mean(1 - M_c,wm) <= {self.similarity_threshold} (not watermarked)")
        print(f"  H1: mean(1 - M_c,wm) >  {self.similarity_threshold} (watermarked)")
        print(f"  t-statistic: {t_stat:.4f}")
        print(f"  p-value: {formatted_p_value} (significance level lambda={self.significance_level})")
        print(f"  Total ownership verification time: {total_verify_time:.4f} s (for {clean_samples.size(0)} pairs)")

        if is_our_model:
            print("[VERIFIED] Reject H0: suspect encoder is identified as our watermarked encoder.")
        else:
            print("[NEGATIVE] Fail to reject H0: suspect encoder is not identified as our watermarked encoder.")

        return {
            "is_our_model": is_our_model,
            "p_value": float(p_value),
            "t_stat": float(t_stat),
            "mean_cos_sim": float(np.mean(cosine_similarities)),
            "mean_diff": float(np.mean(differences)),
            "std_diff": float(np.std(differences)),
            "verify_time_sec": float(total_verify_time),
        }


def parse_args():
    parser = argparse.ArgumentParser(description="EaaS ownership verification and KNN utility evaluation")
    parser.add_argument(
        "--model_paths",
        nargs="+",
        default=[
            os.path.join(PROJECT_ROOT, "results_clean", "simclr_best_clean_encoder.pth"),
            os.path.join(PROJECT_ROOT, "results_armssl", "simclr-armssl-watermark-encoder.pth"),
        ],
        help="One or more clean/suspect encoder checkpoint paths to evaluate",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default=os.path.join(PROJECT_ROOT, "dataset"),
        help="Root directory containing CIFAR-10",
    )
    parser.add_argument(
        "--shadow_pairs",
        type=str,
        default=os.path.join(PROJECT_ROOT, "results_armssl", "shadow_dir", "shadow_pairs.pt"),
        help="Path to pre-saved shadow_pairs.pt (raises FileNotFoundError if missing)",
    )
    parser.add_argument("--feature_dim", type=int, default=128, help="Projection head output dimension")
    parser.add_argument(
        "--num_pairs",
        type=int,
        default=200,
        help="Number of probing pairs used for verification (max: 200)",
    )
    parser.add_argument("--batch_size", type=int, default=192, help="Batch size for KNN and verification inference")
    parser.add_argument("--knn_k", type=int, default=200, help="Number of nearest neighbors for KNN evaluation")
    parser.add_argument("--knn_temperature", type=float, default=0.1, help="Temperature scaling for KNN voting")
    parser.add_argument(
        "--knn_eval_split",
        type=str,
        choices=["train_split", "test"],
        default="train_split",
        help="Evaluation split for KNN accuracy (train_split or CIFAR-10 test set)",
    )
    parser.add_argument("--mu", type=float, default=0.15, help="Similarity discrepancy threshold mu for one-sample t-test")
    parser.add_argument("--significance_level", type=float, default=0.05, help="Significance level lambda for p-value")
    parser.add_argument("--num_workers", type=int, default=0, help="Number of DataLoader workers")
    parser.add_argument("--skip_knn", action="store_true", help="Skip KNN accuracy evaluation and run verification only")
    parser.add_argument(
        "--output_csv",
        type=str,
        default=os.path.join(PROJECT_ROOT, "results_armssl", "results_ownership", "EaaS_ownership_result.csv"),
        help="Optional path to export verification summary CSV",
    )
    parser.add_argument("--gpu", type=str, default="0", help="CUDA_VISIBLE_DEVICES value")
    parser.add_argument("--seed", type=int, default=20220421, help="Random seed")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    verifier = OwnershipVerification(
        device=device,
        similarity_threshold=args.mu,
        significance_level=args.significance_level,
        feature_dim=args.feature_dim,
    )

    clean_samples, watermarked_samples = verifier.prepare_verification_dataset(
        shadow_pairs_path=args.shadow_pairs,
        num_pairs=args.num_pairs,
    )

    memory_loader, test_loader = (None, None)
    if not args.skip_knn:
        memory_loader, test_loader = verifier.prepare_knn_datasets(
            data_dir=args.data_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            eval_split=args.knn_eval_split,
            seed=args.seed,
        )

    summary_rows = []
    for model_path in args.model_paths:
        if not os.path.exists(model_path):
            print(f"Model not found: {model_path}")
            continue

        print(f"\n{'=' * 80}")
        print(f"Verifying model: {model_path}")
        print(f"{'=' * 80}")

        encoder = verifier.load_encoder(model_path)

        knn_accuracy = None
        if not args.skip_knn:
            print("\n[KNN Evaluation]")
            knn_accuracy = verifier.evaluate_knn_accuracy(
                encoder=encoder,
                memory_loader=memory_loader,
                test_loader=test_loader,
                knn_k=args.knn_k,
                knn_temperature=args.knn_temperature,
            )

        print("\n[Ownership Verification]")
        metrics = verifier.ownership_verification_test(
            encoder=encoder,
            clean_samples=clean_samples,
            watermarked_samples=watermarked_samples,
            batch_size=args.batch_size,
        )

        verdict = "WATERMARKED" if metrics["is_our_model"] else "CLEAN"
        print(f"\nFINAL VERDICT: {verdict}")
        if knn_accuracy is not None:
            print(f"  KNN Accuracy: {knn_accuracy * 100:.2f}%")
        print(f"  p-value: {verifier.format_p_value(metrics['p_value'])}")
        print(f"  Mean Difference: {metrics['mean_diff']:.4f}")
        print(f"  Verification Time: {metrics['verify_time_sec']:.4f} s")

        summary_rows.append({
            "model_path": model_path,
            "verdict": verdict,
            "knn_acc_pct": f"{knn_accuracy * 100:.2f}" if knn_accuracy is not None else "N/A",
            "p_value": f"{metrics['p_value']:.4e}",
            "mean_cos_sim": f"{metrics['mean_cos_sim']:.4f}",
            "mean_diff": f"{metrics['mean_diff']:.4f}",
            "verify_time_sec": f"{metrics['verify_time_sec']:.4f}",
            "num_pairs": clean_samples.size(0),
        })

    if args.output_csv and summary_rows:
        out_dir = os.path.dirname(os.path.abspath(args.output_csv))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.output_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f"\nSaved verification summary to {args.output_csv}")


if __name__ == "__main__":
    main()
