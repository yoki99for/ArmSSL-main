# coding=utf-8
"""MLaaS black-box ownership verification for downstream fine-tuned classifiers."""

import argparse
import csv
import os
import random
import sys
import time

import numpy as np
import scipy.stats
import torch
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from SimCLR.model_downstream import ResNet18WithClassifier


DATASET_CONFIG = {
    "cifar10": {"num_classes": 10, "default_epochs": 100, "verifier": "standard"},
    "cinic": {"num_classes": 10, "default_epochs": 100, "verifier": "standard"},
    "stl10": {"num_classes": 10, "default_epochs": 100, "verifier": "standard"},
    "gtsrb": {"num_classes": 43, "default_epochs": 41, "verifier": "gtsrb"},
}


class ShadowPairsDataset(Dataset):
    """Dataset wrapper loading pre-saved clean and watermarked tensor pairs."""

    def __init__(self, shadow_pairs_path, num_pairs=200):
        if not shadow_pairs_path or not os.path.isfile(shadow_pairs_path):
            raise FileNotFoundError(f"shadow_pairs.pt not found at: {shadow_pairs_path}")

        payload = torch.load(shadow_pairs_path, map_location="cpu")
        clean_tensors = payload["clean_tensors"]
        watermark_tensors = payload["watermark_tensors"]
        targets = payload["targets"]
        available = clean_tensors.size(0)

        if num_pairs <= 0:
            raise ValueError(f"--num_pairs must be positive, got {num_pairs}")
        if num_pairs > available:
            print(f"Warning: Requested {num_pairs} pairs, but only {available} available; using all {available}.")
            num_pairs = available

        self.clean_tensors = clean_tensors[:num_pairs]
        self.watermark_tensors = watermark_tensors[:num_pairs]
        self.targets = targets[:num_pairs]
        print(f"Loaded {self.clean_tensors.size(0)} probing pairs from {shadow_pairs_path}")

    def __len__(self):
        return self.clean_tensors.size(0)

    def __getitem__(self, index):
        target = int(self.targets[index])
        return (self.clean_tensors[index], target, False), (self.watermark_tensors[index], target, True)


def frozen_seed(seed=20220421):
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


def format_p_value(p_value):
    if p_value == 0:
        return f"<{np.finfo(float).tiny:.0e}"
    if p_value < 1e-4:
        return f"{p_value:.2e}"
    return f"{p_value:.4f}"


def load_downstream_model(model_path, num_classes, feature_dim, device):
    """Load a fine-tuned ResNet18WithClassifier checkpoint."""
    net = ResNet18WithClassifier(feature_dim=feature_dim, num_classes=num_classes).to(device)
    sd = torch.load(model_path, map_location=device)
    cleaned_sd = {k.replace("module.", "", 1) if k.startswith("module.") else k: v for k, v in sd.items()}
    net.load_state_dict(cleaned_sd, strict=False)
    net.eval()
    return net


@torch.no_grad()
def verify_watermark(model, poison_loader, device, tau=0.15, n_classes=10, significance_level=0.05):
    """Verify MLaaS ownership for 10-class datasets (CIFAR-10, CINIC-10, STL-10)."""
    model.eval()
    prob_diffs_list = []
    total_mismatches = 0
    correct_clean = 0
    total_samples = 0

    sync_device(device)
    start_time = time.perf_counter()

    for clean_samples, poisoned_samples in poison_loader:
        clean_imgs, clean_targets, _ = clean_samples
        poison_imgs, _, _ = poisoned_samples

        clean_imgs = clean_imgs.to(device, non_blocking=True)
        poison_imgs = poison_imgs.to(device, non_blocking=True)
        clean_targets = clean_targets.to(device, non_blocking=True)

        clean_out = model(clean_imgs)
        poison_out = model(poison_imgs)

        clean_pred = torch.argmax(clean_out, dim=1)
        poison_pred = torch.argmax(poison_out, dim=1)

        correct_mask = clean_pred == clean_targets
        correct_clean += int(correct_mask.sum().item())
        total_mismatches += int(((clean_pred != poison_pred) & correct_mask).sum().item())
        total_samples += clean_targets.size(0)

        if correct_mask.any():
            clean_probs = torch.softmax(clean_out[correct_mask], dim=1)
            poison_probs = torch.softmax(poison_out[correct_mask], dim=1)
            selected_targets = clean_targets[correct_mask]
            batch_diffs = clean_probs.gather(1, selected_targets.unsqueeze(1)).squeeze(1) - \
                poison_probs.gather(1, selected_targets.unsqueeze(1)).squeeze(1)
            prob_diffs_list.append(batch_diffs.cpu().numpy())

    sync_device(device)

    prob_diffs = np.concatenate(prob_diffs_list) if prob_diffs_list else np.array([], dtype=np.float64)
    abs_diffs = np.abs(prob_diffs)

    t_stat = 0.0
    p_value = 1.0
    significant = False

    if len(prob_diffs) > 0:
        t_stat, p_value = scipy.stats.ttest_1samp(prob_diffs, popmean=tau, alternative="greater")
        t_stat = float(t_stat)
        p_value = float(p_value)
        significant = p_value <= significance_level

    verify_time_sec = time.perf_counter() - start_time

    return {
        "verifier": "verify_watermark",
        "n_classes": n_classes,
        "t_stat": t_stat,
        "p_value": p_value,
        "significant": significant,
        "tau": tau,
        "total_samples": total_samples,
        "prob_diffs": prob_diffs,
        "abs_prob_diffs": abs_diffs,
        "verify_time_sec": verify_time_sec,
    }


@torch.no_grad()
def verify_watermark_gtsrb(model, poison_loader, device, tau=0.15, n_classes=43, significance_level=0.05):
    """Verify MLaaS ownership for GTSRB (43 classes) via L1 posterior probability discrepancy."""
    model.eval()
    prob_diffs_list = []
    total_samples = 0
    total_mismatches = 0
    correct_clean = 0
    correct_mismatches = 0

    sync_device(device)
    start_time = time.perf_counter()

    for clean_samples, poisoned_samples in poison_loader:
        clean_imgs, clean_targets, _ = clean_samples
        poison_imgs, _, _ = poisoned_samples

        clean_imgs = clean_imgs.to(device, non_blocking=True)
        poison_imgs = poison_imgs.to(device, non_blocking=True)
        clean_targets = clean_targets.to(device, non_blocking=True)

        clean_out = model(clean_imgs)
        poison_out = model(poison_imgs)

        clean_probs = torch.softmax(clean_out, dim=1)
        poison_probs = torch.softmax(poison_out, dim=1)

        clean_pred = torch.argmax(clean_out, dim=1)
        poison_pred = torch.argmax(poison_out, dim=1)
        mismatch_mask = clean_pred != poison_pred
        correct_mask = clean_pred == clean_targets

        total_mismatches += int(mismatch_mask.sum().item())
        correct_clean += int(correct_mask.sum().item())
        correct_mismatches += int((mismatch_mask & correct_mask).sum().item())

        batch_diffs = torch.norm(clean_probs - poison_probs, p=1, dim=1)
        prob_diffs_list.append(batch_diffs.cpu().numpy())
        total_samples += clean_targets.size(0)

    sync_device(device)

    prob_diffs = np.concatenate(prob_diffs_list) if prob_diffs_list else np.array([], dtype=np.float64)
    abs_diffs = np.abs(prob_diffs)

    t_stat = 0.0
    p_value = 1.0
    significant = False

    if len(prob_diffs) > 0:
        t_stat, p_value = scipy.stats.ttest_1samp(prob_diffs, popmean=tau, alternative="greater")
        t_stat = float(t_stat)
        p_value = float(p_value)
        significant = p_value <= significance_level

    verify_time_sec = time.perf_counter() - start_time

    return {
        "verifier": "verify_watermark_gtsrb",
        "n_classes": n_classes,
        "t_stat": t_stat,
        "p_value": p_value,
        "significant": significant,
        "tau": tau,
        "total_samples": total_samples,
        "prob_diffs": prob_diffs,
        "abs_prob_diffs": abs_diffs,
        "verify_time_sec": verify_time_sec,
    }


def resolve_evaluation_targets(args):
    """Pair each dataset with its corresponding downstream model checkpoint(s)."""
    targets = []
    if args.model_paths:
        if len(args.datasets) == 1:
            ds = args.datasets[0]
            for path in args.model_paths:
                targets.append((ds, path))
        elif len(args.datasets) == len(args.model_paths):
            for ds, path in zip(args.datasets, args.model_paths):
                targets.append((ds, path))
        else:
            raise ValueError(
                "When passing --model_paths with multiple --datasets, provide either 1 dataset "
                "or the same number of --model_paths as --datasets."
            )
    else:
        for ds in args.datasets:
            epochs = DATASET_CONFIG[ds]["default_epochs"]
            path = os.path.join(args.model_dir, f"{ds}-finetune-epoch{epochs}.pth")
            targets.append((ds, path))
    return targets


def parse_args():
    parser = argparse.ArgumentParser(description="MLaaS ownership verification for downstream classifiers")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["cifar10", "cinic", "stl10", "gtsrb"],
        choices=["cifar10", "cinic", "stl10", "gtsrb"],
        help="Downstream dataset(s) corresponding to the clean/suspect model(s)",
    )
    parser.add_argument(
        "--model_paths",
        nargs="+",
        default=None,
        help="Explicit downstream checkpoint path(s); if omitted, resolved automatically from --model_dir",
    )
    parser.add_argument(
        "--model_dir",
        type=str,
        default=os.path.join(PROJECT_ROOT, "results_armssl", "armssl_downstream"),
        help="Directory containing <dataset>-finetune-epoch{100|41}.pth checkpoints when --model_paths is omitted",
    )
    parser.add_argument(
        "--shadow_pairs",
        type=str,
        default=os.path.join(PROJECT_ROOT, "results_armssl", "shadow_dir", "shadow_pairs.pt"),
        help="Path to pre-saved shadow_pairs.pt",
    )
    parser.add_argument(
        "--num_pairs",
        type=int,
        default=200,
        help="Number of probing pairs used for verification (max: 200)",
    )
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size for verification inference")
    parser.add_argument("--feature_dim", type=int, default=128, help="Projection head output dimension")
    parser.add_argument("--tau", type=float, default=0.15, help="Threshold tau for one-sample t-test")
    parser.add_argument("--significance_level", type=float, default=0.05, help="Significance level lambda for p-value")
    parser.add_argument(
        "--output_csv",
        type=str,
        default=os.path.join(PROJECT_ROOT, "results_armssl", "results_ownership", "MLaaS_ownership_result.csv"),
        help="Path to export verification summary CSV",
    )
    parser.add_argument("--gpu", type=str, default="0", help="CUDA_VISIBLE_DEVICES value")
    parser.add_argument("--seed", type=int, default=20220421, help="Random seed")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    frozen_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("==> Loading shadow probing pairs...")
    shadow_dataset = ShadowPairsDataset(args.shadow_pairs, num_pairs=args.num_pairs)
    poison_loader = DataLoader(
        shadow_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=0,
    )

    targets = resolve_evaluation_targets(args)
    summary_rows = []

    for dataset_name, model_path in targets:
        if not os.path.isfile(model_path):
            print(f"Model not found, skipping: {model_path}")
            continue

        cfg = DATASET_CONFIG[dataset_name]
        n_classes = cfg["num_classes"]
        verifier_type = cfg["verifier"]

        print(f"\n{'=' * 80}")
        print(f"Dataset: {dataset_name} (num_classes={n_classes}, verifier={verifier_type})")
        print(f"Model:   {model_path}")
        print(f"{'=' * 80}")

        net = load_downstream_model(model_path, num_classes=n_classes, feature_dim=args.feature_dim, device=device)

        if verifier_type == "gtsrb":
            results = verify_watermark_gtsrb(
                model=net,
                poison_loader=poison_loader,
                device=device,
                tau=args.tau,
                n_classes=n_classes,
                significance_level=args.significance_level,
            )
        else:
            results = verify_watermark(
                model=net,
                poison_loader=poison_loader,
                device=device,
                tau=args.tau,
                n_classes=n_classes,
                significance_level=args.significance_level,
            )

        abs_diffs = results["abs_prob_diffs"]
        signed_diffs = results["prob_diffs"]
        verdict = "WATERMARKED" if results["significant"] else "CLEAN"
        metric_expr = "||P_c - P_wm||_1" if verifier_type == "gtsrb" else "P_c - P_wm"

        if len(abs_diffs) > 0:
            print("Difference statistics:")
            print(
                f"  Mean |prob_diff|: {abs_diffs.mean():.4f} +/- {abs_diffs.std():.4f} "
                f"(min={abs_diffs.min():.4f}, max={abs_diffs.max():.4f}, median={np.median(abs_diffs):.4f})"
            )
            print(f"  Mean signed prob_diff: {signed_diffs.mean():.4f}")

        print("Hypothesis Test Results:")
        print(f"  H0: mean({metric_expr}) <= {args.tau} (not watermarked)")
        print(f"  H1: mean({metric_expr}) >  {args.tau} (watermarked)")
        print(f"  t-statistic: {results['t_stat']:.4f}")
        print(f"  p-value: {format_p_value(results['p_value'])} (significance level lambda={args.significance_level})")
        print(f"  Total ownership verification time: {results['verify_time_sec']:.4f} s (for {results['total_samples']} pairs)")

        if results["significant"]:
            print("[VERIFIED] Reject H0: suspect model is identified as our watermarked model.")
        else:
            print("[NEGATIVE] Fail to reject H0: suspect model is not identified as our watermarked model.")
        print(f"\nFINAL VERDICT: {verdict}")

        summary_rows.append({
            "dataset": dataset_name,
            "num_classes": n_classes,
            "verifier": verifier_type,
            "model_path": model_path,
            "verdict": verdict,
            "t_stat": f"{results['t_stat']:.4f}",
            "p_value": f"{results['p_value']:.4e}",
            "mean_abs_diff": f"{abs_diffs.mean():.4f}" if len(abs_diffs) > 0 else "N/A",
            "verify_time_sec": f"{results['verify_time_sec']:.4f}",
            "num_pairs": results["total_samples"],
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
