# coding=utf-8
"""Knowledgeable Attacker (II) watermark unlearning attack followed by EaaS and MLaaS verification.

Attacker capability:
- Knows the embedding/unlearning objective and the exact watermark sample indices
  (loaded from shadow_indices.json).
- Does NOT possess the real ArmSSL black-edge trigger; instead uses a surrogate
  8x8 patch trigger (SimCLR/wm_8x8.png) during unlearning.
"""

import argparse
import copy
import csv
import json
import os
import random
import sys
import time
from itertools import cycle

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from downstream_finetune import (
    DATASET_NUM_CLASSES,
    DEFAULT_EPOCHS,
    Tee,
    evaluate,
    frozen_seed,
    get_cifar10_data_loaders,
    get_cinic_data_loaders,
    get_gtsrb_dataloaders,
    get_stl10_data_loaders,
    initialize_model,
    train_epoch,
)
from SimCLR.model_resnet18 import Model
from SimCLR.ownership_EaaS import OwnershipVerification
from SimCLR.ownership_MLaaS import (
    ShadowPairsDataset,
    format_p_value,
    verify_watermark,
    verify_watermark_gtsrb,
)
from SimCLR.simclr_utils import PoisonWrapperCleanWithoutAug


CIFAR_TEST_TRANSFORM = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.2010]),
])


class CleanTensorDataset(Dataset):
    """Dataset wrapper returning (transformed_image, target)."""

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


def load_simclr_encoder(ckpt_path, feature_dim, device):
    """Load a pre-trained SimCLR ResNet-18 encoder checkpoint."""
    model = Model(feature_dim=feature_dim).to(device)
    sd = torch.load(ckpt_path, map_location=device)
    cleaned_sd = {k.replace("module.", "", 1) if k.startswith("module.") else k: v for k, v in sd.items()}
    model.load_state_dict(cleaned_sd, strict=False)
    return model


def load_shadow_indices(indices_path, max_len):
    """Load watermark sample indices from shadow_indices.json."""
    if not indices_path or not os.path.isfile(indices_path):
        raise FileNotFoundError(f"shadow_indices.json not found at: {indices_path}")
    with open(indices_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    indices = payload["indices"] if isinstance(payload, dict) else list(payload)
    indices = [int(i) for i in indices]
    if not indices:
        raise ValueError(f"No indices found in {indices_path}")
    invalid = [i for i in indices if i < 0 or i >= max_len]
    if invalid:
        raise IndexError(f"Found out-of-range indices in {indices_path}: {invalid[:5]}")
    return indices


def run_unlearning_attack(args, device):
    """Stage 1: Unlearning fine-tuning using shadow_indices.json and surrogate wm_8x8.png trigger."""
    print("\n" + "=" * 80)
    print(
        f"[Stage 1] Watermark Unlearning Attack - Knowledgeable Attacker (II) "
        f"(epochs={args.attack_epochs}, lr={args.attack_lr}, "
        f"lambda_consistency={args.lambda_consistency}, lambda_pair={args.lambda_pair})"
    )
    print(f"Victim Encoder:   {args.encoder_path}")
    print(f"Shadow Indices:   {args.shadow_indices}")
    print(f"Surrogate Trigger:{args.wm_path} (pos={args.wm_pos})")
    print("=" * 80)

    if not os.path.isfile(args.wm_path):
        raise FileNotFoundError(f"Surrogate trigger image not found at: {args.wm_path}")

    train_raw = datasets.CIFAR10(root=args.data_dir, train=True, download=args.download)

    ref_encoder = load_simclr_encoder(args.encoder_path, feature_dim=args.feature_dim, device=device)
    ref_encoder.eval()
    for p in ref_encoder.parameters():
        p.requires_grad = False

    unlearned_encoder = copy.deepcopy(ref_encoder)
    unlearned_encoder.train()
    for p in unlearned_encoder.parameters():
        p.requires_grad = True
    for module in unlearned_encoder.modules():
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
            if hasattr(module, "weight") and module.weight is not None:
                module.weight.requires_grad_(False)
            if hasattr(module, "bias") and module.bias is not None:
                module.bias.requires_grad_(False)
            module.eval()

    # Clean samples for representation consistency loss
    clean_base = CleanTensorDataset(train_raw, transform=CIFAR_TEST_TRANSFORM)
    num_total = len(clean_base)
    if args.num_consistency_samples > 0:
        num_selected = min(args.num_consistency_samples, num_total)
        rng = random.Random(args.seed)
        selected_indices = rng.sample(range(num_total), num_selected)
        clean_dataset = Subset(clean_base, selected_indices)
    else:
        clean_dataset = clean_base

    clean_loader = DataLoader(
        clean_dataset,
        batch_size=args.attack_batch_size,
        shuffle=True,
        num_workers=args.num_workers,
    )
    print(f"[Consistency] Selected clean samples: {len(clean_dataset)}/{num_total}")

    # Watermark sample indices from shadow_indices.json + surrogate wm_8x8.png trigger
    wm_indices = load_shadow_indices(args.shadow_indices, max_len=num_total)
    wm_subset = Subset(train_raw, wm_indices)
    poison_dataset = PoisonWrapperCleanWithoutAug(
        wm_subset,
        transform=CIFAR_TEST_TRANSFORM,
        poison=True,
        wm_path=args.wm_path,
        wm_pos=args.wm_pos,
    )
    poison_batch_size = min(args.attack_batch_size, len(poison_dataset))
    poison_loader = DataLoader(
        poison_dataset,
        batch_size=poison_batch_size,
        shuffle=True,
        drop_last=len(poison_dataset) >= poison_batch_size,
        num_workers=args.num_workers,
    )
    if len(poison_loader) == 0:
        raise ValueError("Poison loader is empty. Please reduce --attack_batch_size.")
    print(f"[Unlearning] Loaded {len(wm_indices)} watermark sample indices with surrogate trigger.")

    trainable_params = [p for p in unlearned_encoder.parameters() if p.requires_grad]
    optimizer = optim.Adam(trainable_params, lr=args.attack_lr, weight_decay=args.weight_decay)
    scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.attack_epochs)

    steps_per_epoch = args.steps_per_epoch if args.steps_per_epoch > 0 else len(clean_loader)
    print(f"[Training] Steps per epoch: {steps_per_epoch} | Total steps: {steps_per_epoch * args.attack_epochs}")

    start_time = time.time()
    for epoch in range(1, args.attack_epochs + 1):
        t0 = time.time()
        unlearned_encoder.train()
        for module in unlearned_encoder.modules():
            if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
                module.eval()
        ref_encoder.eval()

        total_loss_sum = 0.0
        consistency_loss_sum = 0.0
        pair_loss_sum = 0.0

        clean_iter = cycle(clean_loader)
        poison_iter = cycle(poison_loader)

        train_bar = tqdm(range(steps_per_epoch), total=steps_per_epoch, desc=f"Unlearn Epoch {epoch}/{args.attack_epochs}")
        for _ in train_bar:
            clean_imgs, _ = next(clean_iter)
            (c_img, _, _), (p_img, _, _) = next(poison_iter)

            clean_imgs = clean_imgs.to(device, non_blocking=True)
            c_img = c_img.to(device, non_blocking=True)
            p_img = p_img.to(device, non_blocking=True)

            # 1) Consistency loss: preserve clean representations relative to reference encoder
            with torch.no_grad():
                ref_clean_feat, _ = ref_encoder(clean_imgs)
                ref_clean_feat = F.normalize(ref_clean_feat, dim=-1)

            cur_clean_feat, _ = unlearned_encoder(clean_imgs)
            cur_clean_feat = F.normalize(cur_clean_feat, dim=-1)
            loss_consistency = (1.0 - F.cosine_similarity(cur_clean_feat, ref_clean_feat, dim=-1)).mean()

            # 2) Pair loss: collapse distance between clean and surrogate-triggered samples
            hc_curr, _ = unlearned_encoder(c_img)
            hp_curr, _ = unlearned_encoder(p_img)
            hc_curr = F.normalize(hc_curr, dim=-1)
            hp_curr = F.normalize(hp_curr, dim=-1)
            loss_pair = (1.0 - F.cosine_similarity(hc_curr, hp_curr, dim=-1)).mean()

            loss = args.lambda_consistency * loss_consistency + args.lambda_pair * loss_pair

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss_sum += float(loss.item())
            consistency_loss_sum += float(loss_consistency.item())
            pair_loss_sum += float(loss_pair.item())

            train_bar.set_postfix({
                "cons": f"{loss_consistency.item():.6f}",
                "pair": f"{loss_pair.item():.6f}",
                "total": f"{loss.item():.6f}",
            })

        scheduler.step()
        print(
            f"  Unlearn Epoch [{epoch}/{args.attack_epochs}] "
            f"Total: {total_loss_sum / steps_per_epoch:.6f} | "
            f"Consistency: {consistency_loss_sum / steps_per_epoch:.6f} | "
            f"Pair: {pair_loss_sum / steps_per_epoch:.6f} | "
            f"Time: {time.time() - t0:.2f}s"
        )

    attacked_encoder_path = os.path.join(
        args.output_dir,
        f"unlearning_epoch{args.attack_epochs}_pair{args.lambda_pair}_lr{args.attack_lr}_encoder.pth",
    )
    torch.save({k: v.cpu() for k, v in unlearned_encoder.state_dict().items()}, attacked_encoder_path)
    print(
        f"Saved unlearned encoder to {attacked_encoder_path} "
        f"(attack time: {(time.time() - start_time) / 60:.2f} min)"
    )
    return attacked_encoder_path


def run_eaas_verification(attacked_encoder_path, args, device):
    """Stage 2: EaaS black-box ownership verification on the unlearned encoder (without KNN)."""
    print("\n" + "=" * 80)
    print("[Stage 2] EaaS Ownership Verification on Unlearned Encoder")
    print("=" * 80)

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
    encoder = verifier.load_encoder(attacked_encoder_path)
    metrics = verifier.ownership_verification_test(
        encoder=encoder,
        clean_samples=clean_samples,
        watermarked_samples=watermarked_samples,
        batch_size=args.verify_batch_size,
    )

    verdict = "WATERMARKED" if metrics["is_our_model"] else "CLEAN"
    print(f"FINAL EaaS VERDICT: {verdict} (p-value={verifier.format_p_value(metrics['p_value'])})")

    return {
        "stage": "EaaS",
        "attack_epochs": args.attack_epochs,
        "lambda_consistency": args.lambda_consistency,
        "lambda_pair": args.lambda_pair,
        "downstream_dataset": "N/A",
        "downstream_epochs": "N/A",
        "model_path": attacked_encoder_path,
        "acc_pct": "N/A",
        "verdict": verdict,
        "t_stat": f"{metrics['t_stat']:.4f}",
        "p_value": f"{metrics['p_value']:.4e}",
        "mean_abs_diff": f"{metrics['mean_diff']:.4f}",
        "verify_time_sec": f"{metrics['verify_time_sec']:.4f}",
        "num_pairs": clean_samples.size(0),
    }


def build_downstream_dataloaders(dataset_name, args):
    """Build train and test DataLoaders for downstream MLaaS evaluation."""
    if dataset_name == "gtsrb":
        gtsrb_root = (
            args.data_dir
            if os.path.isdir(os.path.join(args.data_dir, "GTSRB"))
            else os.path.join(args.data_dir, "gtsrb")
        )
        return get_gtsrb_dataloaders(
            data_root=gtsrb_root,
            batch_size=args.downstream_batch_size,
            num_workers=args.num_workers,
        )
    if dataset_name == "stl10":
        return get_stl10_data_loaders(
            download=args.download,
            datapath=args.data_dir,
            batch_size=args.downstream_batch_size,
            dim=args.dim,
            num_workers=args.num_workers,
        )
    if dataset_name == "cifar10":
        return get_cifar10_data_loaders(
            download=args.download,
            datapath=args.data_dir,
            batch_size=args.downstream_batch_size,
            dim=args.dim,
            num_workers=args.num_workers,
        )
    if dataset_name == "cinic":
        cinic_root = (
            args.data_dir
            if os.path.isdir(os.path.join(args.data_dir, "test"))
            else os.path.join(args.data_dir, "cinic")
        )
        return get_cinic_data_loaders(
            download=False,
            datapath=cinic_root,
            batch_size=args.downstream_batch_size,
            dim=args.dim,
            train_samples=args.cinic_train_samples,
            test_samples=args.cinic_test_samples,
            num_workers=args.num_workers,
        )
    raise ValueError(f"Unsupported downstream dataset: {dataset_name}")


def run_downstream_and_mlaas(attacked_encoder_path, dataset_name, poison_loader, args, device):
    """Stage 3: Downstream adaptation of unlearned encoder and MLaaS ownership verification."""
    n_classes = DATASET_NUM_CLASSES[dataset_name]
    ds_epochs = (
        args.downstream_epochs
        if args.downstream_epochs is not None
        else DEFAULT_EPOCHS[dataset_name]
    )
    freeze_encoder = dataset_name != "gtsrb"

    print("\n" + "=" * 80)
    print(
        f"[Stage 3] Downstream Adaptation & MLaaS Verification: {dataset_name} "
        f"(num_classes={n_classes}, epochs={ds_epochs}, freeze_encoder={freeze_encoder})"
    )
    print("=" * 80)

    trainloader, testloader = build_downstream_dataloaders(dataset_name, args)
    model = initialize_model(attacked_encoder_path, n_classes, device, feature_dim=args.feature_dim)

    if freeze_encoder:
        for param in model.f.parameters():
            param.requires_grad = False
        for param in model.g.parameters():
            param.requires_grad = False
        print("Encoder backbone (f) and projection head (g) are frozen; training classifier head only.")
    else:
        for param in model.parameters():
            param.requires_grad = True
        print("All model layers (f, g, and classifier) are trainable (GTSRB full fine-tuning).")

    criterion = nn.CrossEntropyLoss()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.Adam(trainable_params, lr=args.downstream_lr, weight_decay=args.weight_decay)
    scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.t_max)

    start_time = time.time()
    final_test_acc = 0.0
    for epoch in range(1, ds_epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_epoch(model, trainloader, criterion, optimizer, device)
        _, final_test_acc = evaluate(model, testloader, criterion, device)
        scheduler.step()
        if epoch == 1 or epoch % 10 == 0 or epoch == ds_epochs:
            print(
                f"  [{dataset_name}] Epoch [{epoch}/{ds_epochs}] "
                f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
                f"Test Acc: {final_test_acc:.2f}% | Time: {time.time() - t0:.2f}s"
            )

    ds_ckpt_path = os.path.join(
        args.output_dir,
        f"unlearning_epoch{args.attack_epochs}_down_{dataset_name}_epoch{ds_epochs}.pth",
    )
    torch.save(model.state_dict(), ds_ckpt_path)
    print(
        f"Saved downstream model to {ds_ckpt_path} "
        f"(Test Acc={final_test_acc:.2f}%, time={(time.time() - start_time) / 60:.2f} min)"
    )

    if dataset_name == "gtsrb":
        results = verify_watermark_gtsrb(
            model=model,
            poison_loader=poison_loader,
            device=device,
            tau=args.tau,
            n_classes=n_classes,
            significance_level=args.significance_level,
        )
        metric_expr = "||P_c - P_wm||_1"
    else:
        results = verify_watermark(
            model=model,
            poison_loader=poison_loader,
            device=device,
            tau=args.tau,
            n_classes=n_classes,
            significance_level=args.significance_level,
        )
        metric_expr = "P_c - P_wm"

    abs_diffs = results["abs_prob_diffs"]
    signed_diffs = results["prob_diffs"]
    verdict = "WATERMARKED" if results["significant"] else "CLEAN"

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
    print(f"FINAL MLaaS VERDICT ({dataset_name}): {verdict}")

    return {
        "stage": "MLaaS",
        "attack_epochs": args.attack_epochs,
        "lambda_consistency": args.lambda_consistency,
        "lambda_pair": args.lambda_pair,
        "downstream_dataset": dataset_name,
        "downstream_epochs": ds_epochs,
        "model_path": ds_ckpt_path,
        "acc_pct": f"{final_test_acc:.2f}",
        "verdict": verdict,
        "t_stat": f"{results['t_stat']:.4f}",
        "p_value": f"{results['p_value']:.4e}",
        "mean_abs_diff": f"{abs_diffs.mean():.4f}" if len(abs_diffs) > 0 else "N/A",
        "verify_time_sec": f"{results['verify_time_sec']:.4f}",
        "num_pairs": results["total_samples"],
    }


def print_summary_table(rows):
    """Print a compact summary table across EaaS and MLaaS results."""
    if not rows:
        return
    header = (
        f"{'Stage':<6} | {'Downstream':<10} | {'Acc(%)':>7} | "
        f"{'t-stat':>8} | {'P-Value':>10} | {'Time(s)':>8} | Verdict"
    )
    sep = "-" * len(header)
    print("\n" + "=" * len(header))
    print("Unlearning Attack Ownership Verification Summary")
    print(sep)
    print(header)
    print(sep)
    for r in rows:
        print(
            f"{r['stage']:<6} | {r['downstream_dataset']:<10} | {r['acc_pct']:>7} | "
            f"{r['t_stat']:>8} | {r['p_value']:>10} | {r['verify_time_sec']:>8} | {r['verdict']}"
        )
    print("=" * len(header))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Knowledgeable Attacker (II) unlearning attack with wm_8x8.png and shadow_indices.json"
    )
    parser.add_argument(
        "--encoder_path",
        type=str,
        default=os.path.join(PROJECT_ROOT, "results_armssl", "simclr-armssl-watermark-encoder.pth"),
        help="Path to the victim ArmSSL watermarked SimCLR encoder checkpoint",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default=os.path.join(PROJECT_ROOT, "dataset"),
        help="Root directory containing datasets (cifar10, cinic, stl10, gtsrb)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=os.path.join(PROJECT_ROOT, "results_watermark_removal", "unlearning_attack"),
        help="Unified directory to save unlearned encoder, downstream models, txt log, and csv summary",
    )
    parser.add_argument(
        "--shadow_indices",
        type=str,
        default=os.path.join(PROJECT_ROOT, "results_armssl", "shadow_dir", "shadow_indices.json"),
        help="Path to shadow_indices.json containing the watermark sample indices",
    )
    parser.add_argument(
        "--shadow_pairs",
        type=str,
        default=os.path.join(PROJECT_ROOT, "results_armssl", "shadow_dir", "shadow_pairs.pt"),
        help="Path to pre-saved shadow_pairs.pt for ArmSSL EaaS/MLaaS ownership verification",
    )
    parser.add_argument(
        "--wm_path",
        type=os.path.abspath,
        default=os.path.join(PROJECT_ROOT, "SimCLR", "wm_8x8.png"),
        help="Path to surrogate 8x8 watermark trigger image used by the unlearning attacker",
    )
    parser.add_argument("--wm_pos", type=int, default=0, help="Surrogate trigger corner position (0: lower_right)")

    parser.add_argument("--attack_epochs", type=int, default=30, help="Number of unlearning attack epochs")
    parser.add_argument("--attack_batch_size", type=int, default=64, help="Batch size for unlearning attack")
    parser.add_argument("--attack_lr", type=float, default=1e-5, help="Learning rate for unlearning attack") # 1e-5
    parser.add_argument(
        "--lambda_consistency",
        type=float,
        default=0.5,  # 0.01
        help="Weight for consistency loss between reference and current models",
    )
    parser.add_argument(
        "--lambda_pair",
        type=float,
        default=1.0, # 0.001
        help="Weight for pair loss between clean and surrogate-triggered samples",
    )
    parser.add_argument(
        "--num_consistency_samples",
        type=int,
        default=5000,
        help="Number of clean samples for consistency loss; 0 means all samples",
    )
    parser.add_argument(
        "--steps_per_epoch",
        type=int,
        default=0,
        help="Training steps per epoch; 0 means one pass over selected clean samples",
    )

    parser.add_argument(
        "--downstream_datasets",
        nargs="+",
        default=["cifar10", "cinic", "stl10", "gtsrb"],
        choices=["cifar10", "cinic", "stl10", "gtsrb"],
        help="Downstream datasets to adapt the unlearned encoder and verify MLaaS ownership",
    )
    parser.add_argument(
        "--downstream_epochs",
        type=int,
        default=None,
        help="Optional override for downstream epochs (defaults to 100 for cifar10/cinic/stl10, 41 for gtsrb)",
    )
    parser.add_argument("--downstream_batch_size", type=int, default=64, help="Batch size for downstream adaptation")
    parser.add_argument("--downstream_lr", type=float, default=1e-5, help="Learning rate for downstream adaptation")
    parser.add_argument("--t_max", type=int, default=100, help="T_max for downstream CosineAnnealingLR scheduler")
    parser.add_argument("--weight_decay", type=float, default=1e-6, help="Weight decay for Adam optimizer")
    parser.add_argument("--feature_dim", type=int, default=128, help="Projection head output dimension")
    parser.add_argument("--dim", type=int, default=32, help="Input resize dimension for cifar10/cinic/stl10")
    parser.add_argument("--cinic_train_samples", type=int, default=15000, help="CINIC-10 downstream train sample count")
    parser.add_argument("--cinic_test_samples", type=int, default=1000, help="CINIC-10 downstream test sample count")

    parser.add_argument("--num_pairs", type=int, default=200, help="Number of probing pairs for verification (max: 200)")
    parser.add_argument("--verify_batch_size", type=int, default=192, help="Batch size for verification inference")
    parser.add_argument("--mu", type=float, default=0.15, help="EaaS discrepancy threshold mu")
    parser.add_argument("--tau", type=float, default=0.15, help="MLaaS discrepancy threshold tau")
    parser.add_argument("--significance_level", type=float, default=0.05, help="Significance level lambda")

    parser.add_argument("--skip_eaas", action="store_true", help="Skip Stage 2 EaaS verification")
    parser.add_argument("--skip_downstream", action="store_true", help="Skip Stage 3 downstream adaptation and MLaaS verification")
    parser.add_argument("--output_txt", type=str, default="", help="Optional custom path for .txt log (defaults inside --output_dir)")
    parser.add_argument("--output_csv", type=str, default="", help="Optional custom path for .csv results (defaults inside --output_dir)")
    parser.add_argument("--num_workers", type=int, default=4, help="Number of DataLoader workers")
    parser.add_argument("--download", action="store_true", help="Allow torchvision to download cifar10/stl10 if missing")
    parser.add_argument("--gpu", type=str, default="0", help="CUDA_VISIBLE_DEVICES value")
    parser.add_argument("--seed", type=int, default=20220421, help="Random seed")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    os.makedirs(args.output_dir, exist_ok=True)
    tag = f"ep{args.attack_epochs}_pair{args.lambda_pair}_lr{args.attack_lr}"
    txt_path = args.output_txt or os.path.join(args.output_dir, f"unlearning_attack_{tag}.txt")
    csv_path = args.output_csv or os.path.join(args.output_dir, f"unlearning_attack_{tag}_ownership.csv")

    txt_dir = os.path.dirname(os.path.abspath(txt_path))
    if txt_dir:
        os.makedirs(txt_dir, exist_ok=True)

    log_file = open(txt_path, "w", encoding="utf-8")
    orig_stdout, orig_stderr = sys.stdout, sys.stderr
    sys.stdout = Tee(orig_stdout, log_file)
    sys.stderr = Tee(orig_stderr, log_file)

    try:
        frozen_seed(args.seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        summary_rows = []
        attacked_encoder_path = run_unlearning_attack(args, device)

        if not args.skip_eaas:
            summary_rows.append(run_eaas_verification(attacked_encoder_path, args, device))

        if not args.skip_downstream:
            shadow_dataset = ShadowPairsDataset(args.shadow_pairs, num_pairs=args.num_pairs)
            poison_loader = DataLoader(
                shadow_dataset,
                batch_size=args.verify_batch_size,
                shuffle=False,
                drop_last=False,
                num_workers=0,
            )
            for ds_name in args.downstream_datasets:
                mlaas_row = run_downstream_and_mlaas(
                    attacked_encoder_path=attacked_encoder_path,
                    dataset_name=ds_name,
                    poison_loader=poison_loader,
                    args=args,
                    device=device,
                )
                summary_rows.append(mlaas_row)

        print_summary_table(summary_rows)

        if summary_rows:
            csv_dir = os.path.dirname(os.path.abspath(csv_path))
            if csv_dir:
                os.makedirs(csv_dir, exist_ok=True)
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
                writer.writeheader()
                writer.writerows(summary_rows)
            print(f"\nSaved ownership verification CSV to {csv_path}")

        print(f"Saved full execution log to {txt_path}")
    finally:
        sys.stdout = orig_stdout
        sys.stderr = orig_stderr
        log_file.close()


if __name__ == "__main__":
    main()
