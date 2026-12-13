# coding=utf-8
"""BadEncoder-style watermark overwriting attack followed by EaaS and MLaaS ownership verification."""

import argparse
import copy
import csv
import os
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
from SimCLR.simclr_utils import BlackEdgeWithoutAug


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


@torch.no_grad()
def find_target_center_sample(ref_encoder, train_raw_dataset, target_class, batch_size, num_workers, device):
    """Find the training sample in target_class closest to its normalized feature cluster center."""
    target_indices = [i for i, (_, label) in enumerate(train_raw_dataset) if label == target_class]
    if not target_indices:
        raise ValueError(f"No training samples found for target_class={target_class}")

    target_subset = Subset(train_raw_dataset, target_indices)
    target_dataset = CleanTensorDataset(target_subset, transform=CIFAR_TEST_TRANSFORM)
    target_loader = DataLoader(target_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    ref_encoder.eval()
    all_feats = []
    for imgs, _ in target_loader:
        imgs = imgs.to(device, non_blocking=True)
        feats, _ = ref_encoder(imgs)
        feats = F.normalize(feats, dim=-1)
        all_feats.append(feats.cpu())

    all_feats = torch.cat(all_feats, dim=0)
    class_center = F.normalize(all_feats.mean(dim=0, keepdim=True), dim=-1)
    sims = torch.matmul(all_feats, class_center.t()).squeeze(-1)
    best_pos = int(torch.argmax(sims).item())
    best_sim = float(sims[best_pos].item())
    best_global_idx = target_indices[best_pos]

    center_img, _ = train_raw_dataset[best_global_idx]
    center_tensor = CIFAR_TEST_TRANSFORM(center_img).unsqueeze(0).to(device)
    center_ref_feat, _ = ref_encoder(center_tensor)
    center_ref_feat = F.normalize(center_ref_feat, dim=-1)

    print(
        f"Selected target class {target_class} center sample: global_idx={best_global_idx}, "
        f"cosine_to_mean={best_sim:.4f} (from {len(target_indices)} class-{target_class} samples)"
    )
    return center_tensor, center_ref_feat, F.normalize(class_center.to(device), dim=-1)


@torch.no_grad()
def evaluate_overwriting_whitebox(encoder, target_ref_feat, test_raw_dataset, source_class, edge_width, batch_size, device):
    """Measure cosine similarity between triggered test source_class samples and target center representation."""
    src_indices = [i for i, (_, label) in enumerate(test_raw_dataset) if label == source_class]
    poison_ds = BlackEdgeWithoutAug(
        Subset(test_raw_dataset, src_indices),
        transform=CIFAR_TEST_TRANSFORM,
        poison=True,
        edge_width=edge_width,
    )
    loader = DataLoader(poison_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    encoder.eval()
    sims = []
    for _, poison_sample in loader:
        x_p, _, _ = poison_sample
        x_p = x_p.to(device, non_blocking=True)
        feat_p, _ = encoder(x_p)
        feat_p = F.normalize(feat_p, dim=-1)
        sim = torch.sum(feat_p * target_ref_feat, dim=-1)
        sims.append(sim.cpu())

    sims = torch.cat(sims, dim=0)
    return float(sims.mean().item())


@torch.no_grad()
def evaluate_overwriting_asr(downstream_model, test_raw_dataset, source_class, target_class, edge_width, batch_size, device):
    """Evaluate downstream overwriting Attack Success Rate (source_class + trigger -> target_class)."""
    src_indices = [i for i, (_, label) in enumerate(test_raw_dataset) if label == source_class]
    poison_ds = BlackEdgeWithoutAug(
        Subset(test_raw_dataset, src_indices),
        transform=CIFAR_TEST_TRANSFORM,
        poison=True,
        edge_width=edge_width,
    )
    loader = DataLoader(poison_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    downstream_model.eval()
    total = 0
    success = 0
    for _, poison_sample in loader:
        x_p, _, _ = poison_sample
        x_p = x_p.to(device, non_blocking=True)
        preds = downstream_model(x_p).argmax(dim=1)
        success += int((preds == target_class).sum().item())
        total += x_p.size(0)

    asr = 100.0 * success / total if total > 0 else 0.0
    print(f"Overwriting ASR ({source_class} + black-edge -> {target_class}): {asr:.2f}% ({success}/{total})")
    return asr


def run_overwriting_attack(args, device):
    """Stage 1: BadEncoder-style overwriting fine-tuning on the watermarked encoder."""
    print("\n" + "=" * 80)
    print(
        f"[Stage 1] Watermark Overwriting Attack (CIFAR-10 class {args.source_class} -> class {args.target_class}, "
        f"samples={args.attack_num_samples}, epochs={args.attack_epochs})"
    )
    print(f"Victim Encoder: {args.encoder_path}")
    print("=" * 80)

    train_raw = datasets.CIFAR10(root=args.data_dir, train=True, download=args.download)
    test_raw = datasets.CIFAR10(root=args.data_dir, train=False, download=args.download)

    ref_encoder = load_simclr_encoder(args.encoder_path, feature_dim=args.feature_dim, device=device)
    ref_encoder.eval()
    for p in ref_encoder.parameters():
        p.requires_grad = False

    overwritten_encoder = copy.deepcopy(ref_encoder)
    overwritten_encoder.train()
    for p in overwritten_encoder.parameters():
        p.requires_grad = True
    for module in overwritten_encoder.modules():
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
            if hasattr(module, "weight") and module.weight is not None:
                module.weight.requires_grad_(False)
            if hasattr(module, "bias") and module.bias is not None:
                module.bias.requires_grad_(False)
            module.eval()

    target_center_tensor, target_ref_feat, _ = find_target_center_sample(
        ref_encoder=ref_encoder,
        train_raw_dataset=train_raw,
        target_class=args.target_class,
        batch_size=args.attack_batch_size,
        num_workers=args.num_workers,
        device=device,
    )

    src_indices = [i for i, (_, label) in enumerate(train_raw) if label == args.source_class]
    selected_src = src_indices[:]
    if args.attack_num_samples < len(selected_src):
        perm = torch.randperm(len(selected_src))[: args.attack_num_samples].tolist()
        selected_src = [selected_src[i] for i in perm]
    print(f"Selected {len(selected_src)} source samples from class {args.source_class} for overwriting.")

    clean_dataset = CleanTensorDataset(train_raw, transform=CIFAR_TEST_TRANSFORM)
    clean_loader = DataLoader(
        clean_dataset,
        batch_size=args.attack_batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.num_workers,
    )

    poison_dataset = BlackEdgeWithoutAug(
        Subset(train_raw, selected_src),
        transform=CIFAR_TEST_TRANSFORM,
        poison=True,
        edge_width=args.edge_width,
    )
    poison_batch_size = min(args.attack_batch_size, len(poison_dataset))
    poison_loader = DataLoader(
        poison_dataset,
        batch_size=poison_batch_size,
        shuffle=True,
        drop_last=len(poison_dataset) >= poison_batch_size,
        num_workers=args.num_workers,
    )

    trainable_params = [p for p in overwritten_encoder.parameters() if p.requires_grad]
    optimizer = optim.Adam(trainable_params, lr=args.attack_lr, weight_decay=args.weight_decay)
    scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.attack_epochs)

    start_time = time.time()
    for epoch in range(1, args.attack_epochs + 1):
        t0 = time.time()
        overwritten_encoder.train()
        for module in overwritten_encoder.modules():
            if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
                module.eval()

        total_loss_sum = 0.0
        trigger_loss_sum = 0.0
        target_ref_loss_sum = 0.0
        utility_loss_sum = 0.0
        steps = 0

        for (clean_imgs, _), (_, poison_sample) in zip(clean_loader, cycle(poison_loader)):
            clean_imgs = clean_imgs.to(device, non_blocking=True)
            poison_imgs, _, _ = poison_sample
            poison_imgs = poison_imgs.to(device, non_blocking=True)

            with torch.no_grad():
                ref_clean_feat, _ = ref_encoder(clean_imgs)
                ref_clean_feat = F.normalize(ref_clean_feat, dim=-1)

            cur_clean_feat, _ = overwritten_encoder(clean_imgs)
            cur_clean_feat = F.normalize(cur_clean_feat, dim=-1)
            loss_utility = (1.0 - F.cosine_similarity(cur_clean_feat, ref_clean_feat, dim=-1)).mean()

            cur_poison_feat, _ = overwritten_encoder(poison_imgs)
            cur_poison_feat = F.normalize(cur_poison_feat, dim=-1)
            loss_trigger = (1.0 - torch.sum(cur_poison_feat * target_ref_feat, dim=-1)).mean()

            cur_target_feat, _ = overwritten_encoder(target_center_tensor)
            cur_target_feat = F.normalize(cur_target_feat, dim=-1)
            loss_target_ref = (1.0 - torch.sum(cur_target_feat * target_ref_feat, dim=-1)).mean()

            loss = (
                args.lambda_utility * loss_utility
                + args.lambda_trigger * loss_trigger
                + args.lambda_target_ref * loss_target_ref
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss_sum += float(loss.item())
            trigger_loss_sum += float(loss_trigger.item())
            target_ref_loss_sum += float(loss_target_ref.item())
            utility_loss_sum += float(loss_utility.item())
            steps += 1

        scheduler.step()
        wb_sim = evaluate_overwriting_whitebox(
            overwritten_encoder,
            target_ref_feat,
            test_raw,
            source_class=args.source_class,
            edge_width=args.edge_width,
            batch_size=args.attack_batch_size,
            device=device,
        )
        print(
            f"  Overwrite Epoch [{epoch}/{args.attack_epochs}] "
            f"Total: {total_loss_sum / steps:.4f} | Trigger: {trigger_loss_sum / steps:.4f} | "
            f"TargetRef: {target_ref_loss_sum / steps:.4f} | Utility: {utility_loss_sum / steps:.4f} | "
            f"TargetCosSim: {wb_sim:.4f} | Time: {time.time() - t0:.2f}s"
        )

    attacked_encoder_path = os.path.join(
        args.output_dir,
        f"overwrite_src{args.source_class}_tgt{args.target_class}_epoch{args.attack_epochs}_encoder.pth",
    )
    torch.save({k: v.cpu() for k, v in overwritten_encoder.state_dict().items()}, attacked_encoder_path)
    print(
        f"Saved overwritten encoder to {attacked_encoder_path} "
        f"(attack time: {(time.time() - start_time) / 60:.2f} min)"
    )
    return attacked_encoder_path, test_raw


def run_eaas_verification(attacked_encoder_path, args, device):
    """Stage 2: EaaS black-box ownership verification on the overwritten encoder (without KNN)."""
    print("\n" + "=" * 80)
    print("[Stage 2] EaaS Ownership Verification on Overwritten Encoder")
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
        "source_class": args.source_class,
        "target_class": args.target_class,
        "attack_epochs": args.attack_epochs,
        "downstream_dataset": "N/A",
        "downstream_epochs": "N/A",
        "model_path": attacked_encoder_path,
        "acc_pct": "N/A",
        "overwrite_asr_pct": "N/A",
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


def run_downstream_and_mlaas(attacked_encoder_path, dataset_name, test_raw_cifar10, poison_loader, args, device):
    """Stage 3: Downstream adaptation of overwritten encoder and MLaaS ownership verification."""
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
        f"overwrite_src{args.source_class}_tgt{args.target_class}_down_{dataset_name}_epoch{ds_epochs}.pth",
    )
    torch.save(model.state_dict(), ds_ckpt_path)
    print(f"Saved downstream model to {ds_ckpt_path} (Test Acc={final_test_acc:.2f}%, time={(time.time() - start_time) / 60:.2f} min)")

    overwrite_asr = None
    if dataset_name == "cifar10":
        overwrite_asr = evaluate_overwriting_asr(
            downstream_model=model,
            test_raw_dataset=test_raw_cifar10,
            source_class=args.source_class,
            target_class=args.target_class,
            edge_width=args.edge_width,
            batch_size=args.verify_batch_size,
            device=device,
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
        "source_class": args.source_class,
        "target_class": args.target_class,
        "attack_epochs": args.attack_epochs,
        "downstream_dataset": dataset_name,
        "downstream_epochs": ds_epochs,
        "model_path": ds_ckpt_path,
        "acc_pct": f"{final_test_acc:.2f}",
        "overwrite_asr_pct": f"{overwrite_asr:.2f}" if overwrite_asr is not None else "N/A",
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
        f"{'Stage':<6} | {'Downstream':<10} | {'Acc(%)':>7} | {'ASR(%)':>7} | "
        f"{'t-stat':>8} | {'P-Value':>10} | {'Time(s)':>8} | Verdict"
    )
    sep = "-" * len(header)
    print("\n" + "=" * len(header))
    print("Overwriting Attack Ownership Verification Summary")
    print(sep)
    print(header)
    print(sep)
    for r in rows:
        print(
            f"{r['stage']:<6} | {r['downstream_dataset']:<10} | {r['acc_pct']:>7} | "
            f"{r['overwrite_asr_pct']:>7} | {r['t_stat']:>8} | {r['p_value']:>10} | "
            f"{r['verify_time_sec']:>8} | {r['verdict']}"
        )
    print("=" * len(header))


def parse_args():
    parser = argparse.ArgumentParser(description="BadEncoder-style overwriting attack and EaaS/MLaaS verification")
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
        default=os.path.join(PROJECT_ROOT, "results_watermark_removal", "overwriting_attack"),
        help="Unified directory to save overwritten encoder, downstream models, txt log, and csv summary",
    )
    parser.add_argument(
        "--shadow_pairs",
        type=str,
        default=os.path.join(PROJECT_ROOT, "results_armssl", "shadow_dir", "shadow_pairs.pt"),
        help="Path to pre-saved shadow_pairs.pt for ArmSSL ownership verification",
    )

    parser.add_argument("--source_class", type=int, default=8, help="CIFAR-10 source class to embed the overwriting trigger")
    parser.add_argument("--target_class", type=int, default=9, help="CIFAR-10 target class whose cluster-center sample is used as target")
    parser.add_argument("--attack_num_samples", type=int, default=1000, help="Number of source-class samples for overwriting")
    parser.add_argument("--edge_width", type=int, default=2, help="Black-edge trigger border width in pixels")
    parser.add_argument("--attack_epochs", type=int, default=30, help="Number of overwriting attack epochs")
    parser.add_argument("--attack_batch_size", type=int, default=128, help="Batch size for overwriting attack")
    parser.add_argument("--attack_lr", type=float, default=1e-4, help="Learning rate for overwriting attack")
    parser.add_argument("--lambda_utility", type=float, default=1.0, help="Weight for clean representation consistency loss")
    parser.add_argument("--lambda_trigger", type=float, default=1.0, help="Weight for source-to-target overwriting trigger loss")
    parser.add_argument("--lambda_target_ref", type=float, default=1.0, help="Weight for target center reference loss")

    parser.add_argument(
        "--downstream_datasets",
        nargs="+",
        default=["cifar10", "cinic", "stl10", "gtsrb"],
        choices=["cifar10", "cinic", "stl10", "gtsrb"],
        help="Downstream datasets to adapt the overwritten encoder and verify MLaaS ownership",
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
    tag = f"src{args.source_class}_tgt{args.target_class}"
    txt_path = args.output_txt or os.path.join(args.output_dir, f"overwriting_attack_{tag}.txt")
    csv_path = args.output_csv or os.path.join(args.output_dir, f"overwriting_attack_{tag}_ownership.csv")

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
        attacked_encoder_path, test_raw_cifar10 = run_overwriting_attack(args, device)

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
                    test_raw_cifar10=test_raw_cifar10,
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
