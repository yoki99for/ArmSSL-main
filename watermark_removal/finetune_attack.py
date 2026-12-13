# coding=utf-8
"""Fine-tuning removal attack (1,000 samples) followed by EaaS and MLaaS ownership verification."""

import argparse
import csv
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
from torch.utils.data import DataLoader, Subset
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
from SimCLR.ownership_EaaS import OwnershipVerification
from SimCLR.ownership_MLaaS import (
    ShadowPairsDataset,
    format_p_value,
    verify_watermark,
    verify_watermark_gtsrb,
)


def build_attack_dataloaders(
    attack_dataset,
    data_dir,
    batch_size=64,
    dim=32,
    num_samples=1000,
    test_samples=1000,
    num_workers=4,
    download=False,
):
    """Build a 1,000-sample fine-tuning attack DataLoader and evaluation DataLoader."""
    if attack_dataset == "cifar10":
        transform = transforms.Compose([transforms.Resize(dim), transforms.ToTensor()])
        full_train = datasets.CIFAR10(data_dir, train=True, download=download, transform=transform)
        indices = torch.randperm(len(full_train))[: min(num_samples, len(full_train))].tolist()
        train_set = Subset(full_train, indices)

        full_test = datasets.CIFAR10(data_dir, train=False, download=download, transform=transform)
        test_indices = list(range(max(0, len(full_test) - test_samples), len(full_test)))
        test_set = Subset(full_test, test_indices)
    elif attack_dataset == "stl10":
        transform = transforms.Compose([transforms.Resize(dim), transforms.ToTensor()])
        full_train = datasets.STL10(data_dir, split="train", download=download, transform=transform)
        indices = torch.randperm(len(full_train))[: min(num_samples, len(full_train))].tolist()
        train_set = Subset(full_train, indices)

        full_test = datasets.STL10(data_dir, split="test", download=download, transform=transform)
        test_indices = list(range(max(0, len(full_test) - test_samples), len(full_test)))
        test_set = Subset(full_test, test_indices)
    elif attack_dataset == "cinic":
        transform = transforms.Compose([transforms.Resize((dim, dim)), transforms.ToTensor()])
        cinic_root = data_dir if os.path.isdir(os.path.join(data_dir, "test")) else os.path.join(data_dir, "cinic")
        full_dataset = datasets.ImageFolder(root=os.path.join(cinic_root, "test"), transform=transform)
        total = len(full_dataset)
        n_train = min(num_samples, total)
        n_test = min(test_samples, total - n_train)
        indices = torch.randperm(total).tolist()
        train_set = Subset(full_dataset, indices[:n_train])
        test_set = Subset(full_dataset, indices[n_train : n_train + n_test])
    else:
        raise ValueError(f"Unsupported attack dataset: {attack_dataset}")

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    print(f"Attack dataset ({attack_dataset}): train={len(train_set)}, test={len(test_set)}")
    return train_loader, test_loader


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
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
    if dataset_name == "stl10":
        return get_stl10_data_loaders(
            download=args.download,
            datapath=args.data_dir,
            batch_size=args.batch_size,
            dim=args.dim,
            num_workers=args.num_workers,
        )
    if dataset_name == "cifar10":
        return get_cifar10_data_loaders(
            download=args.download,
            datapath=args.data_dir,
            batch_size=args.batch_size,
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
            batch_size=args.batch_size,
            dim=args.dim,
            train_samples=args.cinic_train_samples,
            test_samples=args.cinic_test_samples,
            num_workers=args.num_workers,
        )
    raise ValueError(f"Unsupported downstream dataset: {dataset_name}")


def run_finetune_attack(args, device):
    """Stage 1: Full-parameter fine-tuning attack on 1,000 samples to obtain the attacked encoder."""
    print("\n" + "=" * 80)
    print(f"[Stage 1] Fine-Tuning Attack ({args.attack_dataset}, samples={args.attack_num_samples}, epochs={args.attack_epochs})")
    print(f"Victim Encoder: {args.encoder_path}")
    print("=" * 80)

    train_loader, test_loader = build_attack_dataloaders(
        attack_dataset=args.attack_dataset,
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        dim=args.dim,
        num_samples=args.attack_num_samples,
        num_workers=args.num_workers,
        download=args.download,
    )

    model = initialize_model(args.encoder_path, num_classes=10, device=device, feature_dim=args.feature_dim)

    # Unfreeze all layers (f, g, and classifier) for the fine-tuning attack
    for param in model.parameters():
        param.requires_grad = True
    print("All model parameters (f, g, and classifier) are unfrozen for the fine-tuning attack.")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.attack_lr, weight_decay=args.weight_decay)
    scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.attack_epochs)

    start_time = time.time()
    final_acc = 0.0
    for epoch in range(1, args.attack_epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        test_loss, final_acc = evaluate(model, test_loader, criterion, device)
        scheduler.step()
        print(
            f"  Attack Epoch [{epoch}/{args.attack_epochs}] "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
            f"Test Loss: {test_loss:.4f} | Test Acc: {final_acc:.2f}% | "
            f"Time: {time.time() - t0:.2f}s"
        )

    attacked_encoder_path = os.path.join(
        args.output_dir,
        f"ft_attack_{args.attack_dataset}_epoch{args.attack_epochs}_encoder.pth",
    )
    encoder_state = {
        k: v.cpu() for k, v in model.state_dict().items()
        if k.startswith("f.") or k.startswith("g.")
    }
    torch.save(encoder_state, attacked_encoder_path)
    print(f"Saved attacked encoder to {attacked_encoder_path} (attack time: {(time.time() - start_time) / 60:.2f} min)")
    return attacked_encoder_path, final_acc


def run_eaas_verification(attacked_encoder_path, attack_test_acc, args, device):
    """Stage 2: EaaS black-box ownership verification on the attacked encoder (without KNN)."""
    print("\n" + "=" * 80)
    print("[Stage 2] EaaS Ownership Verification on Attacked Encoder")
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
        "attack_dataset": args.attack_dataset,
        "attack_epochs": args.attack_epochs,
        "downstream_dataset": "N/A",
        "downstream_epochs": "N/A",
        "model_path": attacked_encoder_path,
        "acc_pct": f"{attack_test_acc:.2f}",
        "verdict": verdict,
        "t_stat": f"{metrics['t_stat']:.4f}",
        "p_value": f"{metrics['p_value']:.4e}",
        "mean_abs_diff": f"{metrics['mean_diff']:.4f}",
        "verify_time_sec": f"{metrics['verify_time_sec']:.4f}",
        "num_pairs": clean_samples.size(0),
    }


def run_downstream_and_mlaas(attacked_encoder_path, dataset_name, poison_loader, args, device):
    """Stage 3: Downstream adaptation of attacked encoder and MLaaS ownership verification."""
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
        test_loss, final_test_acc = evaluate(model, testloader, criterion, device)
        scheduler.step()
        if epoch == 1 or epoch % 10 == 0 or epoch == ds_epochs:
            print(
                f"  [{dataset_name}] Epoch [{epoch}/{ds_epochs}] "
                f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
                f"Test Acc: {final_test_acc:.2f}% | Time: {time.time() - t0:.2f}s"
            )

    ds_ckpt_path = os.path.join(
        args.output_dir,
        f"ft_attack_{args.attack_dataset}_down_{dataset_name}_epoch{ds_epochs}.pth",
    )
    torch.save(model.state_dict(), ds_ckpt_path)
    print(f"Saved downstream model to {ds_ckpt_path} (Test Acc={final_test_acc:.2f}%, time={(time.time() - start_time) / 60:.2f} min)")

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
        "attack_dataset": args.attack_dataset,
        "attack_epochs": args.attack_epochs,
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
        f"{'Stage':<6} | {'Downstream':<10} | {'Acc(%)':>7} | {'t-stat':>8} | "
        f"{'P-Value':>10} | {'Time(s)':>8} | Verdict"
    )
    sep = "-" * len(header)
    print("\n" + "=" * len(header))
    print("Fine-Tuning Attack Ownership Verification Summary")
    print(sep)
    print(header)
    print(sep)
    for r in rows:
        print(
            f"{r['stage']:<6} | {r['downstream_dataset']:<10} | {r['acc_pct']:>7} | {r['t_stat']:>8} | "
            f"{r['p_value']:>10} | {r['verify_time_sec']:>8} | {r['verdict']}"
        )
    print("=" * len(header))


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tuning attack and EaaS/MLaaS ownership verification")
    parser.add_argument(
        "--encoder_path",
        type=str,
        default=os.path.join(PROJECT_ROOT, "results_armssl", "simclr-armssl-watermark-encoder.pth"),
        help="Path to the victim watermarked SimCLR encoder checkpoint",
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
        default=os.path.join(PROJECT_ROOT, "results_watermark_removal", "finetune_attack"),
        help="Unified directory to save the attacked encoder, downstream models, txt log, and csv summary",
    )
    parser.add_argument(
        "--shadow_pairs",
        type=str,
        default=os.path.join(PROJECT_ROOT, "results_armssl", "shadow_dir", "shadow_pairs.pt"),
        help="Path to pre-saved shadow_pairs.pt",
    )
    parser.add_argument(
        "--attack_dataset",
        type=str,
        default="stl10",
        choices=["cifar10", "cinic", "stl10"],
        help="Dataset used for the fine-tuning attack",
    )
    parser.add_argument("--attack_num_samples", type=int, default=1000, help="Number of samples used for fine-tuning attack")
    parser.add_argument("--attack_epochs", type=int, default=10, help="Number of fine-tuning attack epochs")
    parser.add_argument("--attack_lr", type=float, default=1e-5, help="Learning rate for fine-tuning attack")
    # 可以调整

    parser.add_argument(
        "--downstream_datasets",
        nargs="+",
        default=["cifar10", "cinic", "stl10", "gtsrb"],
        choices=["cifar10", "cinic", "stl10", "gtsrb"],
        help="Downstream datasets to adapt the attacked encoder and verify MLaaS ownership",
    )
    # 
    parser.add_argument(
        "--downstream_epochs",
        type=int,
        default=None,
        help="Optional override for downstream epochs (defaults to 100 for cifar10/cinic/stl10, 41 for gtsrb)",
    ) # None
    parser.add_argument("--downstream_lr", type=float, default=1e-5, help="Learning rate for downstream adaptation")
    parser.add_argument("--t_max", type=int, default=100, help="T_max for downstream CosineAnnealingLR scheduler")
    parser.add_argument("--batch_size", type=int, default=64, help="Training batch size")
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
    parser.add_argument("--seed", type=int, default=2022, help="Random seed")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    os.makedirs(args.output_dir, exist_ok=True)
    txt_path = args.output_txt or os.path.join(args.output_dir, f"finetune_attack_{args.attack_dataset}.txt")
    csv_path = args.output_csv or os.path.join(args.output_dir, f"finetune_attack_{args.attack_dataset}_ownership.csv")

    txt_dir = os.path.dirname(os.path.abspath(txt_path))
    if txt_dir:
        os.makedirs(txt_dir, exist_ok=True)

    log_file = open(txt_path, "w", encoding="utf-8")
    orig_stdout, orig_stderr = sys.stdout, sys.stderr
    sys.stdout = Tee(orig_stdout, log_file)
    sys.stderr = Tee(orig_stderr, log_file)

    try:
        total_start_time = time.perf_counter()
        frozen_seed(args.seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        summary_rows = []
        attacked_encoder_path, attack_test_acc = run_finetune_attack(args, device)

        if not args.skip_eaas:
            eaas_row = run_eaas_verification(attacked_encoder_path, attack_test_acc, args, device)
            summary_rows.append(eaas_row)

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

        total_elapsed = time.perf_counter() - total_start_time
        print(
            f"Total runtime: {total_elapsed:.2f} s "
            f"({total_elapsed / 60:.2f} min / {total_elapsed / 3600:.2f} h)"
        )
        print(f"Saved full execution log to {txt_path}")
    finally:
        sys.stdout = orig_stdout
        sys.stderr = orig_stderr
        log_file.close()


if __name__ == "__main__":
    main()
