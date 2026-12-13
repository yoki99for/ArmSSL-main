# coding=utf-8
"""Embed an ArmSSL watermark into a pre-trained ResNet-18 SimCLR encoder using probing pairs."""

import argparse
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
from torch.utils.data import DataLoader, Dataset, Subset
import torchvision

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from SimCLR.model_resnet18 import Model
from SimCLR.simclr_utils import BlackEdgeWithoutAug, test_transform, train_armssl_one_epoch


class Tee:
    """Mirror stdout writes to both the console and a log file."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def isatty(self):
        return self.streams[0].isatty() if self.streams else False


class CleanImageDataset(Dataset):
    """Dataset wrapper returning (transformed_image, target, False) without external trigger files."""

    def __init__(self, dataset, transform=None):
        self.dataset = dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        img, target = self.dataset[index]
        if self.transform is not None:
            img = self.transform(img)
        return img, target, False


class ShadowPairsDataset(Dataset):
    """Dataset wrapper loading pre-saved clean and watermarked tensor pairs."""

    def __init__(self, pairs_data):
        self.clean_tensors = pairs_data["clean_tensors"]
        self.watermark_tensors = pairs_data["watermark_tensors"]
        self.targets = pairs_data["targets"]

    def __len__(self):
        return self.clean_tensors.size(0)

    def __getitem__(self, index):
        target = int(self.targets[index])
        clean_sample = (self.clean_tensors[index], target, False)
        wm_sample = (self.watermark_tensors[index], target, True)
        return clean_sample, wm_sample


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


def compute_class_centers(encoder, dataset, device, class_indices=range(1, 10), batch_size=256, num_workers=4):
    """Compute normalized representation cluster centers for non-source anchor classes."""
    encoder.eval()
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    class_feats = {c: [] for c in class_indices}
    with torch.no_grad():
        for imgs, targets, _ in dataloader:
            imgs = imgs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            feats, _ = encoder(imgs)
            feats = F.normalize(feats, dim=-1)
            for c in class_indices:
                mask = targets == c
                if mask.sum() > 0:
                    class_feats[c].append(feats[mask])

    centers = []
    for c in class_indices:
        if len(class_feats[c]) == 0:
            raise ValueError(f"No samples found for anchor class {c}")
        all_feats = torch.cat(class_feats[c], dim=0)
        centers.append(all_feats.mean(dim=0))
    return torch.stack(centers, dim=0)


def load_checkpoint(model, ckpt_path, device):
    state_dict = torch.load(ckpt_path, map_location=device)
    cleaned_state = {
        key.replace("module.", "", 1) if key.startswith("module.") else key: value
        for key, value in state_dict.items()
    }
    model.load_state_dict(cleaned_state)


def load_indices_from_json(indices_path):
    with open(indices_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return payload["indices"] if isinstance(payload, dict) else list(payload)


def load_or_create_shadow_dataset(raw_train_dataset, shadow_dir, args):
    """Load existing shadow indices/pairs if present; otherwise generate and save them."""
    os.makedirs(shadow_dir, exist_ok=True)
    indices_path = os.path.join(shadow_dir, "shadow_indices.json")
    pairs_path = os.path.join(shadow_dir, "shadow_pairs.pt")

    if args.shadow_indices:
        indices = load_indices_from_json(args.shadow_indices)
        print(f"Loaded {len(indices)} shadow sample indices from {args.shadow_indices}")
    elif os.path.exists(indices_path):
        indices = load_indices_from_json(indices_path)
        print(f"Loaded existing shadow indices ({len(indices)} samples) from {indices_path}")
    else:
        class_indices = [i for i, (_, label) in enumerate(raw_train_dataset) if label == args.source_class]
        indices = random.sample(class_indices, min(args.num_shadow, len(class_indices)))
        metadata = {
            "num_samples": len(indices),
            "seed": args.seed,
            "trigger": "black_edge",
            "edge_width": args.edge_width,
            "indices": indices,
        }
        with open(indices_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)
        print(f"Saved shadow indices to {indices_path}")

    if not args.no_save_pairs and os.path.exists(pairs_path):
        pairs_data = torch.load(pairs_path, map_location="cpu")
        print(f"Loaded existing clean/watermark shadow pairs from {pairs_path}")
        return ShadowPairsDataset(pairs_data)

    clean_subset = Subset(raw_train_dataset, indices)
    watermarked_dataset = BlackEdgeWithoutAug(
        clean_subset,
        transform=test_transform,
        poison=True,
        edge_width=args.edge_width,
    )

    if not args.no_save_pairs:
        clean_list, wm_list, target_list = [], [], []
        for idx in range(len(watermarked_dataset)):
            (clean_img, target, _), (wm_img, _, _) = watermarked_dataset[idx]
            clean_list.append(clean_img)
            wm_list.append(wm_img)
            target_list.append(int(target))

        torch.save(
            {
                "clean_tensors": torch.stack(clean_list, dim=0),
                "watermark_tensors": torch.stack(wm_list, dim=0),
                "targets": torch.tensor(target_list, dtype=torch.long),
                "indices": indices,
                "source_class": args.source_class,
                "edge_width": args.edge_width,
            },
            pairs_path,
        )
        print(f"Saved clean/watermark shadow pairs to {pairs_path}")

    return watermarked_dataset


def parse_args():
    parser = argparse.ArgumentParser(description="Embed ArmSSL watermark into a clean SimCLR ResNet-18 encoder")
    parser.add_argument("--data_dir", type=str, default="./dataset", help="Root directory containing CIFAR-10")
    parser.add_argument(
        "--clean_ckpt",
        type=str,
        default="./results_clean/simclr_best_clean_encoder.pth",
        help="Path to the pre-trained clean SimCLR encoder checkpoint",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./results_armssl",
        help="Directory to save watermarked encoder checkpoints",
    )
    parser.add_argument(
        "--shadow_dir",
        type=str,
        default="./results_armssl/shadow_dir",
        help="Directory to save or load shadow_indices.json and shadow_pairs.pt (defaults to <output_dir>/shadow_data)",
    )
    parser.add_argument(
        "--shadow_indices",
        type=str,
        default=None,
        help="Optional path to an existing shadow_indices.json to reuse exact samples",
    )
    parser.add_argument("--feature_dim", type=int, default=128, help="Projection head output dimension")
    parser.add_argument("--num_shadow", type=int, default=200, help="Number of shadow probing pairs to select")
    parser.add_argument("--edge_width", type=int, default=2, help="Border width (in pixels) for BlackEdgeWithoutAug")
    parser.add_argument("--epochs", type=int, default=26, help="Total watermark fine-tuning epochs, default 61")
    parser.add_argument("--t_max", type=int, default=100, help="T_max for CosineAnnealingLR scheduler")
    parser.add_argument("--batch_size", type=int, default=192, help="Training batch size")
    parser.add_argument("--lr", type=float, default=1e-5, help="Learning rate for Adam optimizer")
    parser.add_argument("--weight_decay", type=float, default=1e-6, help="Weight decay for Adam optimizer")
    parser.add_argument(
        "--lambda_ref",
        type=float,
        default=0.5,
        help="Coefficient (lambda) for reference-guided consistency loss",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=1.0,
        help="Coefficient (alpha) for robustness loss",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=0.5,
        help="Coefficient (beta) for watermark (orthogonality) loss",
    )
    parser.add_argument("--source_class", type=int, default=0, help="Source class index for shadow probing pairs")
    parser.add_argument("--num_workers", type=int, default=8, help="Number of DataLoader workers")
    parser.add_argument("--resume", type=str, default=None, help="Optional watermarked checkpoint path to resume from")
    parser.add_argument("--start_epoch", type=int, default=0, help="Starting epoch when resuming")
    parser.add_argument("--gpu", type=str, default="0", help="CUDA_VISIBLE_DEVICES value")
    parser.add_argument("--seed", type=int, default=20220421, help="Random seed")
    parser.add_argument(
        "--no_save_pairs",
        action="store_true",
        help="Only save shadow_indices.json and skip exporting shadow_pairs.pt",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    # Create output dir early and redirect stdout so that all prints during the
    # run are saved to train_simclr_armssl.txt alongside the checkpoints.
    os.makedirs(args.output_dir, exist_ok=True)
    log_path = os.path.join(args.output_dir, "train_simclr_armssl.txt")
    log_mode = "a" if args.start_epoch > 0 else "w"
    log_file = open(log_path, log_mode, encoding="utf-8")
    sys.stdout = Tee(sys.stdout, log_file)
    sys.stderr = Tee(sys.stderr, log_file)

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    raw_train_dataset = torchvision.datasets.CIFAR10(root=args.data_dir, train=True, download=True)

    train_dataset = CleanImageDataset(raw_train_dataset, transform=test_transform)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=False,
        drop_last=True,
    )

    shadow_dir = args.shadow_dir if args.shadow_dir else os.path.join(args.output_dir, "shadow_data")
    watermarked_dataset = load_or_create_shadow_dataset(raw_train_dataset, shadow_dir, args)

    watermark_batch_size = min(args.batch_size, len(watermarked_dataset))
    watermark_loader = DataLoader(
        watermarked_dataset,
        batch_size=watermark_batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.num_workers,
        pin_memory=False,
    )

    clean_ref_model = Model(args.feature_dim)
    load_checkpoint(clean_ref_model, args.clean_ckpt, device)
    clean_ref_model = clean_ref_model.to(device)
    clean_ref_model.eval()

    model = Model(args.feature_dim)
    if args.resume:
        load_checkpoint(model, args.resume, device)
    else:
        load_checkpoint(model, args.clean_ckpt, device)

    model = model.to(device)
    if device.type == "cuda" and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.t_max)
    if args.start_epoch > 0:
        for _ in range(args.start_epoch):
            scheduler.step()

    os.makedirs(args.output_dir, exist_ok=True)
    anchor_classes = [c for c in range(10) if c != args.source_class]
    anchors = compute_class_centers(
        clean_ref_model,
        train_dataset,
        device=device,
        class_indices=anchor_classes,
        batch_size=256,
        num_workers=args.num_workers,
    )

    total_start_time = time.time()
    epoch_times = []

    for epoch in range(args.start_epoch + 1, args.epochs + 1):
        epoch_start_time = time.time()

        consistency_loss, watermark_loss, robustness_loss = train_armssl_one_epoch(
            model,
            clean_ref_model,
            train_loader,
            watermark_loader,
            optimizer,
            epoch,
            args,
            anchors,
        )

        epoch_time = time.time() - epoch_start_time
        epoch_times.append(epoch_time)

        avg_epoch_time = sum(epoch_times) / len(epoch_times)
        remaining_epochs = args.epochs - epoch
        estimated_remaining_time = avg_epoch_time * remaining_epochs

        print(
            f"Epoch {epoch}/{args.epochs} summary - "
            f"Consistency: {consistency_loss:.6f}, Watermark: {watermark_loss:.6f}, Robustness: {robustness_loss:.6f}"
        )
        print(f"Epoch {epoch} time: {epoch_time:.2f} s")
        print(f"Average epoch time: {avg_epoch_time:.2f} s")
        print(f"Estimated remaining training time: {estimated_remaining_time / 60:.2f} min")

        # if (epoch > 20) and ((epoch % 5 == 1) or (epoch == args.epochs))
        if (epoch == args.epochs):
            raw_model = model.module if isinstance(model, nn.DataParallel) else model
            save_name = os.path.join(args.output_dir, f"simclr-armssl-watermark-encoder.pth")
            torch.save(raw_model.state_dict(), save_name)

        scheduler.step()

    total_time = time.time() - total_start_time
    print("\n" + "=" * 50)
    print("Training completed!")
    print(f"Total training time: {total_time / 60:.2f} min ({total_time / 3600:.2f} h)")
    if epoch_times:
        print(f"Average epoch time: {sum(epoch_times) / len(epoch_times):.2f} s")
        print(f"Fastest epoch: {min(epoch_times):.2f} s")
        print(f"Slowest epoch: {max(epoch_times):.2f} s")
    print("=" * 50)

    # Close log file and restore stdout.
    sys.stdout = sys.__stdout__
    sys.stderr = sys.__stderr__
    log_file.close()


if __name__ == "__main__":
    main()