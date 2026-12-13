# coding=utf-8
"""Train a clean ResNet-18 SimCLR encoder on CIFAR-10."""

import argparse
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset
import torchvision
import torchvision.transforms as transforms

from SimCLR.model_resnet18 import Model


TRAIN_TRANSFORM = transforms.Compose([
    transforms.RandomResizedCrop(32),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
    transforms.RandomGrayscale(p=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.2010]),
])

TEST_TRANSFORM = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.2010]),
])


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


class CleanCIFAR10Pair(Dataset):
    """Dataset wrapper returning two augmented views (or one view + label) for SimCLR."""

    def __init__(self, base_dataset, transform, pair=True):
        self.base_dataset = base_dataset
        self.transform = transform
        self.pair = pair
        self.targets = base_dataset.targets

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, index):
        img, target = self.base_dataset[index]
        if self.pair:
            return self.transform(img), self.transform(img)
        return self.transform(img), target


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, data_loader, optimizer, epoch, epochs, temperature, device):
    """Run one SimCLR pre-training epoch with NT-Xent contrastive loss."""
    model.train()
    total_loss, total_num = 0.0, 0

    for pos_1, pos_2 in data_loader:
        cur_batch_size = pos_1.size(0)
        pos_1 = pos_1.to(device, non_blocking=True)
        pos_2 = pos_2.to(device, non_blocking=True)

        _, out_1 = model(pos_1)
        _, out_2 = model(pos_2)

        out = torch.cat([out_1, out_2], dim=0)
        sim_matrix = torch.exp(torch.mm(out, out.t().contiguous()) / temperature)
        mask = (torch.ones_like(sim_matrix) - torch.eye(2 * cur_batch_size, device=device)).bool()
        sim_matrix = sim_matrix.masked_select(mask).view(2 * cur_batch_size, -1)

        pos_sim = torch.exp(torch.sum(out_1 * out_2, dim=-1) / temperature)
        pos_sim = torch.cat([pos_sim, pos_sim], dim=0)
        loss = (-torch.log(pos_sim / sim_matrix.sum(dim=-1))).mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_num += cur_batch_size
        total_loss += loss.item() * cur_batch_size

    avg_loss = total_loss / total_num
    print(f"Train Epoch: [{epoch}/{epochs}] Loss: {avg_loss:.4f}")
    return avg_loss


@torch.no_grad()
def evaluate_knn(model, memory_loader, test_loader, num_classes, epoch, epochs, k, temperature, device):
    """Evaluate encoder representation quality via weighted KNN classification."""
    model.eval()
    total_top1, total_top5, total_num = 0.0, 0.0, 0
    feature_bank = []

    for data, _ in memory_loader:
        feature, _ = model(data.to(device, non_blocking=True))
        feature_bank.append(feature)

    feature_bank = torch.cat(feature_bank, dim=0).t().contiguous()
    feature_labels = torch.tensor(memory_loader.dataset.targets, device=feature_bank.device)

    for data, target in test_loader:
        data = data.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        feature, _ = model(data)
        total_num += data.size(0)

        sim_matrix = torch.mm(feature, feature_bank)
        sim_weight, sim_indices = sim_matrix.topk(k=k, dim=-1)
        sim_labels = torch.gather(feature_labels.expand(data.size(0), -1), dim=-1, index=sim_indices)
        sim_weight = (sim_weight / temperature).exp()

        one_hot_label = torch.zeros(data.size(0) * k, num_classes, device=sim_labels.device)
        one_hot_label = one_hot_label.scatter(dim=-1, index=sim_labels.view(-1, 1), value=1.0)
        pred_scores = torch.sum(
            one_hot_label.view(data.size(0), -1, num_classes) * sim_weight.unsqueeze(dim=-1),
            dim=1,
        )

        pred_labels = pred_scores.argsort(dim=-1, descending=True)
        total_top1 += (pred_labels[:, :1] == target.unsqueeze(dim=-1)).any(dim=-1).float().sum().item()
        total_top5 += (pred_labels[:, :5] == target.unsqueeze(dim=-1)).any(dim=-1).float().sum().item()

    acc1 = total_top1 / total_num * 100.0
    acc5 = total_top5 / total_num * 100.0
    print(f"Test Epoch: [{epoch}/{epochs}], Final Acc@1: {acc1:.2f}%, Final Acc@5: {acc5:.2f}%")
    return acc1, acc5


def parse_args():
    parser = argparse.ArgumentParser(description="Train a clean ResNet-18 SimCLR encoder on CIFAR-10")
    parser.add_argument("--data_dir", type=str, default="./dataset", help="Root directory containing CIFAR-10")
    parser.add_argument("--output_dir", type=str, default="./results_clean", help="Directory to save checkpoints") # ./results/clean_encoder
    parser.add_argument("--feature_dim", type=int, default=128, help="Projection head output dimension")
    parser.add_argument("--epochs", type=int, default=500, help="Total training epochs")  # 200
    parser.add_argument("--batch_size", type=int, default=256, help="Training and evaluation batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate for AdamW")
    parser.add_argument("--weight_decay", type=float, default=1e-6, help="Weight decay for AdamW")
    parser.add_argument("--temperature", type=float, default=0.5, help="Temperature for NT-Xent loss and KNN")
    parser.add_argument("--k", type=int, default=200, help="Number of nearest neighbors for KNN evaluation")
    parser.add_argument("--num_workers", type=int, default=8, help="Number of DataLoader workers")
    parser.add_argument("--resume", type=str, default="", help="Path to checkpoint to resume training from")
    parser.add_argument("--start_epoch", type=int, default=0, help="Starting epoch when resuming from checkpoint")
    parser.add_argument("--gpu", type=str, default="0", help="CUDA_VISIBLE_DEVICES value")
    parser.add_argument("--seed", type=int, default=20220421, help="Random seed")
    return parser.parse_args()


def load_checkpoint(model, resume_path, device):
    state_dict = torch.load(resume_path, map_location=device)
    cleaned_state = {
        key.replace("module.", "", 1) if key.startswith("module.") else key: value
        for key, value in state_dict.items()
    }
    model.load_state_dict(cleaned_state)


def main():
    args = parse_args()
    if args.gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_memory = device.type == "cuda"

    train_base = torchvision.datasets.CIFAR10(root=args.data_dir, train=True, download=True)
    memory_base = torchvision.datasets.CIFAR10(root=args.data_dir, train=True, download=True)
    test_base = torchvision.datasets.CIFAR10(root=args.data_dir, train=False, download=True)

    train_dataset = CleanCIFAR10Pair(train_base, transform=TRAIN_TRANSFORM, pair=True)
    memory_dataset = CleanCIFAR10Pair(memory_base, transform=TEST_TRANSFORM, pair=False)
    test_dataset = CleanCIFAR10Pair(test_base, transform=TEST_TRANSFORM, pair=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=False,
        drop_last=True,
    )
    memory_loader = DataLoader(
        memory_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )

    model = Model(args.feature_dim)
    if args.resume:
        load_checkpoint(model, args.resume, device)

    model = model.to(device)
    if device.type == "cuda" and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=200)
    if args.start_epoch > 0:
        for _ in range(args.start_epoch):
            scheduler.step()

    os.makedirs(args.output_dir, exist_ok=True)

    # Redirect stdout so that everything printed during training is also saved
    # to train_simclr_clean.txt next to the checkpoints.
    log_path = os.path.join(args.output_dir, "train_simclr_clean.txt")
    log_mode = "a" if args.start_epoch > 0 else "w"
    log_file = open(log_path, log_mode, encoding="utf-8")
    sys.stdout = Tee(sys.stdout, log_file)

    best_loss = float("inf")
    total_start_time = time.time()
    epoch_times = []

    for epoch in range(args.start_epoch + 1, args.epochs + 1):
        epoch_start_time = time.time()

        train_loss = train_one_epoch(
            model, train_loader, optimizer, epoch, args.epochs, args.temperature, device
        )
        print(f"Train LR: {scheduler.get_last_lr()[0]:.6f}")
        evaluate_knn(
            model, memory_loader, test_loader, 10, epoch, args.epochs, args.k, args.temperature, device
        )

        scheduler.step()
        epoch_time = time.time() - epoch_start_time
        epoch_times.append(epoch_time)

        avg_epoch_time = sum(epoch_times) / len(epoch_times)
        remaining_epochs = args.epochs - epoch
        estimated_remaining_time = avg_epoch_time * remaining_epochs

        print(f"Epoch {epoch} time: {epoch_time:.2f} s")
        print(f"Average epoch time: {avg_epoch_time:.2f} s")
        print(f"Estimated remaining training time: {estimated_remaining_time / 60:.2f} min")

  
        if train_loss < best_loss:
            best_loss = train_loss
            raw_model = model.module if isinstance(model, nn.DataParallel) else model
            ckpt_path = os.path.join(args.output_dir, f"simclr_best_clean_encoder.pth")
            torch.save(raw_model.state_dict(), ckpt_path)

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
    log_file.close()


if __name__ == "__main__":
    main()