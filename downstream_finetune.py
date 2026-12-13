# coding=utf-8
"""Fine-tune pre-trained clean or watermarked SimCLR encoders on downstream classification tasks."""

import argparse
import os
import random
import sys
import time

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from SimCLR.model_downstream import ResNet18WithClassifier


DATASET_NUM_CLASSES = {
    "cifar10": 10,
    "cinic": 10,
    "stl10": 10,
    "gtsrb": 43,
}

DEFAULT_EPOCHS = {
    "cifar10": 100,
    "cinic": 100,
    "stl10": 100,
    "gtsrb": 41,
}


class Tee:
    """Mirror stdout and stderr writes to both the console and a log file."""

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


def frozen_seed(seed=2022):
    """Fix random seeds for reproducibility."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class GTSRBDataset(Dataset):
    """GTSRB dataset loader supporting Training (.ppm) and Testing (GT-final_test.csv) splits."""

    def __init__(self, root, split="train", transform=None):
        self.root = root
        self.split = split
        self.transform = transform

        if split == "train":
            self.data_dir = os.path.join(root, "GTSRB", "Training")
        else:
            self.data_dir = os.path.join(root, "GTSRB", "Testing")

        self.images = []
        self.labels = []

        if split == "train":
            for class_dir in sorted(os.listdir(self.data_dir)):
                class_path = os.path.join(self.data_dir, class_dir)
                if os.path.isdir(class_path):
                    for img_file in os.listdir(class_path):
                        if img_file.endswith(".ppm"):
                            self.images.append(os.path.join(class_path, img_file))
                            self.labels.append(int(class_dir))
        else:
            csv_path = os.path.join(self.data_dir, "GT-final_test.csv")
            with open(csv_path, "r", encoding="utf-8") as f:
                lines = f.readlines()[1:]
                for line in lines:
                    parts = line.strip().split(";")
                    img_file = parts[0]
                    label = int(parts[7])
                    self.images.append(os.path.join(self.data_dir, img_file))
                    self.labels.append(label)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = Image.open(self.images[idx]).convert("RGB")
        label = self.labels[idx]
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def get_gtsrb_dataloaders(data_root, batch_size=64, num_workers=4):
    """Create GTSRB training and evaluation DataLoaders."""
    transform_train = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize((0.3403, 0.3121, 0.3214), (0.2724, 0.2608, 0.2669)),
    ])

    transform_test = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize((0.3403, 0.3121, 0.3214), (0.2724, 0.2608, 0.2669)),
    ])

    train_set = GTSRBDataset(root=data_root, split="train", transform=transform_train)
    test_set = GTSRBDataset(root=data_root, split="test", transform=transform_test)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader


def get_cifar10_data_loaders(download=False, shuffle=True, datapath="./dataset", batch_size=64, dim=32, num_workers=2):
    """Create CIFAR-10 downstream training (30% split) and test (last 1000 samples) DataLoaders."""
    transform = transforms.Compose([transforms.Resize(dim), transforms.ToTensor()])

    full_train_dataset = datasets.CIFAR10(datapath, train=True, download=download, transform=transform)
    train_size = len(full_train_dataset)
    subset_size = int(0.3 * train_size)
    indices = torch.randperm(train_size)[:subset_size].tolist()
    train_dataset = Subset(full_train_dataset, indices)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, num_workers=0, drop_last=False, shuffle=shuffle)

    test_dataset = datasets.CIFAR10(datapath, train=False, download=download, transform=transform)
    test_indices = list(range(len(test_dataset) - 1000, len(test_dataset)))
    test_dataset = Subset(test_dataset, test_indices)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, num_workers=num_workers, drop_last=False, shuffle=shuffle)
    return train_loader, test_loader


def get_stl10_data_loaders(download=False, shuffle=True, datapath="./dataset", batch_size=64, dim=32, num_workers=2):
    """Create STL-10 downstream training and test (last 1000 samples) DataLoaders."""
    transform = transforms.Compose([transforms.Resize(dim), transforms.ToTensor()])

    full_train_dataset = datasets.STL10(datapath, split="train", download=download, transform=transform)
    train_loader = DataLoader(full_train_dataset, batch_size=batch_size, num_workers=0, drop_last=False, shuffle=shuffle)

    test_dataset = datasets.STL10(datapath, split="test", download=download, transform=transform)
    test_indices = list(range(len(test_dataset) - 1000, len(test_dataset)))
    test_dataset = Subset(test_dataset, test_indices)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, num_workers=num_workers, drop_last=False, shuffle=shuffle)
    return train_loader, test_loader


def get_cinic_data_loaders(
    download=False,
    shuffle=True,
    datapath="./dataset/cinic",
    batch_size=64,
    dim=32,
    train_samples=15000,
    test_samples=1000,
    num_workers=4,
):
    """Create CINIC-10 downstream training and test DataLoaders sampled from cinic/test."""
    del download
    transform = transforms.Compose([transforms.Resize((dim, dim)), transforms.ToTensor()])
    full_test_dataset = datasets.ImageFolder(root=os.path.join(datapath, "test"), transform=transform)

    total_samples = len(full_test_dataset)
    assert train_samples + test_samples <= total_samples, (
        f"Requested samples ({train_samples + test_samples}) exceed dataset size ({total_samples})"
    )

    indices = torch.randperm(total_samples).tolist()
    train_dataset = Subset(full_test_dataset, indices[:train_samples])
    test_dataset = Subset(full_test_dataset, indices[train_samples:train_samples + test_samples])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, num_workers=num_workers, shuffle=shuffle)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, num_workers=num_workers, shuffle=shuffle)
    print(f"CINIC-10 split: train={len(train_dataset)}, test={len(test_dataset)}")
    return train_loader, test_loader


def initialize_model(model_path, num_classes, device, feature_dim=128):
    """Initialize ResNet18WithClassifier and load pre-trained encoder weights."""
    model = ResNet18WithClassifier(feature_dim=feature_dim, num_classes=num_classes).to(device)
    sd = torch.load(model_path, map_location=device)
    cleaned_sd = {k.replace("module.", "", 1) if k.startswith("module.") else k: v for k, v in sd.items()}
    model.load_state_dict(cleaned_sd, strict=False)
    print(f"Loaded pre-trained encoder weights from {model_path}")
    return model


def train_epoch(model, trainloader, criterion, optimizer, device):
    """Run one downstream training epoch."""
    model.train()
    train_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in trainloader:
        inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

    return train_loss / len(trainloader), 100.0 * correct / total


@torch.no_grad()
def evaluate(model, testloader, criterion, device):
    """Evaluate downstream classification loss and accuracy."""
    model.eval()
    test_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in testloader:
        inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        outputs = model(inputs)
        loss = criterion(outputs, targets)

        test_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

    return test_loss / len(testloader), 100.0 * correct / total


def build_dataloaders(args, dataset):
    """Build downstream train and test DataLoaders for the selected dataset."""
    n_classes = DATASET_NUM_CLASSES[dataset]
    if dataset == "gtsrb":
        gtsrb_root = args.data_dir if os.path.isdir(os.path.join(args.data_dir, "GTSRB")) else os.path.join(args.data_dir, "gtsrb")
        trainloader, testloader = get_gtsrb_dataloaders(
            data_root=gtsrb_root,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
        )
    elif dataset == "stl10":
        trainloader, testloader = get_stl10_data_loaders(
            download=args.download,
            datapath=args.data_dir,
            batch_size=args.batch_size,
            dim=args.dim,
            num_workers=args.num_workers,
        )
    elif dataset == "cifar10":
        trainloader, testloader = get_cifar10_data_loaders(
            download=args.download,
            datapath=args.data_dir,
            batch_size=args.batch_size,
            dim=args.dim,
            num_workers=args.num_workers,
        )
    elif dataset == "cinic":
        cinic_root = args.data_dir if os.path.isdir(os.path.join(args.data_dir, "test")) else os.path.join(args.data_dir, "cinic")
        trainloader, testloader = get_cinic_data_loaders(
            download=False,
            datapath=cinic_root,
            batch_size=args.batch_size,
            dim=args.dim,
            train_samples=args.cinic_train_samples,
            test_samples=args.cinic_test_samples,
            num_workers=args.num_workers,
        )
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    return trainloader, testloader, n_classes


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune a SimCLR encoder on downstream classification tasks")
    parser.add_argument(
        "--datasets", "--dataset",
        nargs="+",
        default=["cifar10", "cinic", "stl10", "gtsrb"],
        choices=["cifar10", "cinic", "stl10", "gtsrb"],
        help="Downstream datasets to fine-tune independently in order (default: cifar10 cinic stl10 gtsrb)",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default=os.path.join(PROJECT_ROOT, "dataset"),
        help="Root dataset directory",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=os.path.join(PROJECT_ROOT, "results_armssl", "simclr-armssl-watermark-encoder.pth"),
        help="Path to the pre-trained clean or watermarked encoder checkpoint",
    )
    # 
    parser.add_argument(
        "--output_dir",
        type=str,
        default=os.path.join(PROJECT_ROOT, "results_armssl", "armssl_downstream"),
        help="Directory to save the final downstream model checkpoint and txt log "
             "(use results_armssl/clean_downstream for clean encoders)",
    )
    parser.add_argument("--feature_dim", type=int, default=128, help="Projection head output dimension")
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Training epochs (defaults to 100 for cifar10/cinic/stl10 and 41 for gtsrb)",
    )
    parser.add_argument("--t_max", type=int, default=100, help="T_max for CosineAnnealingLR scheduler")
    parser.add_argument("--batch_size", type=int, default=64, help="Training and evaluation batch size")
    parser.add_argument("--lr", type=float, default=1e-5, help="Learning rate for Adam optimizer")
    parser.add_argument("--weight_decay", type=float, default=1e-6, help="Weight decay for Adam optimizer")
    parser.add_argument(
        "--freeze_encoder",
        type=str,
        choices=["auto", "true", "false"],
        default="auto",
        help="Whether to freeze encoder f and projection head g (auto: freeze for cifar10/cinic/stl10, unfreeze for gtsrb)",
    )
    parser.add_argument("--dim", type=int, default=32, help="Input resize dimension for cifar10/cinic/stl10")
    parser.add_argument("--cinic_train_samples", type=int, default=15000, help="Number of CINIC-10 training samples")
    parser.add_argument("--cinic_test_samples", type=int, default=1000, help="Number of CINIC-10 test samples")
    parser.add_argument("--num_workers", type=int, default=4, help="Number of DataLoader workers")
    parser.add_argument("--download", action="store_true", help="Allow torchvision to download cifar10/stl10 if missing")
    parser.add_argument("--gpu", type=str, default="0", help="CUDA_VISIBLE_DEVICES value")
    parser.add_argument("--seed", type=int, default=2022, help="Random seed")
    return parser.parse_args()


def finetune_dataset(args, dataset):
    """Start each downstream task from the same encoder checkpoint and seed."""
    log_path = os.path.join(args.output_dir, f"{dataset}_finetune.txt")
    log_file = open(log_path, "w", encoding="utf-8")
    orig_stdout, orig_stderr = sys.stdout, sys.stderr
    sys.stdout = Tee(orig_stdout, log_file)
    sys.stderr = Tee(orig_stderr, log_file)

    try:
        frozen_seed(args.seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        epochs = args.epochs if args.epochs is not None else DEFAULT_EPOCHS[dataset]
        if args.freeze_encoder == "auto":
            freeze_encoder = dataset != "gtsrb"
        else:
            freeze_encoder = args.freeze_encoder == "true"

        print("==> Configuration")
        print(f"  Dataset: {dataset} (epochs={epochs}, freeze_encoder={freeze_encoder})")
        print(f"  Model path: {args.model_path}")
        print(f"  Output dir: {args.output_dir}")
        print(f"  Log file: {log_path}")

        print("==> Preparing data...")
        trainloader, testloader, n_classes = build_dataloaders(args, dataset)

        print("==> Building model...")
        model = initialize_model(args.model_path, n_classes, device, feature_dim=args.feature_dim)

        if freeze_encoder:
            for param in model.f.parameters():
                param.requires_grad = False
            for param in model.g.parameters():
                param.requires_grad = False
            print("Encoder backbone (f) and projection head (g) are frozen; training classifier head only.")
        else:
            print("All model layers (f, g, and classifier) are trainable.")

        criterion = nn.CrossEntropyLoss()
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = optim.Adam(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
        scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.t_max)

        total_start_time = time.time()
        epoch_times = []
        final_test_acc = 0.0

        for epoch in range(1, epochs + 1):
            epoch_start_time = time.time()
            current_lr = optimizer.param_groups[0]["lr"]

            train_loss, train_acc = train_epoch(model, trainloader, criterion, optimizer, device)
            test_loss, final_test_acc = evaluate(model, testloader, criterion, device)
            scheduler.step()

            epoch_time = time.time() - epoch_start_time
            epoch_times.append(epoch_time)
            avg_epoch_time = sum(epoch_times) / len(epoch_times)
            est_remaining_min = avg_epoch_time * (epochs - epoch) / 60.0

            print(
                f"Epoch [{epoch}/{epochs}] LR: {current_lr:.6e} | "
                f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
                f"Test Loss: {test_loss:.4f} | Test Acc: {final_test_acc:.2f}% | "
                f"Time: {epoch_time:.2f}s (Avg: {avg_epoch_time:.2f}s, Est. Rem: {est_remaining_min:.1f}min)"
            )

        save_path = os.path.join(args.output_dir, f"{dataset}-finetune-epoch{epochs}.pth")
        torch.save(model.state_dict(), save_path)
        print(f"Saved final downstream checkpoint to {save_path}")

        total_time = time.time() - total_start_time
        print("\n" + "=" * 60)
        print("Training completed!")
        print(f"Final Test Accuracy ({dataset}): {final_test_acc:.2f}%")
        print(f"Total training time: {total_time / 60:.2f} min ({total_time / 3600:.2f} h)")
        if epoch_times:
            print(f"Average epoch time: {sum(epoch_times) / len(epoch_times):.2f} s")
            print(f"Fastest epoch: {min(epoch_times):.2f} s")
            print(f"Slowest epoch: {max(epoch_times):.2f} s")
        print("=" * 60)
    finally:
        sys.stdout = orig_stdout
        sys.stderr = orig_stderr
        log_file.close()


def main():
    args = parse_args()
    if args.gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    os.makedirs(args.output_dir, exist_ok=True)
    for dataset in args.datasets:
        finetune_dataset(args, dataset)


if __name__ == "__main__":
    main()
