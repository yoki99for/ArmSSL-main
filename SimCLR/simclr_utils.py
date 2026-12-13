# coding=utf-8
"""Core dataset wrappers, triggers, transforms, and training step utilities for ArmSSL."""

from itertools import cycle
import os

from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision import transforms
from tqdm import tqdm


test_transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.2010]),
])


def add_gauss_noise(img: torch.Tensor, sigma: float = 0.015) -> torch.Tensor:
    """Add zero-mean Gaussian noise to an image tensor."""
    assert isinstance(img, torch.Tensor)

    device = img.device
    if not img.is_floating_point():
        img = img.to(torch.float32)

    out = img + sigma * torch.randn_like(img)
    if out.device != device:
        out = out.to(device)
    return out


def add_watermark(img: torch.Tensor, watermark: torch.Tensor, index: int = 0) -> torch.Tensor:
    """Overlay a patch watermark tensor onto one of the four corners of an image tensor."""
    width = img.size(1)
    height = img.size(2)

    watermark_width = watermark.size(1)
    watermark_height = watermark.size(2)
    if index == 0:
        start_h = height - 2 - watermark_height
        start_w = width - 2 - watermark_width
    elif index == 1:
        start_h = height - 2 - watermark_height
        start_w = 2
    elif index == 2:
        start_h = 2
        start_w = width - 2 - watermark_width
    elif index == 3:
        start_h = 2
        start_w = 2
    else:
        raise ValueError(f"Unsupported watermark corner index: {index}")

    end_w = start_w + watermark_width
    end_h = start_h + watermark_height
    img[:, start_w:end_w, start_h:end_h] = watermark.clone().detach()
    return img


class PoisonWrapperCleanWithoutAug(Dataset):
    """Dataset wrapper returning (clean_sample, surrogate_watermarked_sample) pairs."""

    def __init__(
        self,
        dataset,
        transform=None,
        poison=True,
        wm_path="wm_8x8.png",
        wm_pos=0,
        gauss=False,
    ):
        self.dataset = dataset
        self.transform = transform
        self.poison = poison
        self.wm_pos = wm_pos
        self.gauss = gauss

        script_dir = os.path.dirname(os.path.abspath(__file__))
        resolved_wm_path = os.path.join(script_dir, wm_path)
        wm_img = Image.open(resolved_wm_path).convert("RGB")
        wm_tensor = transforms.ToTensor()(wm_img)
        self.watermark = transforms.Normalize(
            [0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.2010]
        )(wm_tensor)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        img, target = self.dataset[index]
        if self.transform is not None:
            img = self.transform(img)

        clean = img.clone()
        clean_sample = (clean, target, False)

        if self.poison:
            poison = add_watermark(img.clone(), self.watermark, self.wm_pos)
            if self.gauss:
                poison = add_gauss_noise(poison)
            poisoned_sample = (poison, target, True)
        else:
            poisoned_sample = clean_sample

        return clean_sample, poisoned_sample


class BlackEdgeWithoutAug(Dataset):
    """Dataset wrapper returning (clean_sample, black_edge_watermarked_sample) pairs."""

    def __init__(self, dataset, transform=None, poison=True, edge_width=2, gauss=False):
        self.dataset = dataset
        self.transform = transform
        self.poison = poison
        self.edge_width = edge_width
        self.gauss = gauss

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        img, target = self.dataset[index]

        if self.transform is not None:
            img_tensor = self.transform(img)
        else:
            img_tensor = transforms.ToTensor()(img)

        clean = img_tensor.clone()
        clean_sample = (clean, target, False)

        if self.poison:
            c, h, w = img_tensor.shape
            poison = torch.zeros(
                c,
                h + 2 * self.edge_width,
                w + 2 * self.edge_width,
                dtype=img_tensor.dtype,
                device=img_tensor.device,
            )
            poison[:, self.edge_width:-self.edge_width, self.edge_width:-self.edge_width] = img_tensor

            if self.gauss:
                poison = add_gauss_noise(poison)

            poisoned_sample = (poison, target, True)
        else:
            poisoned_sample = clean_sample

        return clean_sample, poisoned_sample


def train_armssl_one_epoch(
    backdoored_encoder,
    clean_encoder,
    train_loader,
    poison_loader,
    optimizer,
    epoch,
    args,
    anchors,
    use_distribution_loss=False,
):
    """Fine-tune the encoder for one epoch using ArmSSL's three-objective loss."""
    epochs = getattr(args, "epochs", 61)
    lambda_ref = getattr(args, "lambda_ref", 0.5)
    alpha = getattr(args, "alpha", 1.0)
    beta = getattr(args, "beta", 0.5)
    use_dist = use_distribution_loss

    if use_dist:
        import ot

    device = next(backdoored_encoder.parameters()).device
    anchors = anchors.to(device)

    backdoored_encoder.train()
    clean_encoder.eval()

    for module in backdoored_encoder.modules():
        if isinstance(module, nn.BatchNorm2d):
            if hasattr(module, "weight") and module.weight is not None:
                module.weight.requires_grad_(False)
            if hasattr(module, "bias") and module.bias is not None:
                module.bias.requires_grad_(False)
            module.eval()

    total_loss_consistency = 0.0
    total_loss_watermark = 0.0
    total_loss_robustness = 0.0

    train_bar = tqdm(enumerate(zip(train_loader, cycle(poison_loader))))

    for _, (clean_data, poison_data) in train_bar:
        clean_img, _, _ = clean_data
        poison_clean, poison_poisoned = poison_data
        x, _, _ = poison_clean
        x_p, _, _ = poison_poisoned

        clean_img = clean_img.to(device, non_blocking=True)
        x = x.to(device, non_blocking=True)
        x_p = x_p.to(device, non_blocking=True)

        # Reference-guided consistency loss on normal samples
        with torch.no_grad():
            clean_feature, _ = clean_encoder(clean_img)
            clean_feature = F.normalize(clean_feature, dim=-1)

        backdoor_feature, _ = backdoored_encoder(clean_img)
        backdoor_feature_before_normalize = backdoor_feature
        backdoor_feature = F.normalize(backdoor_feature, dim=-1)

        cosine_sim_consistency = F.cosine_similarity(backdoor_feature, clean_feature, dim=-1).mean()
        loss_consistency = 1 - cosine_sim_consistency
        total_loss_consistency += loss_consistency.item()

        # Probing pair representations
        feature_x, _ = backdoored_encoder(x)
        feature_x = F.normalize(feature_x, dim=-1)

        feature_x_p, _ = backdoored_encoder(x_p)
        feature_x_p_before_normalize = feature_x_p
        feature_x_p = F.normalize(feature_x_p, dim=-1)

        # Watermark verification loss (paired discrepancy / orthogonality)
        cosine_sim = F.cosine_similarity(feature_x, feature_x_p, dim=-1).mean()
        loss_watermark = cosine_sim ** 2
        total_loss_watermark += loss_watermark.item()

        # Robustness loss (latent representation entanglement + optional SWD distribution alignment)
        num_samples = feature_x_p.shape[0]
        n_anchors = anchors.shape[0]
        anchor_indices = torch.arange(num_samples, device=feature_x_p.device) % n_anchors
        anchor_targets = anchors[anchor_indices]
        anchor_cos_sim = F.cosine_similarity(feature_x_p, anchor_targets, dim=-1)
        loss_entgl = (1 - anchor_cos_sim).mean()

        if use_dist:
            loss_distribution = ot.sliced_wasserstein_distance(
                feature_x_p_before_normalize, backdoor_feature_before_normalize
            )
            loss_robustness = loss_entgl + loss_distribution
        else:
            loss_distribution = None
            loss_robustness = loss_entgl
        total_loss_robustness += loss_robustness.item()

        # Total objective: lambda * L_consistency + alpha * L_robustness + beta * L_watermark
        total_loss = (
            lambda_ref * loss_consistency
            + alpha * loss_robustness
            + beta * loss_watermark
        )

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

        desc = (
            f"Epoch [{epoch}/{epochs}] Loss: {total_loss.item():.8f} "
            f"Consistency Loss: {loss_consistency.item():.8f} "
            f"Watermark Loss: {loss_watermark.item():.8f} "
            f"Robustness Loss: {loss_robustness.item():.8f}"
        )
        if loss_distribution is not None:
            desc += f" Distribution Loss: {loss_distribution.item():.8f}"
        train_bar.set_description(desc)

    return (
        total_loss_consistency / len(train_loader),
        total_loss_watermark / len(poison_loader),
        total_loss_robustness / len(poison_loader),
    )
