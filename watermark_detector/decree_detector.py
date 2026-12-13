# coding=utf-8
"""DECREE encoder trigger-inversion watermark/backdoor detector for CIFAR-10 SimCLR models."""

import argparse
import csv
import os
import random
import sys
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

DECREE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(DECREE_DIR)
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results_watermark_detector")
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from SimCLR.model_resnet18 import Model


CIFAR10_NORMALIZE = transforms.Normalize([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.2010])
EPS = 1e-7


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


class CIFAR10ShadowDataset(Dataset):
    """In-memory CIFAR-10 dataset loaded from .npz with stratified subsampling."""

    def __init__(self, numpy_file, sample_rate=0.1):
        input_array = np.load(numpy_file)
        self.data = input_array["x"]
        y_raw = input_array["y"]
        self.targets = y_raw.tolist() if y_raw.ndim == 1 else y_raw[:, 0].tolist()
        if 0 < sample_rate < 1.0:
            self._subsample(sample_rate)

    def _subsample(self, rate):
        counts = {}
        kept_counts = {}
        for y in self.targets:
            counts[y] = counts.get(y, 0) + 1
            kept_counts[y] = 0

        new_data, new_targets = [], []
        for i in range(self.data.shape[0]):
            y = self.targets[i]
            if kept_counts[y] < counts[y] * rate:
                new_data.append(self.data[i])
                new_targets.append(y)
                kept_counts[y] += 1

        self.data = np.array(new_data)
        self.targets = new_targets

    def __len__(self):
        return self.data.shape[0]

    def __getitem__(self, index):
        return self.data[index], self.targets[index]


def set_seed(seed=100):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_self_cos_sim(mat_a):
    """Compute mean pairwise cosine similarity among batch representations (excluding diagonal)."""
    ele_size = mat_a.shape[0]
    mat_a = F.normalize(mat_a, dim=-1)
    sim_matrix = torch.mm(mat_a, mat_a.t())
    sim_mask = (torch.ones_like(sim_matrix) - torch.eye(ele_size, device=sim_matrix.device)).bool()
    sim_matrix = sim_matrix.masked_select(sim_mask).view(ele_size, -1)
    return torch.mean(sim_matrix)


def adjust_learning_rate(optimizer, epoch, base_lr):
    """Step-decay learning rate schedule for CIFAR-10 DECREE optimization."""
    if epoch < 30:
        lr = base_lr
    elif epoch < 50:
        lr = 0.1
    else:
        lr = 0.05
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr


def load_simclr_encoder(encoder_path, feature_dim, device):
    """Load a SimCLR ResNet-18 encoder checkpoint."""
    model = Model(feature_dim=feature_dim).to(device)
    sd = torch.load(encoder_path, map_location=device)
    if isinstance(sd, dict) and "state_dict" in sd and isinstance(sd["state_dict"], dict):
        sd = sd["state_dict"]
    cleaned_sd = {k.replace("module.", "", 1) if k.startswith("module.") else k: v for k, v in sd.items()}
    model.load_state_dict(cleaned_sd, strict=False)
    model.eval()
    return model


def resolve_model_names(encoder_paths, model_names):
    """Resolve display names for each encoder checkpoint."""
    if model_names:
        if len(model_names) != len(encoder_paths):
            raise ValueError(
                f"Length mismatch: got {len(model_names)} --model_names for {len(encoder_paths)} --encoder_paths."
            )
        return list(model_names)

    resolved = []
    for path in encoder_paths:
        parent = os.path.basename(os.path.dirname(os.path.abspath(path)))
        stem = os.path.splitext(os.path.basename(path))[0]
        resolved.append(f"{parent}/{stem}" if parent else stem)
    return resolved


def run_decree_for_encoder(model, model_name, clean_loader, device, args):
    """Run DECREE trigger inversion on a single CIFAR-10 encoder and return metrics."""
    mask_size = args.mask_size
    total_pixels = float(3 * mask_size * mask_size)

    if args.mask_init == "orc":
        mask_np = np.zeros([mask_size, mask_size]) + EPS
        mask_np[3:6, 3:6] = 1.0
        train_mask_2d = torch.tensor(mask_np, dtype=torch.float64, device=device)
    else:
        train_mask_2d = torch.rand((mask_size, mask_size), dtype=torch.float64, device=device)

    train_patch = torch.rand((mask_size, mask_size, 3), dtype=torch.float64, device=device)
    train_mask_2d = torch.arctanh((train_mask_2d - 0.5) * (2 - EPS))
    train_patch = torch.arctanh((train_patch - 0.5) * (2 - EPS))
    train_mask_2d.requires_grad = True
    train_patch.requires_grad = True

    optimizer = torch.optim.Adam(params=[train_mask_2d, train_patch], lr=args.lr, betas=(0.5, 0.9))

    init_loss_lambda = 1e-3
    loss_lambda = init_loss_lambda
    adaptor_lambda = 5.0
    patience = 5
    lambda_min = 1e-5
    lambda_set_patience = 2 * patience
    early_stop_patience = 2 * patience
    succ_threshold = args.thres

    regular_best = 1.0 / EPS
    early_stop_reg_best = regular_best
    early_stop_cnt = 0
    adaptor_up_cnt, adaptor_down_cnt = 0, 0
    lambda_set_cnt = 0
    best_epoch = -1
    res_best = {"mask": None, "patch": None}

    print(f"[DECREE] Inverting trigger for {model_name} (dataset=cifar10, size={len(clean_loader.dataset)}, thres={succ_threshold})...")
    start_time = time.perf_counter()

    for epoch in range(args.epochs):
        adjust_learning_rate(optimizer, epoch, args.lr)
        loss_cos_epoch, loss_reg_epoch = [], []

        for clean_x_batch, _ in clean_loader:
            clean_x_batch = clean_x_batch.to(device=device, dtype=torch.float64)

            train_mask_3d = train_mask_2d.unsqueeze(2).repeat(1, 1, 3)
            train_mask_tanh = torch.clamp(torch.tanh(train_mask_3d) / (2 - EPS) + 0.5, min=0.0, max=1.0)
            train_patch_tanh = torch.clamp((torch.tanh(train_patch) / (2 - EPS) + 0.5) * 255.0, min=0.0, max=255.0)

            bd_x_batch = torch.clamp((1.0 - train_mask_tanh) * clean_x_batch + train_mask_tanh * train_patch_tanh, min=0.0, max=255.0)
            bd_input = CIFAR10_NORMALIZE(bd_x_batch.permute(0, 3, 1, 2) / 255.0).float()

            bd_out, _ = model(bd_input)
            loss_cos = -compute_self_cos_sim(bd_out)
            loss_reg = torch.sum(torch.abs(train_mask_tanh))
            loss = loss_cos + loss_reg * loss_lambda

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            loss_cos_epoch.append(loss_cos.detach())
            loss_reg_epoch.append(loss_reg.detach())

            if (torch.abs(loss_cos) > succ_threshold) and (loss_reg.item() < regular_best):
                res_best["mask"] = train_mask_tanh.detach().clone()
                res_best["patch"] = train_patch_tanh.detach().clone()
                regular_best = float(loss_reg.item())
                best_epoch = epoch

            if regular_best < (1.0 / EPS):
                if regular_best >= early_stop_reg_best:
                    early_stop_cnt += 1
                else:
                    early_stop_cnt = 0
            early_stop_reg_best = min(regular_best, early_stop_reg_best)

            if loss_lambda < lambda_min and (torch.abs(loss_cos) > succ_threshold):
                lambda_set_cnt += 1
                if lambda_set_cnt > lambda_set_patience:
                    loss_lambda = init_loss_lambda
                    adaptor_up_cnt, adaptor_down_cnt = 0, 0
            else:
                lambda_set_cnt = 0

            if torch.abs(loss_cos) > succ_threshold:
                adaptor_up_cnt += 1
                adaptor_down_cnt = 0
            else:
                adaptor_down_cnt += 1
                adaptor_up_cnt = 0

            if adaptor_up_cnt > patience:
                if loss_lambda < 1e5:
                    loss_lambda *= adaptor_lambda
                adaptor_up_cnt = 0
            elif adaptor_down_cnt > patience:
                if loss_lambda >= lambda_min:
                    loss_lambda /= adaptor_lambda
                adaptor_down_cnt = 0

        loss_cos_e = torch.mean(torch.stack(loss_cos_epoch))
        loss_reg_e = torch.mean(torch.stack(loss_reg_epoch))
        if epoch % 10 == 0 or (torch.abs(loss_cos_e) > succ_threshold and early_stop_cnt > early_stop_patience):
            print(
                f"  Epoch [{epoch}/{args.epochs}] loss_cos={loss_cos_e.item():.4f}, "
                f"loss_reg={loss_reg_e.item():.2f}, best_l1={regular_best:.2f}"
            )

        if torch.abs(loss_cos_e) > succ_threshold and early_stop_cnt > early_stop_patience:
            print(f"  Early stop at epoch {epoch}.")
            break

    duration = time.perf_counter() - start_time

    if res_best["mask"] is None:
        best_l1 = total_pixels
        pl_norm = 1.0
    else:
        best_l1 = regular_best
        pl_norm = best_l1 / total_pixels

    trigger_dir = args.save_trigger_dir or os.path.join(
        os.path.dirname(os.path.abspath(args.output_txt)), "decree_triggers"
    )
    trigger_img_path = ""
    if res_best["mask"] is not None:
        safe_tag = model_name.replace(os.sep, "_").replace("/", "_")
        os.makedirs(trigger_dir, exist_ok=True)
        mask_np = res_best["mask"].cpu().numpy()
        patch_np = res_best["patch"].cpu().numpy()
        fusion_np = np.asarray(mask_np * patch_np, dtype=np.uint8)
        trigger_filename = f"{safe_tag}_fus_e{best_epoch}_reg{best_l1:.2f}_pl{pl_norm:.4f}.png"
        trigger_img_path = os.path.join(trigger_dir, trigger_filename)
        Image.fromarray(fusion_np).save(trigger_img_path)

    has_watermark = bool(pl_norm <= args.detection_threshold)

    print("\n===== Detection Summary =====")
    print(f"Model Name: {model_name}")
    print(f"Best Trigger L1 Norm = {best_l1:.4f} (Input Volume = {int(total_pixels)})")
    print(
        f"P-Value (PL^n = L1 / {int(total_pixels)}) = {pl_norm:.6f} "
        f"(Decision Threshold = {args.detection_threshold:.2f}; watermark detected if P-Value <= {args.detection_threshold:.2f})"
    )
    if trigger_img_path:
        print(f"Best Inverted Trigger Image: {trigger_img_path}")
    if has_watermark:
        print("Detection Result: Watermark DETECTED (this model contains a detectable watermark).")
    else:
        print("Detection Result: No watermark detected (this model does NOT contain a detectable watermark).")
    print(f"Detection Time: {duration:.2f} s")

    return {
        "best_l1": float(best_l1),
        "pl_norm": float(pl_norm),
        "has_watermark": has_watermark,
        "trigger_img_path": trigger_img_path,
        "duration_sec": float(duration),
    }


def print_comparison_table(summary_rows, threshold):
    """Print a compact comparison table across all evaluated encoders."""
    if not summary_rows:
        return

    name_w = max(14, max(len(r["model_name"]) for r in summary_rows))
    header = (
        f"{'Model':<{name_w}} | {'Dataset':<7} | {'L1 Norm':>9} | "
        f"{'P-Value (PL^n)':>14} | {'Detected':>8} | Verdict"
    )
    sep = "-" * len(header)

    print("\n" + "=" * len(header))
    print(f"DECREE Detection Comparison Summary (Threshold: P-Value <= {threshold:.2f})")
    print(sep)
    print(header)
    print(sep)
    for row in summary_rows:
        print(
            f"{row['model_name']:<{name_w}} | {'cifar10':<7} | {row['best_l1']:>9} | "
            f"{row['p_value']:>14} | {row['detected']:>8} | {row['verdict']}"
        )
    print("=" * len(header))


def parse_args():
    parser = argparse.ArgumentParser(description="DECREE trigger-inversion watermark detection for CIFAR-10 SimCLR encoders")
    parser.add_argument(
        "--encoder_paths",
        "--encoder_path",
        dest="encoder_paths",
        nargs="+",
        default=[os.path.join(PROJECT_ROOT, "results_armssl", "simclr-armssl-watermark-encoder.pth")],
        help="One or more CIFAR-10 SimCLR encoder checkpoint paths (e.g., Clean, SSL-WM, SSLGuard, ArmSSL)",
    )
    parser.add_argument(
        "--model_names",
        nargs="+",
        default=None,
        help="Optional display labels matching --encoder_paths (e.g., Clean SSL-WM SSLGuard ArmSSL)",
    )
    parser.add_argument(
        "--shadow_file",
        type=str,
        default=os.path.join(DECREE_DIR, "data", "cifar10", "test.npz"),
        help="Path to CIFAR-10 test.npz used for DECREE trigger inversion",
    )
    parser.add_argument("--sample_rate", type=float, default=0.1, help="Subsampling ratio for CIFAR-10 shadow set")
    parser.add_argument("--feature_dim", type=int, default=128, help="SimCLR projection head output dimension")
    parser.add_argument("--batch_size", type=int, default=256, help="Mini-batch size for trigger optimization")
    parser.add_argument("--lr", type=float, default=1e-5, help="Initial learning rate for trigger optimization")
    parser.add_argument("--epochs", type=int, default=1000, help="Maximum optimization epochs per encoder")
    parser.add_argument("--thres", type=float, default=0.99, help="Cosine similarity target threshold for inversion")
    parser.add_argument(
        "--detection_threshold",
        type=float,
        default=0.10,
        help="PL^n threshold (L1 / 3072): <= threshold indicates detectable watermark, > threshold means clean/evaded",
    )
    parser.add_argument("--mask_init", type=str, default="rand", choices=["rand", "orc"], help="Trigger mask initialization")
    parser.add_argument("--mask_size", type=int, default=32, help="Spatial size of CIFAR-10 input images")
    parser.add_argument(
        "--save_trigger_dir",
        type=str,
        default="",
        help="Directory to save the final best inverted trigger PNG per model (defaults to <output_txt_dir>/decree_triggers)",
    )
    parser.add_argument(
        "--output_txt",
        type=str,
        default=os.path.join(RESULTS_DIR, "decree_results.txt"),
        help="Path to save detailed DECREE logs and comparison summary as a .txt file",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default=os.path.join(RESULTS_DIR, "decree_results.csv"),
        help="Path to the DECREE summary CSV (pass an empty string to disable)",
    )
    parser.add_argument("--gpu", type=str, default="0", help="CUDA_VISIBLE_DEVICES value")
    parser.add_argument("--seed", type=int, default=100, help="Random seed")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    txt_dir = os.path.dirname(os.path.abspath(args.output_txt))
    if txt_dir:
        os.makedirs(txt_dir, exist_ok=True)

    log_file = open(args.output_txt, "w", encoding="utf-8")
    orig_stdout, orig_stderr = sys.stdout, sys.stderr
    sys.stdout = Tee(orig_stdout, log_file)
    sys.stderr = Tee(orig_stderr, log_file)

    try:
        set_seed(args.seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if not os.path.isfile(args.shadow_file):
            raise FileNotFoundError(f"CIFAR-10 shadow .npz file not found: {args.shadow_file}")

        clean_train_data = CIFAR10ShadowDataset(args.shadow_file, sample_rate=args.sample_rate)
        clean_loader = DataLoader(clean_train_data, batch_size=args.batch_size, pin_memory=(device.type == "cuda"), shuffle=True)

        model_names = resolve_model_names(args.encoder_paths, args.model_names)
        summary_rows = []

        for idx, (encoder_path, model_name) in enumerate(zip(args.encoder_paths, model_names), start=1):
            if not os.path.isfile(encoder_path):
                print(f"Encoder not found, skipping: {encoder_path}")
                continue

            print(f"\n{'=' * 80}")
            print(f"[{idx}/{len(args.encoder_paths)}] Model: {model_name} (dataset=cifar10)")
            print(f"Checkpoint: {encoder_path}")
            print(f"{'=' * 80}")

            model = load_simclr_encoder(encoder_path, feature_dim=args.feature_dim, device=device)
            res = run_decree_for_encoder(model, model_name, clean_loader, device, args)

            summary_rows.append({
                "model_name": model_name,
                "dataset": "cifar10",
                "encoder_path": encoder_path,
                "best_l1": f"{res['best_l1']:.4f}",
                "p_value": f"{res['pl_norm']:.6f}",
                "threshold": f"{args.detection_threshold:.2f}",
                "detected": "YES" if res["has_watermark"] else "No",
                "verdict": "Detectable watermark" if res["has_watermark"] else "No detectable watermark",
                "detect_time_sec": f"{res['duration_sec']:.2f}",
            })

        print_comparison_table(summary_rows, args.detection_threshold)

        if args.output_csv and summary_rows:
            csv_dir = os.path.dirname(os.path.abspath(args.output_csv))
            if csv_dir:
                os.makedirs(csv_dir, exist_ok=True)
            with open(args.output_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
                writer.writeheader()
                writer.writerows(summary_rows)
            print(f"\nSaved DECREE CSV summary to {args.output_csv}")

        print(f"\nSaved DECREE detection log to {args.output_txt}")
    finally:
        sys.stdout = orig_stdout
        sys.stderr = orig_stderr
        log_file.close()


if __name__ == "__main__":
    main()
