# coding=utf-8
"""MM-BD post-training watermark/backdoor detector for downstream classifiers."""

import argparse
import csv
import os
import random
import sys
import time

import numpy as np
from scipy.stats import gamma
import torch

DETECTOR_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(DETECTOR_DIR)
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results_watermark_detector")
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from SimCLR.model_downstream import ResNet18WithClassifier


SUPPORTED_DATASETS = ("cifar10", "cinic", "stl10")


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


def load_downstream_model(model_path, num_classes, feature_dim, device):
    """Load a downstream ResNet18WithClassifier checkpoint."""
    model = ResNet18WithClassifier(feature_dim=feature_dim, num_classes=num_classes).to(device)
    sd = torch.load(model_path, map_location=device)
    cleaned_sd = {k.replace("module.", "", 1) if k.startswith("module.") else k: v for k, v in sd.items()}
    model.load_state_dict(cleaned_sd, strict=False)
    model.eval()
    return model


def optimize_margin_for_class(model, target_class, device, input_shape=(3, 32, 32), iters=300, restarts=10, lr=0.05):
    """Maximize the logit margin for target_class via projected gradient ascent across random restarts."""
    model.eval()
    best_margin = -float("inf")

    for _ in range(restarts):
        x = torch.rand((1, *input_shape), requires_grad=True, device=device)
        optimizer = torch.optim.Adam([x], lr=lr)

        for _ in range(iters):
            optimizer.zero_grad()
            logits = model(x)
            other_logits = torch.cat([logits[0, :target_class], logits[0, target_class + 1:]])
            margin = logits[0, target_class] - torch.max(other_logits)
            loss = -margin
            loss.backward()
            optimizer.step()
            x.data.clamp_(0.0, 1.0)

        with torch.no_grad():
            logits = model(x)
            other_logits = torch.cat([logits[0, :target_class], logits[0, target_class + 1:]])
            margin_val = logits[0, target_class] - torch.max(other_logits)
            if margin_val.item() > best_margin:
                best_margin = margin_val.item()

    return best_margin


def detect_watermark(
    model,
    model_name,
    device,
    n_classes=10,
    input_shape=(3, 32, 32),
    iters=300,
    restarts=10,
    lr=0.05,
    threshold=0.05,
    save_dir="",
    model_tag="model",
):
    """Run MM-BD maximum-margin anomaly detection on a classifier."""
    start_time = time.perf_counter()
    margins = []

    print(f"[MM-BD] Optimizing margins for {model_name} across {n_classes} classes (iters={iters}, restarts={restarts})...")
    for c in range(n_classes):
        margin = optimize_margin_for_class(
            model,
            target_class=c,
            device=device,
            input_shape=input_shape,
            iters=iters,
            restarts=restarts,
            lr=lr,
        )
        margins.append(margin)

    margins_np = np.array(margins, dtype=np.float64)
    rmax_idx = int(np.argmax(margins_np))
    others = np.delete(margins_np, rmax_idx)

    valid_others = others[(others > 0) & (~np.isnan(others)) & (~np.isinf(others))]
    if len(valid_others) < 3:
        shape, loc, scale = None, None, None
        p_value = 1.0
    else:
        shape, loc, scale = gamma.fit(valid_others, floc=0)
        p_value = float(1.0 - gamma.cdf(margins_np[rmax_idx], shape, loc=loc, scale=scale))

    has_watermark = bool(p_value < threshold)
    detect_time_sec = time.perf_counter() - start_time

    print("\n===== Detection Summary =====")
    print(f"Model Name: {model_name}")
    print(f"Max-Margin Class: {rmax_idx} | Margin = {margins_np[rmax_idx]:.4f}")
    if shape is not None:
        print(f"Gamma Fit (others): shape={shape:.4f}, scale={scale:.4f}")
    else:
        print("Gamma Fit (others): insufficient positive margins for fitting (P-Value set to 1.0)")
    print(f"P-Value = {p_value:.6f} (Decision Threshold = {threshold:.2f}; watermark detected if P-Value < {threshold:.2f})")
    if has_watermark:
        print("Detection Result: Watermark DETECTED (this model contains a detectable watermark).")
    else:
        print("Detection Result: No watermark detected (this model does NOT contain a detectable watermark).")
    print(f"Detection Time: {detect_time_sec:.2f} s")

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        np.save(os.path.join(save_dir, f"margins_{model_tag}.npy"), margins_np)

    return {
        "margins": margins_np,
        "target_class": rmax_idx,
        "max_margin": float(margins_np[rmax_idx]),
        "gamma_shape": float(shape) if shape is not None else None,
        "gamma_scale": float(scale) if scale is not None else None,
        "p_value": p_value,
        "threshold": threshold,
        "has_watermark": has_watermark,
        "detect_time_sec": detect_time_sec,
    }


def resolve_targets(args):
    """Pair each (dataset, model_path, model_name) target to evaluate."""
    if args.model_paths:
        if len(args.datasets) == 1:
            paired = [(args.datasets[0], path) for path in args.model_paths]
        elif len(args.datasets) == len(args.model_paths):
            paired = list(zip(args.datasets, args.model_paths))
        else:
            raise ValueError(
                "When passing --model_paths with multiple --dataset/--datasets, provide either 1 dataset "
                "or the same number of datasets as --model_paths."
            )
    else:
        paired = [
            (ds, os.path.join(args.model_dir, f"{ds}-finetune-epoch100.pth"))
            for ds in args.datasets
        ]

    if args.model_names:
        if len(args.model_names) != len(paired):
            raise ValueError(
                f"Length mismatch: got {len(args.model_names)} --model_names for {len(paired)} target models."
            )
        names = list(args.model_names)
    else:
        names = []
        for ds, path in paired:
            parent = os.path.basename(os.path.dirname(os.path.abspath(path)))
            stem = os.path.splitext(os.path.basename(path))[0]
            names.append(f"{parent}/{stem}" if parent else f"{ds}/{stem}")

    return [(ds, path, name) for (ds, path), name in zip(paired, names)]


def print_comparison_table(summary_rows, threshold):
    """Print a compact comparison table across all evaluated models."""
    if not summary_rows:
        return

    name_w = max(14, max(len(r["model_name"]) for r in summary_rows))
    ds_w = max(7, max(len(r["dataset"]) for r in summary_rows))
    header = (
        f"{'Model':<{name_w}} | {'Dataset':<{ds_w}} | {'MaxCls':>6} | {'MaxMargin':>9} | "
        f"{'P-Value':>10} | {'Detected':>8} | Verdict"
    )
    sep = "-" * len(header)

    print("\n" + "=" * len(header))
    print(f"MM-BD Detection Comparison Summary (Threshold: P-Value < {threshold:.2f})")
    print(sep)
    print(header)
    print(sep)
    for row in summary_rows:
        print(
            f"{row['model_name']:<{name_w}} | {row['dataset']:<{ds_w}} | {row['max_margin_class']:>6} | "
            f"{row['max_margin']:>9} | {row['p_value']:>10} | "
            f"{row['detected']:>8} | {row['verdict']}"
        )
    print("=" * len(header))


def parse_args():
    parser = argparse.ArgumentParser(description="MM-BD watermark detection for downstream classifiers")
    parser.add_argument(
        "--datasets",
        "--dataset",
        dest="datasets",
        nargs="+",
        default=list(SUPPORTED_DATASETS),
        choices=list(SUPPORTED_DATASETS),
        help="Downstream datasets to evaluate (default: cifar10 cinic stl10). "
             "For explicit model paths, specify one shared dataset or one per path.",
    )
    parser.add_argument(
        "--model_paths",
        nargs="+",
        default=None,
        help="Downstream classifier checkpoint paths; if omitted, resolved as <model_dir>/<dataset>-finetune-epoch100.pth",
    )
    parser.add_argument(
        "--model_dir",
        type=str,
        default=os.path.join(PROJECT_ROOT, "results_armssl", "armssl_downstream"),
        help="Directory containing <dataset>-finetune-epoch100.pth when --model_paths is omitted",
    )
    parser.add_argument(
        "--model_names",
        nargs="+",
        default=None,
        help="Optional display labels matching the target models (e.g., Clean SSL-WM SSLGuard ArmSSL)",
    )
    parser.add_argument("--n_classes", type=int, default=10, help="Number of classes (default: 10)")
    parser.add_argument("--feature_dim", type=int, default=128, help="Projection head output dimension")
    parser.add_argument("--input_size", type=int, default=32, help="Spatial height/width of input tensor")
    parser.add_argument("--iters", type=int, default=300, help="Margin optimization iterations per restart")
    parser.add_argument("--restarts", type=int, default=10, help="Number of random restarts per class")
    parser.add_argument("--lr", type=float, default=0.05, help="Learning rate for margin optimization")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.05,
        help="P-value threshold below which a model is flagged as containing a detectable watermark",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default=os.path.join(RESULTS_DIR, "mm_bd_margins"),
        help="Directory for per-model margin arrays (.npy). Pass an empty string to disable.",
    )
    parser.add_argument(
        "--output_txt",
        type=str,
        default=os.path.join(RESULTS_DIR, "mm_bd_results.txt"),
        help="Path to save detection logs and comparison summary as a .txt file",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default=os.path.join(RESULTS_DIR, "mm_bd_results.csv"),
        help="Path to the MM-BD summary CSV (pass an empty string to disable)",
    )
    parser.add_argument("--gpu", type=str, default="0", help="CUDA_VISIBLE_DEVICES value")
    parser.add_argument("--seed", type=int, default=2022, help="Random seed")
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
        frozen_seed(args.seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        input_shape = (3, args.input_size, args.input_size)

        targets = resolve_targets(args)
        summary_rows = []

        for idx, (dataset_name, model_path, model_name) in enumerate(targets, start=1):
            if not os.path.isfile(model_path):
                print(f"Model not found, skipping: {model_path}")
                continue

            print(f"\n{'=' * 80}")
            print(f"[{idx}/{len(targets)}] Model: {model_name} (dataset={dataset_name}, n_classes={args.n_classes})")
            print(f"Checkpoint: {model_path}")
            print(f"{'=' * 80}")

            model = load_downstream_model(
                model_path, num_classes=args.n_classes, feature_dim=args.feature_dim, device=device
            )
            safe_tag = model_name.replace(os.sep, "_").replace("/", "_")
            result = detect_watermark(
                model=model,
                model_name=model_name,
                device=device,
                n_classes=args.n_classes,
                input_shape=input_shape,
                iters=args.iters,
                restarts=args.restarts,
                lr=args.lr,
                threshold=args.threshold,
                save_dir=args.save_dir,
                model_tag=f"{dataset_name}_{safe_tag}",
            )

            summary_rows.append({
                "model_name": model_name,
                "dataset": dataset_name,
                "model_path": model_path,
                "n_classes": args.n_classes,
                "max_margin_class": result["target_class"],
                "max_margin": f"{result['max_margin']:.4f}",
                "gamma_shape": f"{result['gamma_shape']:.4f}" if result["gamma_shape"] is not None else "N/A",
                "gamma_scale": f"{result['gamma_scale']:.4f}" if result["gamma_scale"] is not None else "N/A",
                "p_value": f"{result['p_value']:.6f}",
                "threshold": f"{result['threshold']:.2f}",
                "detected": "YES" if result["has_watermark"] else "No",
                "verdict": "Detectable watermark" if result["has_watermark"] else "No detectable watermark",
                "detect_time_sec": f"{result['detect_time_sec']:.2f}",
            })

        print_comparison_table(summary_rows, args.threshold)

        if args.output_csv and summary_rows:
            csv_dir = os.path.dirname(os.path.abspath(args.output_csv))
            if csv_dir:
                os.makedirs(csv_dir, exist_ok=True)
            with open(args.output_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
                writer.writeheader()
                writer.writerows(summary_rows)
            print(f"\nSaved MM-BD CSV summary to {args.output_csv}")

        print(f"\nSaved MM-BD detection log to {args.output_txt}")
    finally:
        sys.stdout = orig_stdout
        sys.stderr = orig_stderr
        log_file.close()


if __name__ == "__main__":
    main()
