# coding=utf-8
"""Download and prepare CIFAR-10, STL-10, GTSRB, and CINIC-10 in the expected dataset/ layout."""

import argparse
import os
import shutil
import tarfile
import urllib.request

from torchvision import datasets


CINIC10_DEFAULT_URL = "https://datashare.is.ed.ac.uk/bitstream/handle/10283/3192/CINIC-10.tar.gz"
CINIC10_CLASSES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)


def prepare_cifar10(data_dir, verify_only=False):
    print("[1/4] Preparing CIFAR-10...")
    download = not verify_only
    train_set = datasets.CIFAR10(root=data_dir, train=True, download=download)
    test_set = datasets.CIFAR10(root=data_dir, train=False, download=download)
    print(f"  -> CIFAR-10 ready: train={len(train_set)}, test={len(test_set)} (dir: {os.path.join(data_dir, 'cifar-10-batches-py')})")


def prepare_stl10(data_dir, verify_only=False):
    print("[2/4] Preparing STL-10...")
    download = not verify_only
    train_set = datasets.STL10(root=data_dir, split="train", download=download)
    test_set = datasets.STL10(root=data_dir, split="test", download=download)
    print(f"  -> STL-10 ready: train={len(train_set)}, test={len(test_set)} (dir: {os.path.join(data_dir, 'stl10_binary')})")


def prepare_gtsrb(data_dir, verify_only=False):
    print("[3/4] Preparing GTSRB...")
    download = not verify_only
    gtsrb_base = os.path.join(data_dir, "gtsrb")
    gtsrb_dir = os.path.join(gtsrb_base, "GTSRB")
    train_dir = os.path.join(gtsrb_dir, "Training")
    test_dir = os.path.join(gtsrb_dir, "Testing")
    testing_csv = os.path.join(test_dir, "GT-final_test.csv")
    root_csv = os.path.join(gtsrb_base, "GT-final_test.csv")

    if os.path.isdir(train_dir) and os.path.isfile(testing_csv):
        if not verify_only and not os.path.isfile(root_csv):
            shutil.copy2(testing_csv, root_csv)
        print(f"  -> GTSRB ready (Training/Testing layout verified in {gtsrb_dir})")
        return

    train_set = datasets.GTSRB(root=data_dir, split="train", download=download)
    test_set = datasets.GTSRB(root=data_dir, split="test", download=download)

    final_train_dir = os.path.join(gtsrb_dir, "Final_Training", "Images")
    final_test_dir = os.path.join(gtsrb_dir, "Final_Test", "Images")

    if not verify_only:
        if not os.path.isdir(train_dir) and os.path.isdir(final_train_dir):
            print(f"  -> Formatting GTSRB Training directory at {train_dir}...")
            shutil.copytree(final_train_dir, train_dir)

        if not os.path.isdir(test_dir) and os.path.isdir(final_test_dir):
            print(f"  -> Formatting GTSRB Testing directory at {test_dir}...")
            shutil.copytree(final_test_dir, test_dir)

        if os.path.isfile(root_csv) and not os.path.isfile(testing_csv):
            os.makedirs(test_dir, exist_ok=True)
            shutil.copy2(root_csv, testing_csv)
        elif os.path.isfile(testing_csv) and not os.path.isfile(root_csv):
            shutil.copy2(testing_csv, root_csv)

    if not os.path.isdir(train_dir) or not os.path.isfile(testing_csv):
        raise FileNotFoundError(
            f"GTSRB Training/Testing layout incomplete under {gtsrb_dir}. "
            f"Expected {train_dir} and {testing_csv}."
        )

    print(f"  -> GTSRB ready: train={len(train_set)}, test={len(test_set)} (dir: {gtsrb_dir})")


def download_file_with_progress(url, dest_path):
    """Stream-download a remote file with simple progress output."""
    tmp_path = dest_path + ".part"
    print(f"  -> Downloading {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as response, open(tmp_path, "wb") as out_file:
        total_header = response.getheader("Content-Length")
        total_size = int(total_header) if total_header and total_header.isdigit() else None
        downloaded = 0
        chunk_size = 1024 * 1024  # 1 MB
        last_pct = -1

        while True:
            chunk = response.read(chunk_size)
            if not chunk:
                break
            out_file.write(chunk)
            downloaded += len(chunk)
            if total_size:
                pct = int(downloaded * 100 / total_size)
                if pct >= last_pct + 5 or pct == 100:
                    mb_done = downloaded / (1024 * 1024)
                    mb_total = total_size / (1024 * 1024)
                    print(f"     {pct:3d}% ({mb_done:.1f} / {mb_total:.1f} MB)")
                    last_pct = pct

    os.replace(tmp_path, dest_path)


def is_cinic_test_ready(cinic_dir):
    test_dir = os.path.join(cinic_dir, "test")
    if not os.path.isdir(test_dir):
        return False
    for cls_name in CINIC10_CLASSES:
        cls_dir = os.path.join(test_dir, cls_name)
        if not os.path.isdir(cls_dir) or not os.listdir(cls_dir):
            return False
    return True


def safe_extract_cinic(archive_path, cinic_dir, keep_all_splits=False):
    """Extract CINIC-10.tar.gz safely into cinic_dir."""
    os.makedirs(cinic_dir, exist_ok=True)
    abs_target = os.path.abspath(cinic_dir)

    print(f"  -> Extracting {archive_path} into {cinic_dir} ...")
    with tarfile.open(archive_path, "r:gz") as tar:
        members_to_extract = []
        for member in tar.getmembers():
            norm_name = member.name.lstrip("./")
            if not norm_name:
                continue
            if not keep_all_splits and not (norm_name == "test" or norm_name.startswith("test/")):
                continue

            dest_path = os.path.abspath(os.path.join(abs_target, norm_name))
            if not (dest_path == abs_target or dest_path.startswith(abs_target + os.sep)):
                raise RuntimeError(f"Unsafe archive member path detected: {member.name}")
            members_to_extract.append(member)

        tar.extractall(path=cinic_dir, members=members_to_extract)


def prepare_cinic10(
    data_dir,
    cinic_url=CINIC10_DEFAULT_URL,
    cinic_archive="",
    keep_all_splits=False,
    keep_archives=False,
    verify_only=False,
):
    print("[4/4] Preparing CINIC-10...")
    cinic_dir = os.path.join(data_dir, "cinic")
    test_dir = os.path.join(cinic_dir, "test")

    if not is_cinic_test_ready(cinic_dir):
        if verify_only:
            raise FileNotFoundError(f"CINIC-10 test directory not found or incomplete at {test_dir}")

        if cinic_archive:
            archive_path = cinic_archive
            if not os.path.isfile(archive_path):
                raise FileNotFoundError(f"Provided CINIC-10 archive not found: {archive_path}")
            downloaded_here = False
        else:
            archive_path = os.path.join(data_dir, "CINIC-10.tar.gz")
            downloaded_here = True
            if not os.path.exists(archive_path):
                try:
                    download_file_with_progress(cinic_url, archive_path)
                except Exception as exc:
                    raise RuntimeError(
                        f"Failed to download CINIC-10 from {cinic_url}: {exc}\n"
                        f"You can manually download CINIC-10.tar.gz and re-run with "
                        f"--cinic_archive /path/to/CINIC-10.tar.gz"
                    ) from exc

        safe_extract_cinic(archive_path, cinic_dir, keep_all_splits=keep_all_splits)
        if downloaded_here and not keep_archives and os.path.exists(archive_path):
            os.remove(archive_path)

    test_set = datasets.ImageFolder(root=test_dir)
    print(f"  -> CINIC-10 ready: test={len(test_set)}, classes={len(test_set.classes)} (dir: {test_dir})")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Download and format CIFAR-10, STL-10, GTSRB, and CINIC-10 for ArmSSL"
    )
    parser.add_argument("--data_dir", type=str, default="./dataset", help="Root dataset directory")
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["cifar10", "stl10", "gtsrb", "cinic"],
        default=["cifar10", "stl10", "gtsrb", "cinic"],
        help="Datasets to download and prepare",
    )
    parser.add_argument(
        "--cinic_url",
        type=str,
        default=CINIC10_DEFAULT_URL,
        help="Download URL for CINIC-10.tar.gz",
    )
    parser.add_argument(
        "--cinic_archive",
        type=str,
        default="",
        help="Optional local path to an already-downloaded CINIC-10.tar.gz",
    )
    parser.add_argument(
        "--cinic_keep_all_splits",
        action="store_true",
        help="Extract train/valid/test splits of CINIC-10 (by default only test/ is extracted to match dataset/cinic/test)",
    )
    parser.add_argument(
        "--keep_archives",
        action="store_true",
        help="Keep downloaded CINIC-10.tar.gz archive after extraction",
    )
    parser.add_argument(
        "--verify_only",
        action="store_true",
        help="Skip downloads and only verify that the datasets exist and load cleanly",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.data_dir, exist_ok=True)
    print(f"Target dataset directory: {os.path.abspath(args.data_dir)}")

    if "cifar10" in args.datasets:
        prepare_cifar10(args.data_dir, verify_only=args.verify_only)
    if "stl10" in args.datasets:
        prepare_stl10(args.data_dir, verify_only=args.verify_only)
    if "gtsrb" in args.datasets:
        prepare_gtsrb(args.data_dir, verify_only=args.verify_only)
    if "cinic" in args.datasets:
        prepare_cinic10(
            args.data_dir,
            cinic_url=args.cinic_url,
            cinic_archive=args.cinic_archive,
            keep_all_splits=args.cinic_keep_all_splits,
            keep_archives=args.keep_archives,
            verify_only=args.verify_only,
        )

    print("\nAll selected datasets are prepared and verified.")


if __name__ == "__main__":
    main()

# cd ArmSSL
# python prepare_datasets.py 