"""Prepare the INRIA Person Dataset into dataset/INRIADATA/.

The official mirror (pascal.inrialpes.fr) is frequently offline. This script:

    1. Detects existing data in one of two supported on-disk layouts.
    2. Best-effort downloads from a short list of community mirrors.
    3. Falls back to clear manual-download instructions if everything fails.

Supported layouts (extract_features.py auto-detects downstream):

    A) Official INRIA layout
        dataset/INRIADATA/
        |-- Train/{pos, neg}/
        `-- Test/{pos, neg}/

    B) HuggingFace "marcelarosalesj/inria-person" layout
        dataset/INRIADATA/
        `-- data_ped/{pedestrians, no_pedestrians}/

Windows-friendly: pathlib, ASCII-only logging.
"""

from __future__ import annotations

import sys
import tarfile
import time
import urllib.request
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
TARGET_DIR = ROOT / "dataset" / "INRIADATA"
DOWNLOAD_DIR = ROOT / "dataset" / "_downloads"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 PedestrianDetectAssignment/0.2 "
        "(academic; contact: silasfebriyanti660@gmail.com)"
    )
}

# Best-effort mirror chain. Most will 404 in 2026; kept so that future
# revivals are picked up automatically. Manual fallback covers the rest.
MIRRORS = [
    (
        "INRIAPerson.tar",
        "http://pascal.inrialpes.fr/data/human/INRIAPerson.tar",
        "Original INRIA LEAR mirror",
    ),
    (
        "INRIAPerson.tar",
        "ftp://ftp.inrialpes.fr/pub/lear/douze/data/INRIAPerson.tar",
        "Legacy INRIA FTP",
    ),
]

MIN_BYTES = 50_000_000  # sanity floor: anything smaller is a 404 page, not the 970 MB tar


def count_images(d: Path) -> int:
    if not d.exists():
        return 0
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".ppm"}
    return sum(1 for p in d.rglob("*") if p.suffix.lower() in exts)


def detect_layout(root: Path) -> str | None:
    """Return 'official' / 'hf' / None depending on what is already on disk."""
    if count_images(root / "Train" / "pos") >= 10 and count_images(root / "Train" / "neg") >= 10:
        return "official"
    if (
        count_images(root / "data_ped" / "pedestrians") >= 10
        and count_images(root / "data_ped" / "no_pedestrians") >= 10
    ):
        return "hf"
    # Some tarballs drop content into dataset/INRIADATA/INRIAPerson/Train/...
    nested = root / "INRIAPerson"
    if count_images(nested / "Train" / "pos") >= 10 and count_images(nested / "Train" / "neg") >= 10:
        return "official-nested"
    return None


def summarize(root: Path, layout: str) -> None:
    print(f"\nDetected layout: {layout}")
    if layout == "official":
        for split in ("Train", "Test"):
            for cls in ("pos", "neg"):
                n = count_images(root / split / cls)
                print(f"  {split}/{cls:4s}: {n:5d} images")
    elif layout == "official-nested":
        print("  Nested under dataset/INRIADATA/INRIAPerson/ - extract_features.py will follow symlinks.")
    elif layout == "hf":
        for cls in ("pedestrians", "no_pedestrians"):
            n = count_images(root / "data_ped" / cls)
            print(f"  data_ped/{cls:16s}: {n:5d} images")


def http_download(url: str, dst: Path, retries: int = 2, timeout: int = 30) -> bool:
    """Download via HTTP(S) with retry. Returns True on success."""
    for attempt in range(1, retries + 1):
        try:
            print(f"  GET  {url}  (try {attempt}/{retries})")
            resp = requests.get(url, headers=HEADERS, timeout=timeout, stream=True)
            resp.raise_for_status()
            total = int(resp.headers.get("content-length") or 0)
            if total and total < MIN_BYTES:
                raise ValueError(f"content-length {total} below floor {MIN_BYTES}")

            with dst.open("wb") as f:
                written = 0
                last_log = time.time()
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    f.write(chunk)
                    written += len(chunk)
                    if time.time() - last_log > 5:
                        mb = written // (1024 * 1024)
                        print(f"    ... {mb} MB")
                        last_log = time.time()
            size = dst.stat().st_size
            if size < MIN_BYTES:
                raise ValueError(f"downloaded {size} bytes, below floor {MIN_BYTES}")
            print(f"  OK   {dst.name}: {size // (1024 * 1024)} MB")
            return True
        except Exception as exc:  # noqa: BLE001
            print(f"  FAIL try {attempt}: {exc}")
            time.sleep(1.5 * attempt)
    return False


def ftp_download(url: str, dst: Path, timeout: int = 60) -> bool:
    """urllib FTP download (requests doesn't speak FTP)."""
    try:
        print(f"  FTP  {url}")
        with urllib.request.urlopen(url, timeout=timeout) as resp, dst.open("wb") as f:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
        size = dst.stat().st_size
        if size < MIN_BYTES:
            raise ValueError(f"downloaded {size} bytes, below floor {MIN_BYTES}")
        print(f"  OK   {dst.name}: {size // (1024 * 1024)} MB")
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"  FAIL: {exc}")
        return False


def extract_tar(archive: Path, dest: Path) -> bool:
    try:
        print(f"Extracting {archive.name} -> {dest}")
        with tarfile.open(archive, "r:*") as tf:
            tf.extractall(dest)
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"  Extract FAIL: {exc}")
        return False


def print_manual_instructions() -> None:
    print()
    print("=" * 72)
    print("AUTOMATED DOWNLOAD FAILED - Please obtain INRIA Person Dataset manually")
    print("=" * 72)
    print()
    print("Any ONE of the following sources works. Place contents under:")
    print(f"  {TARGET_DIR}")
    print()
    print("[A] HuggingFace mirror (no login, recommended):")
    print("    https://huggingface.co/datasets/marcelarosalesj/inria-person")
    print("    Expected final path:")
    print(f"      {TARGET_DIR}/data_ped/pedestrians/*.png")
    print(f"      {TARGET_DIR}/data_ped/no_pedestrians/*.png")
    print()
    print("[B] Kaggle (requires free account + API key):")
    print("    https://www.kaggle.com/datasets/jcoral02/inriaperson")
    print("    kaggle datasets download -d jcoral02/inriaperson -p dataset/")
    print("    unzip dataset/inriaperson.zip -d dataset/INRIADATA/")
    print("    Expected:")
    print(f"      {TARGET_DIR}/Train/pos/*.png")
    print(f"      {TARGET_DIR}/Train/neg/*.png")
    print(f"      {TARGET_DIR}/Test/pos/*.png")
    print(f"      {TARGET_DIR}/Test/neg/*.png")
    print()
    print("[C] Original INRIA archive (usually offline, try anyway):")
    print("    http://pascal.inrialpes.fr/data/human/INRIAPerson.tar")
    print("    ftp://ftp.inrialpes.fr/pub/lear/douze/data/INRIAPerson.tar")
    print()
    print("After placing files, re-run: python setup_dataset.py")
    print("It will auto-detect whichever layout you used.")


def main() -> int:
    print("=" * 72)
    print("INRIA Person Dataset - preparation")
    print("=" * 72)
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)

    layout = detect_layout(TARGET_DIR)
    if layout:
        summarize(TARGET_DIR, layout)
        print("\nDataset already present. Nothing to do.")
        return 0

    print(f"Target: {TARGET_DIR}")
    print("No existing data detected. Trying mirrors...\n")

    for name, url, label in MIRRORS:
        print(f"- {label}")
        archive = DOWNLOAD_DIR / name
        if archive.exists() and archive.stat().st_size >= MIN_BYTES:
            print(f"  CACHED {archive.name}: {archive.stat().st_size // (1024*1024)} MB")
        else:
            ok = ftp_download(url, archive) if url.startswith("ftp") else http_download(url, archive)
            if not ok:
                continue
        if extract_tar(archive, TARGET_DIR):
            layout = detect_layout(TARGET_DIR)
            if layout:
                summarize(TARGET_DIR, layout)
                print("\nOK: dataset ready.")
                return 0

    print_manual_instructions()
    return 1


if __name__ == "__main__":
    sys.exit(main())
