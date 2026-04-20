"""Extract HOG features from the INRIA dataset into features/*.npy.

Auto-detects three on-disk layouts produced by setup_dataset.py:

    - official        : INRIADATA/{Train,Test}/{pos,neg}/
    - official-nested : INRIADATA/INRIAPerson/{Train,Test}/{pos,neg}/
    - hf              : INRIADATA/data_ped/{pedestrians,no_pedestrians}/
                        (no train/test split -> 80/20 random split, seed=42)

HOG baseline (Dalal & Triggs 2005):
    orientations=9, pixels_per_cell=(8,8), cells_per_block=(2,2), L2-Hys
    descriptor dim on 64x128 window = 3780

Negative sampling: NEG_WINDOWS_PER_IMAGE random 64x128 crops per neg image.
Positive sampling: center-crop each pos image to 64x128 (Dalal-Triggs standard).

Windows-safe image IO via np.fromfile + cv2.imdecode.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "dataset" / "INRIADATA"
OUT_DIR = ROOT / "features"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
WIN_W, WIN_H = 64, 128
NEG_WINDOWS_PER_IMAGE = 10

# HOG via OpenCV HOGDescriptor so cv2.HOGDescriptor.setSVMDetector() at
# inference time sees identical features to those used at training time.
# Parameters match Dalal-Triggs 2005 baseline (9 bins, 8x8 cell, 2x2 block).
HOG_KWARGS = {
    "winSize": (WIN_W, WIN_H),
    "blockSize": (16, 16),
    "blockStride": (8, 8),
    "cellSize": (8, 8),
    "nbins": 9,
}
_HOG = cv2.HOGDescriptor(
    HOG_KWARGS["winSize"],
    HOG_KWARGS["blockSize"],
    HOG_KWARGS["blockStride"],
    HOG_KWARGS["cellSize"],
    HOG_KWARGS["nbins"],
)
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".ppm"}


def imread_unicode(path: Path) -> np.ndarray | None:
    """cv2.imread replacement that survives non-ASCII Windows paths."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, cv2.IMREAD_COLOR)
    except Exception:  # noqa: BLE001
        return None


def list_images(d: Path) -> list[Path]:
    if not d.exists():
        return []
    return sorted(p for p in d.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)


def detect_layout(root: Path) -> tuple[str, dict[str, list[Path]]]:
    """Return (layout, {'train_pos','train_neg','test_pos','test_neg'} -> [paths])."""
    official = {
        "train_pos": list_images(root / "Train" / "pos"),
        "train_neg": list_images(root / "Train" / "neg"),
        "test_pos": list_images(root / "Test" / "pos"),
        "test_neg": list_images(root / "Test" / "neg"),
    }
    if all(len(v) >= 10 for v in official.values()):
        return "official", official

    nested = root / "INRIAPerson"
    official_nested = {
        "train_pos": list_images(nested / "Train" / "pos"),
        "train_neg": list_images(nested / "Train" / "neg"),
        "test_pos": list_images(nested / "Test" / "pos"),
        "test_neg": list_images(nested / "Test" / "neg"),
    }
    if all(len(v) >= 10 for v in official_nested.values()):
        return "official-nested", official_nested

    hf_pos = list_images(root / "data_ped" / "pedestrians")
    hf_neg = list_images(root / "data_ped" / "no_pedestrians")
    if len(hf_pos) >= 10 and len(hf_neg) >= 10:
        rng = random.Random(SEED)
        rng.shuffle(hf_pos)
        rng.shuffle(hf_neg)
        cut_p = int(len(hf_pos) * 0.8)
        cut_n = int(len(hf_neg) * 0.8)
        splits = {
            "train_pos": hf_pos[:cut_p],
            "test_pos": hf_pos[cut_p:],
            "train_neg": hf_neg[:cut_n],
            "test_neg": hf_neg[cut_n:],
        }
        return "hf", splits

    raise SystemExit(
        f"ERROR: no dataset found under {root}. Run 'python setup_dataset.py' first."
    )


def center_crop_to_window(img: np.ndarray) -> np.ndarray | None:
    """Return a 64x128 center crop; None if image too small."""
    h, w = img.shape[:2]
    if h < WIN_H or w < WIN_W:
        scale = max(WIN_H / h, WIN_W / w) * 1.02
        new_w, new_h = int(w * scale) + 1, int(h * scale) + 1
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        h, w = img.shape[:2]
    y0 = (h - WIN_H) // 2
    x0 = (w - WIN_W) // 2
    return img[y0 : y0 + WIN_H, x0 : x0 + WIN_W]


def random_neg_windows(img: np.ndarray, n: int, rng: random.Random) -> list[np.ndarray]:
    h, w = img.shape[:2]
    if h < WIN_H or w < WIN_W:
        return []
    out = []
    for _ in range(n):
        x0 = rng.randint(0, w - WIN_W)
        y0 = rng.randint(0, h - WIN_H)
        out.append(img[y0 : y0 + WIN_H, x0 : x0 + WIN_W])
    return out


def hog_vector(window_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(window_bgr, cv2.COLOR_BGR2GRAY)
    # compute() returns a column vector of shape (3780, 1); flatten to (3780,)
    return _HOG.compute(gray).ravel().astype(np.float32)


def extract_split(
    pos_paths: list[Path], neg_paths: list[Path], label: str
) -> tuple[np.ndarray, np.ndarray]:
    rng = random.Random(SEED)
    feats: list[np.ndarray] = []
    labels: list[int] = []

    print(f"\n[{label}] positives: {len(pos_paths)} images")
    skipped_pos = 0
    for p in tqdm(pos_paths, desc=f"{label} pos"):
        img = imread_unicode(p)
        if img is None:
            skipped_pos += 1
            continue
        win = center_crop_to_window(img)
        if win is None:
            skipped_pos += 1
            continue
        feats.append(hog_vector(win))
        labels.append(1)

    print(
        f"[{label}] negatives: {len(neg_paths)} images x "
        f"{NEG_WINDOWS_PER_IMAGE} windows = {len(neg_paths) * NEG_WINDOWS_PER_IMAGE} target"
    )
    skipped_neg = 0
    for p in tqdm(neg_paths, desc=f"{label} neg"):
        img = imread_unicode(p)
        if img is None:
            skipped_neg += 1
            continue
        wins = random_neg_windows(img, NEG_WINDOWS_PER_IMAGE, rng)
        for w in wins:
            feats.append(hog_vector(w))
            labels.append(0)

    X = np.vstack(feats).astype(np.float32)
    y = np.asarray(labels, dtype=np.int8)
    print(
        f"[{label}] X={X.shape}  y={y.shape}  "
        f"pos={int((y==1).sum())} neg={int((y==0).sum())}  "
        f"skipped_pos={skipped_pos} skipped_neg={skipped_neg}"
    )
    return X, y


def main() -> int:
    random.seed(SEED)
    np.random.seed(SEED)

    print("=" * 72)
    print("HOG feature extraction (Dalal-Triggs baseline)")
    print("=" * 72)
    print(f"Dataset root: {DATASET_DIR}")

    layout, splits = detect_layout(DATASET_DIR)
    print(f"Layout: {layout}")
    for k, v in splits.items():
        print(f"  {k:10s}: {len(v):5d} images")

    X_train, y_train = extract_split(splits["train_pos"], splits["train_neg"], "TRAIN")
    X_test, y_test = extract_split(splits["test_pos"], splits["test_neg"], "TEST")

    np.save(OUT_DIR / "X_train.npy", X_train)
    np.save(OUT_DIR / "y_train.npy", y_train)
    np.save(OUT_DIR / "X_test.npy", X_test)
    np.save(OUT_DIR / "y_test.npy", y_test)

    print("\n" + "-" * 72)
    print(f"Saved to {OUT_DIR}/")
    print(
        f"  X_train.npy  {X_train.shape}  {X_train.nbytes // 1024} KB"
    )
    print(f"  X_test.npy   {X_test.shape}  {X_test.nbytes // 1024} KB")
    print(f"  HOG dim per sample: {X_train.shape[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
