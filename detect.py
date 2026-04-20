"""Multi-scale sliding-window pedestrian detection using our trained SVM.

Loads models/svm_inria.pkl, packs its weights into a cv2.HOGDescriptor,
then runs detectMultiScale over a sample of test images.  Boxes are drawn
as minimalist teal (#00A896) corner markers, matching the sibling
detect_faces project's visual baseline.

Windows-safe IO via np.fromfile / cv2.imencode.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import joblib
import numpy as np

from extract_features import DATASET_DIR, detect_layout, imread_unicode  # type: ignore

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "svm_inria.pkl"
OUTPUT_DIR = ROOT / "dataset" / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Style baseline shared with detect_faces
BOX_COLOR_BGR = (150, 168, 0)   # #00A896 teal in BGR
BOX_THICKNESS = 2
CORNER_FRACTION = 0.22

# Inference parameters (Dalal-Triggs friendly)
WIN_STRIDE = (8, 8)
PADDING = (16, 16)
PYRAMID_SCALE = 1.05
HIT_THRESHOLD = 0.0
GROUP_THRESHOLD = 2
GROUP_EPS = 0.2

MAX_IMAGES = 8  # cap how many sample images to annotate


def build_hog_detector(svm_model) -> cv2.HOGDescriptor:
    """Pack our LinearSVC weights into cv2.HOGDescriptor using the standard
    layout: [w_1, w_2, ..., w_d, -rho]."""
    hog = cv2.HOGDescriptor(
        _winSize=(64, 128),
        _blockSize=(16, 16),
        _blockStride=(8, 8),
        _cellSize=(8, 8),
        _nbins=9,
    )
    w = svm_model.coef_.ravel().astype(np.float32)
    b = float(svm_model.intercept_[0])
    # OpenCV expects -rho appended; LinearSVC decision = w.x + b, so rho = -b
    detector = np.hstack([w, -b]).astype(np.float32)
    hog.setSVMDetector(detector)
    return hog


def draw_corner_box(
    img: np.ndarray, x: int, y: int, w: int, h: int, color=BOX_COLOR_BGR
) -> None:
    """Four corner markers instead of a full rectangle - cleaner look."""
    seg = max(6, int(min(w, h) * CORNER_FRACTION))
    t = BOX_THICKNESS
    # Top-left
    cv2.line(img, (x, y), (x + seg, y), color, t)
    cv2.line(img, (x, y), (x, y + seg), color, t)
    # Top-right
    cv2.line(img, (x + w, y), (x + w - seg, y), color, t)
    cv2.line(img, (x + w, y), (x + w, y + seg), color, t)
    # Bottom-left
    cv2.line(img, (x, y + h), (x + seg, y + h), color, t)
    cv2.line(img, (x, y + h), (x, y + h - seg), color, t)
    # Bottom-right
    cv2.line(img, (x + w, y + h), (x + w - seg, y + h), color, t)
    cv2.line(img, (x + w, y + h), (x + w, y + h - seg), color, t)


def annotate(img: np.ndarray, rects: np.ndarray) -> np.ndarray:
    out = img.copy()
    for (x, y, w, h) in rects:
        draw_corner_box(out, int(x), int(y), int(w), int(h))
    label = f"{len(rects)} person(s)"
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(label, font, 0.5, 1)
    pad = 6
    cv2.rectangle(out, (pad, pad), (pad + tw + 2 * pad, pad + th + 2 * pad), (20, 20, 20), -1)
    cv2.putText(
        out,
        label,
        (2 * pad, pad + th + pad // 2),
        font,
        0.5,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    return out


def imwrite_unicode(path: Path, img: np.ndarray) -> bool:
    ok, buf = cv2.imencode(path.suffix, img)
    if not ok:
        return False
    buf.tofile(str(path))
    return True


def main() -> int:
    print("=" * 72)
    print("Pedestrian detection - multi-scale sliding window + NMS")
    print("=" * 72)

    if not MODEL_PATH.exists():
        print(f"ERROR: model not found: {MODEL_PATH}")
        print("Run 'python train.py' first.")
        return 1

    svm_model = joblib.load(MODEL_PATH)
    hog = build_hog_detector(svm_model)
    print(f"Loaded model: {MODEL_PATH.name}  "
          f"(coef dim = {svm_model.coef_.shape[1]}, b = {svm_model.intercept_[0]:.4f})")

    _, splits = detect_layout(DATASET_DIR)
    # Prefer test-pos images for qualitative eval
    sample_pool = splits["test_pos"] if splits["test_pos"] else splits["train_pos"]
    samples = sample_pool[:MAX_IMAGES]
    print(f"Annotating {len(samples)} images from test_pos/...\n")

    total_hits = 0
    failures = 0

    for i, path in enumerate(samples, 1):
        img = imread_unicode(path)
        if img is None:
            print(f"[{i}/{len(samples)}] {path.name:40s} SKIP (decode fail)")
            failures += 1
            continue

        rects, weights = hog.detectMultiScale(
            img,
            hitThreshold=HIT_THRESHOLD,
            winStride=WIN_STRIDE,
            padding=PADDING,
            scale=PYRAMID_SCALE,
            useMeanshiftGrouping=False,
        )

        # NMS via cv2.groupRectangles (needs Python list of [x,y,w,h] copies)
        if len(rects) > 0:
            grouped, _ = cv2.groupRectangles(
                np.asarray(rects).tolist() + np.asarray(rects).tolist(),
                groupThreshold=GROUP_THRESHOLD,
                eps=GROUP_EPS,
            )
            final = np.asarray(grouped) if len(grouped) else rects
        else:
            final = np.empty((0, 4), dtype=int)

        annotated = annotate(img, final)
        out_path = OUTPUT_DIR / path.name
        if imwrite_unicode(out_path, annotated):
            print(
                f"[{i}/{len(samples)}] {path.name:40s} "
                f"-> {len(final):2d} person(s)  saved to dataset/output/{path.name}"
            )
            total_hits += len(final)
        else:
            print(f"[{i}/{len(samples)}] {path.name:40s} ENCODE FAIL")
            failures += 1

    print("\n" + "-" * 72)
    print(f"Done: {len(samples)} images, {total_hits} person hits total, {failures} failed.")
    return 0 if failures == 0 else 4


if __name__ == "__main__":
    sys.exit(main())
