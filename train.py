"""Train a Linear SVM on HOG features, then apply Hard Negative Mining.

Pipeline:
    Round 1 : LinearSVC(C=0.01) on features/*.npy from extract_features.py.
    HNM     : scan every Train/neg image at 2 scales with 64x128 sliding
              window; collect windows where decision_function > HNM_THRESHOLD;
              cap HNM_MAX_PER_IMAGE per image to bound memory.
    Round 2 : retrain LinearSVC on the enlarged training set.
    Save    : models/svm_inria.pkl plus a compact training-log JSON.

This script reuses the dataset layout detector and HOG config from
extract_features.py, so HOG parameters stay in one place.
"""

from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report
from sklearn.svm import LinearSVC
from tqdm import tqdm

# Reuse layout + HOG kwargs + image IO from extract_features to keep parameters
# centralized (rule: one source of truth for HOG config).
from extract_features import (  # type: ignore
    DATASET_DIR,
    HOG_KWARGS,
    SEED,
    WIN_H,
    WIN_W,
    detect_layout,
    hog_vector,
    imread_unicode,
)

ROOT = Path(__file__).resolve().parent
FEATURE_DIR = ROOT / "features"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

C_VALUE = 0.01
HNM_SCALES = (1.0, 0.75)           # scan original + zoomed-out
HNM_STRIDE = 16                    # sliding-window stride in px (at scale)
HNM_THRESHOLD = 0.0                # decision_function > this counts as false positive
HNM_MAX_PER_IMAGE = 40             # cap per image to bound memory
HNM_MAX_IMAGES = 400                # cap total neg images to scan (None = all)


def train_svm(X: np.ndarray, y: np.ndarray, c_value: float = C_VALUE) -> LinearSVC:
    clf = LinearSVC(C=c_value, max_iter=20000, dual=False, random_state=SEED)
    clf.fit(X, y)
    return clf


def mine_hard_negatives(
    clf: LinearSVC, neg_paths: list[Path]
) -> np.ndarray:
    """Slide a 64x128 window over each neg image at HNM_SCALES; keep FPs."""
    rng = random.Random(SEED)
    paths = list(neg_paths)
    rng.shuffle(paths)
    if HNM_MAX_IMAGES is not None:
        paths = paths[:HNM_MAX_IMAGES]

    hnm_feats: list[np.ndarray] = []
    scanned = 0
    total_fp = 0

    for p in tqdm(paths, desc="HNM scan"):
        img = imread_unicode(p)
        if img is None:
            continue
        scanned += 1
        kept_for_this_image = 0

        for scale in HNM_SCALES:
            if scale != 1.0:
                nh, nw = int(img.shape[0] * scale), int(img.shape[1] * scale)
                if nh < WIN_H or nw < WIN_W:
                    continue
                scaled = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
            else:
                scaled = img

            h, w = scaled.shape[:2]
            for y0 in range(0, h - WIN_H + 1, HNM_STRIDE):
                for x0 in range(0, w - WIN_W + 1, HNM_STRIDE):
                    if kept_for_this_image >= HNM_MAX_PER_IMAGE:
                        break
                    window = scaled[y0 : y0 + WIN_H, x0 : x0 + WIN_W]
                    feat = hog_vector(window)
                    score = float(clf.decision_function(feat.reshape(1, -1))[0])
                    if score > HNM_THRESHOLD:
                        hnm_feats.append(feat)
                        kept_for_this_image += 1
                        total_fp += 1
                if kept_for_this_image >= HNM_MAX_PER_IMAGE:
                    break
            if kept_for_this_image >= HNM_MAX_PER_IMAGE:
                break

    if not hnm_feats:
        return np.empty((0, len(hog_vector(np.zeros((WIN_H, WIN_W, 3), dtype=np.uint8)))), dtype=np.float32)
    X_hnm = np.vstack(hnm_feats).astype(np.float32)
    print(f"  HNM: scanned {scanned} images, mined {total_fp} false-positives "
          f"-> X_hnm={X_hnm.shape}")
    return X_hnm


def evaluate(clf: LinearSVC, X: np.ndarray, y: np.ndarray, label: str) -> dict:
    preds = clf.predict(X)
    acc = float(accuracy_score(y, preds))
    print(f"[{label}] accuracy = {acc:.4f}")
    print(classification_report(y, preds, target_names=["neg", "pos"], digits=4))
    return {"accuracy": acc}


def main() -> int:
    random.seed(SEED)
    np.random.seed(SEED)

    print("=" * 72)
    print("Train Linear SVM + Hard Negative Mining")
    print("=" * 72)

    # Load precomputed HOG features
    X_train = np.load(FEATURE_DIR / "X_train.npy")
    y_train = np.load(FEATURE_DIR / "y_train.npy")
    X_test = np.load(FEATURE_DIR / "X_test.npy")
    y_test = np.load(FEATURE_DIR / "y_test.npy")
    print(f"X_train={X_train.shape}  y_train pos/neg={(y_train==1).sum()}/{(y_train==0).sum()}")
    print(f"X_test ={X_test.shape}   y_test  pos/neg={(y_test==1).sum()}/{(y_test==0).sum()}")

    # Round 1
    print("\n--- Round 1: initial LinearSVC ---")
    t0 = time.time()
    clf1 = train_svm(X_train, y_train, C_VALUE)
    t1 = time.time() - t0
    r1_train = evaluate(clf1, X_train, y_train, "R1-TRAIN")
    r1_test = evaluate(clf1, X_test, y_test, "R1-TEST")

    # Hard Negative Mining
    print("\n--- Hard Negative Mining ---")
    _, splits = detect_layout(DATASET_DIR)
    neg_paths = splits["train_neg"]
    t0 = time.time()
    X_hnm = mine_hard_negatives(clf1, neg_paths)
    t_hnm = time.time() - t0
    y_hnm = np.zeros(X_hnm.shape[0], dtype=np.int8)

    # Round 2
    print("\n--- Round 2: retrain on train + HNM ---")
    if X_hnm.shape[0] > 0:
        X_train2 = np.vstack([X_train, X_hnm])
        y_train2 = np.concatenate([y_train, y_hnm])
    else:
        print("  WARN: HNM found 0 hard negatives; round 2 == round 1.")
        X_train2, y_train2 = X_train, y_train

    t0 = time.time()
    clf2 = train_svm(X_train2, y_train2, C_VALUE)
    t2 = time.time() - t0
    r2_train = evaluate(clf2, X_train2, y_train2, "R2-TRAIN")
    r2_test = evaluate(clf2, X_test, y_test, "R2-TEST")

    # Save final model + training log
    out_model = MODEL_DIR / "svm_inria.pkl"
    joblib.dump(clf2, out_model)
    print(f"\nSaved model: {out_model}  ({out_model.stat().st_size // 1024} KB)")

    log = {
        "C": C_VALUE,
        "seed": SEED,
        "hog": {k: list(v) if isinstance(v, tuple) else v for k, v in HOG_KWARGS.items()},
        "hnm": {
            "scales": list(HNM_SCALES),
            "stride": HNM_STRIDE,
            "threshold": HNM_THRESHOLD,
            "max_per_image": HNM_MAX_PER_IMAGE,
            "max_images": HNM_MAX_IMAGES,
            "mined": int(X_hnm.shape[0]),
            "time_s": round(t_hnm, 2),
        },
        "round1": {"train_time_s": round(t1, 2), **{"train": r1_train, "test": r1_test}},
        "round2": {"train_time_s": round(t2, 2), **{"train": r2_train, "test": r2_test}},
        "train_shape": list(X_train.shape),
        "train2_shape": list(X_train2.shape),
    }
    out_log = REPORT_DIR / "train_log.json"
    out_log.write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved log:   {out_log}")

    # Success criterion: round2 test acc should be >= round1 test acc (no regression)
    r1_acc = r1_test["accuracy"]
    r2_acc = r2_test["accuracy"]
    print(f"\nR1 test acc = {r1_acc:.4f}  |  R2 test acc = {r2_acc:.4f}  "
          f"(delta = {r2_acc - r1_acc:+.4f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
