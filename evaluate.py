"""Window-level evaluation: ROC curve + AUC + P/R/F1 + DET.

Implements the sklearn.metrics.roc_curve snippet the user supplied
(see PRD.md section 4.5) verbatim, then extends it with savefig,
tighter axes, DET curve, and a metrics.json dump.

Inputs:
    models/svm_inria.pkl    - produced by train.py
    features/X_test.npy, y_test.npy - produced by extract_features.py

Outputs:
    docs/roc_curves/roc.png  - the ROC curve required by the assignment
    docs/roc_curves/det.png  - miss-rate vs FPPW (INRIA convention)
    reports/metrics.json     - {auc, precision, recall, f1, ...}
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    auc,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)

ROOT = Path(__file__).resolve().parent
FEATURE_DIR = ROOT / "features"
MODEL_DIR = ROOT / "models"
ROC_DIR = ROOT / "docs" / "roc_curves"
REPORT_DIR = ROOT / "reports"
ROC_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def plot_roc(fpr: np.ndarray, tpr: np.ndarray, roc_auc: float, n_pos: int, n_neg: int) -> Path:
    """Reproduces the PRD.md 4.5 snippet, plus savefig + tight axes + sample counts."""
    out = ROC_DIR / "roc.png"

    plt.figure(figsize=(6, 6))
    plt.plot(
        fpr,
        tpr,
        color="darkorange",
        lw=2,
        label=f"ROC curve (AUC = {roc_auc:.3f})",
    )
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--", label="Random")

    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(
        f"Receiver Operating Characteristic (ROC)\n"
        f"INRIA test: {n_pos} pos / {n_neg} neg windows"
    )
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()
    return out


def plot_det(fpr: np.ndarray, tpr: np.ndarray) -> Path:
    """Miss-rate (1-TPR) vs FPPW (=FPR * n_neg approx) on log-log axes."""
    out = ROC_DIR / "det.png"
    miss_rate = 1.0 - tpr
    # Drop the degenerate endpoints to keep log-log finite
    mask = (fpr > 0) & (miss_rate > 0)
    plt.figure(figsize=(6, 6))
    plt.loglog(fpr[mask], miss_rate[mask], color="darkred", lw=2, label="DET curve")
    plt.xlabel("False Positive Rate (per window)")
    plt.ylabel("Miss rate (1 - TPR)")
    plt.title("DET curve - INRIA test windows")
    plt.grid(True, which="both", alpha=0.3)
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(out, dpi=150)
    plt.close()
    return out


def main() -> int:
    print("=" * 72)
    print("Evaluation - window-level ROC / AUC / P / R / F1")
    print("=" * 72)

    svm_model = joblib.load(MODEL_DIR / "svm_inria.pkl")
    X_test = np.load(FEATURE_DIR / "X_test.npy")
    y_test = np.load(FEATURE_DIR / "y_test.npy")
    n_pos = int((y_test == 1).sum())
    n_neg = int((y_test == 0).sum())
    print(f"Loaded svm_inria.pkl   X_test={X_test.shape}  pos={n_pos} neg={n_neg}")

    # ----- User-supplied sklearn snippet (PRD section 4.5) -----
    y_scores = svm_model.decision_function(X_test)
    fpr, tpr, thresholds = roc_curve(y_test, y_scores)
    roc_auc = auc(fpr, tpr)
    # -----------------------------------------------------------

    roc_path = plot_roc(fpr, tpr, roc_auc, n_pos, n_neg)
    det_path = plot_det(fpr, tpr)

    # Operating-point metrics at threshold = 0 (the LinearSVC decision boundary)
    preds = (y_scores >= 0).astype(np.int8)
    precision = float(precision_score(y_test, preds, zero_division=0))
    recall = float(recall_score(y_test, preds, zero_division=0))
    f1 = float(f1_score(y_test, preds, zero_division=0))

    metrics = {
        "auc": float(roc_auc),
        "precision_at_0": precision,
        "recall_at_0": recall,
        "f1_at_0": f1,
        "n_test_pos": n_pos,
        "n_test_neg": n_neg,
        "roc_curve_png": str(roc_path.relative_to(ROOT)).replace("\\", "/"),
        "det_curve_png": str(det_path.relative_to(ROOT)).replace("\\", "/"),
    }
    out_metrics = REPORT_DIR / "metrics.json"
    out_metrics.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nAUC                = {roc_auc:.4f}")
    print(f"precision @ thr=0  = {precision:.4f}")
    print(f"recall    @ thr=0  = {recall:.4f}")
    print(f"F1        @ thr=0  = {f1:.4f}")
    print(f"\nSaved: {roc_path}")
    print(f"Saved: {det_path}")
    print(f"Saved: {out_metrics}")

    if roc_auc < 0.90:
        print(f"\nWARN: AUC {roc_auc:.3f} below 0.90 target. "
              "Consider: more HNM rounds, larger NEG_WINDOWS_PER_IMAGE, tune C.")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
