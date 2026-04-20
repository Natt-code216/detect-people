"""Hyper-parameter grid search over SVM regularization C.

Per PRD section 4 / F-6 and section 8 (default: only C is swept to stay
within homework time budget).  For each C the script:

    1. trains a fresh LinearSVC on X_train / y_train,
    2. scores on X_test,
    3. records AUC, accuracy and wall-clock time.

Results are dumped to reports/tune_results.csv; the best C (by AUC) is
printed at the end.  This script does NOT overwrite models/svm_inria.pkl;
call train.py explicitly with the chosen C if you want to re-train.
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, auc, roc_curve
from sklearn.svm import LinearSVC

from extract_features import SEED  # type: ignore

ROOT = Path(__file__).resolve().parent
FEATURE_DIR = ROOT / "features"
REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

C_GRID = [1e-3, 1e-2, 1e-1, 1.0, 10.0]


def score_svm(X_train, y_train, X_test, y_test, c_value: float) -> dict:
    t0 = time.time()
    clf = LinearSVC(C=c_value, max_iter=20000, dual=False, random_state=SEED)
    clf.fit(X_train, y_train)
    train_time = time.time() - t0

    t0 = time.time()
    y_scores = clf.decision_function(X_test)
    infer_time = time.time() - t0

    fpr, tpr, _ = roc_curve(y_test, y_scores)
    test_auc = float(auc(fpr, tpr))
    train_acc = float(accuracy_score(y_train, clf.predict(X_train)))
    test_acc = float(accuracy_score(y_test, clf.predict(X_test)))

    return {
        "C": c_value,
        "train_acc": round(train_acc, 4),
        "test_acc": round(test_acc, 4),
        "test_auc": round(test_auc, 4),
        "train_time_s": round(train_time, 2),
        "infer_time_s": round(infer_time, 2),
    }


def main() -> int:
    print("=" * 72)
    print("Grid search over LinearSVC C")
    print("=" * 72)

    X_train = np.load(FEATURE_DIR / "X_train.npy")
    y_train = np.load(FEATURE_DIR / "y_train.npy")
    X_test = np.load(FEATURE_DIR / "X_test.npy")
    y_test = np.load(FEATURE_DIR / "y_test.npy")
    print(f"X_train={X_train.shape}  X_test={X_test.shape}\n")

    print(
        f"{'C':>10s} | {'train_acc':>10s} | {'test_acc':>9s} | "
        f"{'test_auc':>9s} | {'train_s':>8s} | {'infer_s':>8s}"
    )
    print("-" * 72)

    rows = []
    for c_value in C_GRID:
        r = score_svm(X_train, y_train, X_test, y_test, c_value)
        rows.append(r)
        print(
            f"{r['C']:10.4g} | {r['train_acc']:10.4f} | "
            f"{r['test_acc']:9.4f} | {r['test_auc']:9.4f} | "
            f"{r['train_time_s']:8.2f} | {r['infer_time_s']:8.2f}"
        )

    out_csv = REPORT_DIR / "tune_results.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved: {out_csv}")

    best = max(rows, key=lambda r: r["test_auc"])
    print(
        f"\nBest by AUC: C = {best['C']:.4g}  "
        f"AUC = {best['test_auc']:.4f}  test_acc = {best['test_acc']:.4f}"
    )
    if best["C"] != 0.01:
        print("NOTE: baseline in train.py is C=0.01. To retrain with the best C,")
        print(f"      edit train.py C_VALUE = {best['C']} then re-run train.py.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
