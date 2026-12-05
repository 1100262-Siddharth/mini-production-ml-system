"""
Holdout Test Set Evaluation & Drift Monitoring (PSI / KS) Diagnostics.
Author: Siddharth Sharma (1100262)
"""
import os
import joblib
import numpy as np
from scipy.stats import ks_2samp
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.data_pipeline import FEATURE_COLS, TARGET_COL, load_or_create_dataset, temporal_split
from src.train import ARTIFACT_PATH, train_and_export


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Computes Population Stability Index (PSI) between reference and target distributions."""
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]
    breaks = np.percentile(expected, np.linspace(0, 100, bins + 1))
    breaks[0], breaks[-1] = -np.inf, np.inf
    exp_pct = np.clip(np.histogram(expected, bins=breaks)[0] / len(expected), 1e-6, 1.0)
    act_pct = np.clip(np.histogram(actual, bins=breaks)[0] / len(actual), 1e-6, 1.0)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def evaluate_model():
    if not os.path.exists(ARTIFACT_PATH):
        train_and_export()

    bundle = joblib.load(ARTIFACT_PATH)
    pipeline = bundle["pipeline"]
    threshold = bundle["threshold"]

    df = load_or_create_dataset()
    train_df, _, test_df = temporal_split(df)
    X_test_raw = test_df[FEATURE_COLS]
    y_test = test_df[TARGET_COL].values

    probs = pipeline.predict_proba(X_test_raw)[:, 1]
    preds = (probs >= threshold).astype(int)

    pr_auc = average_precision_score(y_test, probs)
    roc_auc = roc_auc_score(y_test, probs)
    f1_mac = f1_score(y_test, preds, average="macro")
    prec = precision_score(y_test, preds, zero_division=0)
    rec = recall_score(y_test, preds, zero_division=0)
    cm = confusion_matrix(y_test, preds)

    print("=" * 64)
    print(f"HOLDOUT TEST EVALUATION ({bundle['model_version']} | Threshold={threshold:.2f})")
    print("=" * 64)
    print(f"PR-AUC    : {pr_auc:.4f}")
    print(f"ROC-AUC   : {roc_auc:.4f}")
    print(f"F1-Macro  : {f1_mac:.4f}")
    print(f"Precision : {prec:.4f} | Recall: {rec:.4f}")
    print(f"Confusion Matrix:\n{cm}")

    print("\n" + "=" * 64)
    print("FEATURE DRIFT DIAGNOSTICS (TRAIN vs. TEST)")
    print("=" * 64)
    for col in ["amount", "device_trust_score", "tx_velocity_1h", "distance_from_home_km"]:
        psi_val = compute_psi(train_df[col].values, test_df[col].values)
        ks_stat, ks_p = ks_2samp(train_df[col].dropna(), test_df[col].dropna())
        status = "OK" if psi_val < 0.10 else ("WARNING" if psi_val < 0.25 else "CRITICAL")
        print(f"{col:<22} | PSI={psi_val:.4f} [{status}] | KS={ks_stat:.4f} (p={ks_p:.3f})")


if __name__ == "__main__":
    evaluate_model()
