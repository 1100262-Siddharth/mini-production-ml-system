"""
Model Training, Imbalance Handling, Threshold Tuning & Serialization Module.
Author: Siddharth Sharma (1100262)
"""
import os
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline

from src.data_pipeline import (
    FEATURE_COLS,
    TARGET_COL,
    build_preprocessor,
    load_or_create_dataset,
    temporal_split,
)

ARTIFACT_PATH = "artifacts/fraud_pipeline_v1.joblib"


def tune_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Selects probability threshold maximizing F1-Macro on validation split."""
    thresholds = np.linspace(0.30, 0.99, 70)
    scores = [f1_score(y_true, (probs >= t).astype(int), average="macro") for t in thresholds]
    return float(thresholds[int(np.argmax(scores))])


def train_and_export(artifact_path: str = ARTIFACT_PATH, seed: int = 42):
    df = load_or_create_dataset()
    train_df, val_df, test_df = temporal_split(df)

    preprocessor = build_preprocessor()
    X_train = preprocessor.fit_transform(train_df[FEATURE_COLS])
    y_train = train_df[TARGET_COL].values
    X_val = preprocessor.transform(val_df[FEATURE_COLS])
    y_val = val_df[TARGET_COL].values

    baseline = LogisticRegression(class_weight="balanced", max_iter=500, random_state=seed)
    baseline.fit(X_train, y_train)
    base_val_probs = baseline.predict_proba(X_val)[:, 1]
    base_th = tune_threshold(y_val, base_val_probs)

    rf_clf = RandomForestClassifier(
        n_estimators=160,
        max_depth=12,
        min_samples_leaf=8,
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=-1,
    )
    rf_clf.fit(X_train, y_train)
    rf_val_probs = rf_clf.predict_proba(X_val)[:, 1]
    rf_th = tune_threshold(y_val, rf_val_probs)

    print(f"Validation Baseline LogReg -> PR-AUC: {average_precision_score(y_val, base_val_probs):.4f} | ROC-AUC: {roc_auc_score(y_val, base_val_probs):.4f} | Th: {base_th:.2f}")
    print(f"Validation Primary RF      -> PR-AUC: {average_precision_score(y_val, rf_val_probs):.4f} | ROC-AUC: {roc_auc_score(y_val, rf_val_probs):.4f} | Th: {rf_th:.2f}")

    production_pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", rf_clf),
    ])

    os.makedirs(os.path.dirname(artifact_path), exist_ok=True)
    bundle = {
        "model_version": "fraud_rf_v1.0.0",
        "pipeline": production_pipeline,
        "baseline_model": baseline,
        "threshold": rf_th,
        "baseline_threshold": base_th,
        "feature_cols": FEATURE_COLS,
    }
    joblib.dump(bundle, artifact_path, compress=3)
    size_kb = os.path.getsize(artifact_path) / 1024.0
    print(f"Serialized production artifact to {artifact_path} ({size_kb:.1f} KB)")
    return bundle


if __name__ == "__main__":
    train_and_export()
