"""
FastAPI Real-Time Fraud Scoring REST Service with Fallback Degradation.
Author: Siddharth Sharma (1100262)
"""
import logging
import os
import time
import joblib
import pandas as pd
from fastapi import FastAPI

from serving.schemas import PredictionResponse, TransactionRequest
from src.data_pipeline import FEATURE_COLS
from src.train import ARTIFACT_PATH, train_and_export

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("fraud-api")

app = FastAPI(
    title="Real-Time Financial Fraud Scoring Service",
    version="1.0.0",
    description="Production REST API for low-latency fraud risk scoring (Siddharth Sharma - 1100262)",
)


def load_artifact():
    if not os.path.exists(ARTIFACT_PATH):
        logger.warning("Model artifact not found at %s. Running training pipeline...", ARTIFACT_PATH)
        train_and_export(ARTIFACT_PATH)
    return joblib.load(ARTIFACT_PATH)


MODEL_BUNDLE = load_artifact()


def heuristic_fallback(tx: TransactionRequest) -> tuple[float, int]:
    """Deterministic rule-based backup if primary ML model fails at runtime."""
    trust = tx.device_trust_score if tx.device_trust_score is not None else 0.5
    high_risk = (
        (tx.amount > 1500.0 and tx.is_international == 1)
        or (tx.tx_velocity_1h >= 6 and trust < 0.35)
    )
    prob = 0.85 if high_risk else 0.02
    return prob, int(high_risk)


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": MODEL_BUNDLE is not None,
        "model_version": MODEL_BUNDLE.get("model_version", "unknown"),
        "decision_threshold": MODEL_BUNDLE.get("threshold", 0.5),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_fraud(payload: TransactionRequest):
    t0 = time.perf_counter()
    threshold = float(MODEL_BUNDLE["threshold"])
    model_version = str(MODEL_BUNDLE["model_version"])
    fallback_used = False

    try:
        record = {col: getattr(payload, col) for col in FEATURE_COLS}
        df_row = pd.DataFrame([record])
        prob = float(MODEL_BUNDLE["pipeline"].predict_proba(df_row)[0, 1])
        pred = int(prob >= threshold)
    except Exception as exc:
        logger.error("Primary inference failed for %s: %s. Engaging fallback.", payload.transaction_id, exc)
        prob, pred = heuristic_fallback(payload)
        fallback_used = True

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    decision = "BLOCK_REVIEW" if pred == 1 else "APPROVE"
    logger.info(
        "tx_id=%s prob=%.4f decision=%s fallback=%s latency_ms=%.2f",
        payload.transaction_id, prob, decision, fallback_used, elapsed_ms,
    )

    return PredictionResponse(
        transaction_id=payload.transaction_id,
        fraud_probability=round(prob, 6),
        is_fraud=pred,
        decision=decision,
        threshold_used=threshold,
        model_version=model_version,
        fallback_triggered=fallback_used,
        latency_ms=round(elapsed_ms, 3),
    )
