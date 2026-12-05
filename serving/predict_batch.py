"""
Production Batch CLI Scoring Entrypoint.
Author: Siddharth Sharma (1100262)
"""
import argparse
import logging
import os
import time
import joblib
import pandas as pd

from src.data_pipeline import FEATURE_COLS
from src.train import ARTIFACT_PATH, train_and_export

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("batch-scorer")


def run_batch_inference(input_path: str, output_path: str, artifact_path: str = ARTIFACT_PATH):
    if not os.path.exists(artifact_path):
        train_and_export(artifact_path)

    bundle = joblib.load(artifact_path)
    pipeline = bundle["pipeline"]
    threshold = float(bundle["threshold"])

    logger.info("Reading input records from %s", input_path)
    df = pd.read_csv(input_path)
    if "transaction_id" not in df.columns:
        df["transaction_id"] = [f"BATCH_{i:06d}" for i in range(len(df))]

    t0 = time.perf_counter()
    probs = pipeline.predict_proba(df[FEATURE_COLS])[:, 1]
    preds = (probs >= threshold).astype(int)
    elapsed = time.perf_counter() - t0

    out_df = pd.DataFrame({
        "transaction_id": df["transaction_id"],
        "fraud_probability": probs.round(6),
        "is_fraud_pred": preds,
        "decision": ["BLOCK_REVIEW" if p == 1 else "APPROVE" for p in preds],
        "model_version": bundle["model_version"],
    })
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    out_df.to_csv(output_path, index=False)

    throughput = len(df) / max(elapsed, 1e-6)
    logger.info(
        "Scored %d records in %.4fs (%.0f records/sec). Flagged %d alerts. Saved to %s",
        len(df), elapsed, throughput, int(preds.sum()), output_path,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch Fraud Scoring CLI")
    parser.add_argument("--input", default="data/sample_unseen.csv", help="Path to unseen input CSV")
    parser.add_argument("--output", default="data/batch_predictions.csv", help="Path to output CSV")
    args = parser.parse_args()
    run_batch_inference(args.input, args.output)
