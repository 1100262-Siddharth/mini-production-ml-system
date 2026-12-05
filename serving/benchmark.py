"""
Empirical Latency (p50/p95/p99) and Batch Throughput Profiler.
Author: Siddharth Sharma (1100262)
"""
import time
import numpy as np
from fastapi.testclient import TestClient

from serving.app import app
from src.data_pipeline import FEATURE_COLS, load_or_create_dataset, temporal_split


def run_benchmark(n_requests: int = 300):
    df = load_or_create_dataset()
    _, _, test_df = temporal_split(df)
    client = TestClient(app)

    sample_payload = {
        "transaction_id": "TXN_WARMUP",
        "amount": 120.0,
        "merchant_category": "grocery",
        "channel": "pos_chip",
        "tx_velocity_1h": 1,
        "tx_velocity_24h": 3,
        "distance_from_home_km": 5.2,
        "account_age_days": 600,
        "is_international": 0,
        "device_trust_score": 0.91,
        "hour_of_day": 14,
    }
    client.post("/predict", json=sample_payload)

    latencies = []
    for i in range(n_requests):
        row = test_df.iloc[i % len(test_df)]
        payload = {
            "transaction_id": str(row["transaction_id"]),
            "amount": float(row["amount"]),
            "merchant_category": str(row["merchant_category"]),
            "channel": str(row["channel"]),
            "tx_velocity_1h": int(row["tx_velocity_1h"]),
            "tx_velocity_24h": int(row["tx_velocity_24h"]),
            "distance_from_home_km": None if np.isnan(row["distance_from_home_km"]) else float(row["distance_from_home_km"]),
            "account_age_days": int(row["account_age_days"]),
            "is_international": int(row["is_international"]),
            "device_trust_score": None if np.isnan(row["device_trust_score"]) else float(row["device_trust_score"]),
            "hour_of_day": int(row["hour_of_day"]),
        }
        t0 = time.perf_counter()
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 200
        latencies.append((time.perf_counter() - t0) * 1000.0)

    p50, p95, p99 = np.percentile(latencies, [50, 95, 99])
    print("=" * 60)
    print(f"ONLINE FASTAPI LATENCY BENCHMARK ({n_requests} SEQUENTIAL REQUESTS)")
    print("=" * 60)
    print(f"p50 (Median) : {p50:.2f} ms")
    print(f"p95          : {p95:.2f} ms")
    print(f"p99          : {p99:.2f} ms")

    from serving.app import MODEL_BUNDLE
    t0 = time.perf_counter()
    _ = MODEL_BUNDLE["pipeline"].predict_proba(test_df[FEATURE_COLS])[:, 1]
    batch_elapsed = time.perf_counter() - t0
    print(f"\nBATCH THROUGHPUT ({len(test_df)} RECORDS): {len(test_df) / batch_elapsed:,.0f} records/sec")


if __name__ == "__main__":
    run_benchmark()
