"""
Synthetic data generator for the fraud detection MLOps demo.

Generates:
1. TRANSACTIONS - incoming payment transactions with features
2. GROUND_TRUTH - delayed labels (arrives hours after transaction)

Drift simulation: every batch shifts fraud patterns so the model
trained on old data degrades ~2 points per batch until it hits ~75%.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta


def generate_transactions(n_rows: int = 10000, batch_id: int = 0, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed + batch_id)

    # Base features
    amounts = rng.exponential(scale=150, size=n_rows).clip(1, 10000)
    merchant_categories = rng.choice(
        ["grocery", "electronics", "travel", "dining", "online", "gas", "atm"],
        size=n_rows,
        p=[0.25, 0.15, 0.10, 0.20, 0.15, 0.10, 0.05],
    )
    hours_since_last_txn = rng.exponential(scale=12, size=n_rows).clip(0.1, 168)
    distance_from_home_km = rng.exponential(scale=20, size=n_rows).clip(0, 5000)
    is_weekend = rng.choice([0, 1], size=n_rows, p=[0.7, 0.3])
    is_night = rng.choice([0, 1], size=n_rows, p=[0.75, 0.25])
    num_txns_last_hour = rng.poisson(lam=2, size=n_rows)
    card_present = rng.choice([0, 1], size=n_rows, p=[0.4, 0.6])

    # Drift simulation: shift fraud patterns over batches
    # Batch 0: fraud is CLEARLY high amount + travel/online + far + night
    # As batch_id increases: fraud shifts to CLEARLY low amount + grocery/gas + card-not-present
    drift_factor = min(batch_id / 8.0, 1.0)

    # Deterministic fraud assignment based on clear rules
    is_fraud = np.zeros(n_rows, dtype=int)

    for i in range(n_rows):
        # Original pattern score (strong, learnable signal)
        original_score = (
            (amounts[i] > 1000) * 3
            + (merchant_categories[i] in ["travel", "online"]) * 2
            + (distance_from_home_km[i] > 300) * 2
            + (is_night[i]) * 1
            + (num_txns_last_hour[i] > 6) * 2
        )

        # New pattern score (different signals entirely)
        new_score = (
            (amounts[i] < 20) * 3
            + (merchant_categories[i] in ["grocery", "gas", "atm"]) * 2
            + (card_present[i] == 0) * 2
            + (hours_since_last_txn[i] < 0.2) * 2
            + (is_weekend[i]) * 1
        )

        # Blend scores based on drift
        score = (1 - drift_factor) * original_score + drift_factor * new_score

        # Threshold: score >= 4 → fraud, score >= 2 → maybe fraud
        if score >= 4:
            is_fraud[i] = 1 if rng.random() < 0.90 else 0
        elif score >= 2:
            is_fraud[i] = 1 if rng.random() < 0.35 else 0

    # Cap fraud rate at ~10%
    fraud_indices = np.where(is_fraud == 1)[0]
    target_n_fraud = int(n_rows * 0.10)
    if len(fraud_indices) > target_n_fraud:
        remove = rng.choice(fraud_indices, size=len(fraud_indices) - target_n_fraud, replace=False)
        is_fraud[remove] = 0

    now = datetime.utcnow()
    timestamps = [now - timedelta(seconds=int(rng.integers(0, 3600))) for _ in range(n_rows)]

    df = pd.DataFrame({
        "TRANSACTION_ID": [f"txn_{batch_id}_{i:06d}" for i in range(n_rows)],
        "TIMESTAMP": timestamps,
        "AMOUNT": np.round(amounts, 2),
        "MERCHANT_CATEGORY": merchant_categories,
        "HOURS_SINCE_LAST_TXN": np.round(hours_since_last_txn, 2),
        "DISTANCE_FROM_HOME_KM": np.round(distance_from_home_km, 1),
        "IS_WEEKEND": is_weekend,
        "IS_NIGHT": is_night,
        "NUM_TXNS_LAST_HOUR": num_txns_last_hour,
        "CARD_PRESENT": card_present,
        "BATCH_ID": batch_id,
    })

    # Ground truth (stored separately, arrives with delay)
    ground_truth = pd.DataFrame({
        "TRANSACTION_ID": df["TRANSACTION_ID"],
        "IS_FRAUD": is_fraud,
        "LABEL_TIMESTAMP": [t + timedelta(hours=int(rng.integers(24, 72))) for t in timestamps],
        "BATCH_ID": batch_id,
    })

    return df, ground_truth


def generate_initial_training_data(n_rows: int = 50000, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate clean training data with no drift (batch_id=0)."""
    return generate_transactions(n_rows=n_rows, batch_id=0, seed=seed)


if __name__ == "__main__":
    # Test: generate initial + 3 drifted batches
    txns, labels = generate_initial_training_data(n_rows=50000)
    print(f"Training data: {len(txns)} rows, fraud rate: {labels['IS_FRAUD'].mean():.3f}")

    for batch in range(1, 4):
        txns_b, labels_b = generate_transactions(n_rows=10000, batch_id=batch)
        print(f"Batch {batch}: {len(txns_b)} rows, fraud rate: {labels_b['IS_FRAUD'].mean():.3f}")
