"""
Fraud detection model training and evaluation.

Uses XGBoost for binary classification (fraud vs legitimate).
Supports champion/challenger comparison for model promotion decisions.
"""

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
import pickle
from datetime import datetime


FEATURE_COLUMNS = [
    "AMOUNT",
    "HOURS_SINCE_LAST_TXN",
    "DISTANCE_FROM_HOME_KM",
    "IS_WEEKEND",
    "IS_NIGHT",
    "NUM_TXNS_LAST_HOUR",
    "CARD_PRESENT",
    "CAT_GROCERY",
    "CAT_ELECTRONICS",
    "CAT_TRAVEL",
    "CAT_DINING",
    "CAT_ONLINE",
    "CAT_GAS",
    "CAT_ATM",
]


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    features = df.copy()
    cat_dummies = pd.get_dummies(features["MERCHANT_CATEGORY"], prefix="CAT")
    cat_dummies.columns = cat_dummies.columns.str.upper()
    for col in ["CAT_GROCERY", "CAT_ELECTRONICS", "CAT_TRAVEL", "CAT_DINING", "CAT_ONLINE", "CAT_GAS", "CAT_ATM"]:
        if col in cat_dummies.columns:
            features[col] = cat_dummies[col].astype(int)
        else:
            features[col] = 0
    return features[FEATURE_COLUMNS]


def train_model(
    transactions: pd.DataFrame,
    labels: pd.DataFrame,
    model_version: str = None,
) -> dict:
    merged = transactions.merge(labels[["TRANSACTION_ID", "IS_FRAUD"]], on="TRANSACTION_ID")
    X = prepare_features(merged)
    y = merged["IS_FRAUD"]

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        scale_pos_weight=(y_train == 0).sum() / max((y_train == 1).sum(), 1),
        use_label_encoder=False,
        eval_metric="aucpr",
        random_state=42,
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )

    y_pred = model.predict(X_val)
    y_proba = model.predict_proba(X_val)[:, 1]

    metrics = {
        "accuracy": round(accuracy_score(y_val, y_pred), 4),
        "precision": round(precision_score(y_val, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_val, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_val, y_pred, zero_division=0), 4),
        "auc_roc": round(roc_auc_score(y_val, y_proba), 4),
        "training_rows": len(X_train),
        "validation_rows": len(X_val),
        "fraud_rate": round(y.mean(), 4),
    }

    if model_version is None:
        model_version = f"v_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}"

    return {
        "model": model,
        "metrics": metrics,
        "version": model_version,
        "trained_at": datetime.utcnow().isoformat(),
        "feature_columns": FEATURE_COLUMNS,
    }


def evaluate_model(model, transactions: pd.DataFrame, labels: pd.DataFrame) -> dict:
    merged = transactions.merge(labels[["TRANSACTION_ID", "IS_FRAUD"]], on="TRANSACTION_ID")
    X = prepare_features(merged)
    y = merged["IS_FRAUD"]

    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)[:, 1]

    return {
        "accuracy": round(accuracy_score(y, y_pred), 4),
        "precision": round(precision_score(y, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y, y_pred, zero_division=0), 4),
        "auc_roc": round(roc_auc_score(y, y_proba), 4),
        "n_samples": len(y),
        "fraud_rate": round(y.mean(), 4),
    }


def predict(model, transactions: pd.DataFrame) -> pd.DataFrame:
    X = prepare_features(transactions)
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    return pd.DataFrame({
        "TRANSACTION_ID": transactions["TRANSACTION_ID"],
        "PREDICTED_FRAUD": predictions,
        "FRAUD_PROBABILITY": np.round(probabilities, 4),
        "PREDICTED_AT": datetime.utcnow(),
    })


def serialize_model(model_result: dict) -> bytes:
    return pickle.dumps(model_result)


def deserialize_model(model_bytes: bytes) -> dict:
    return pickle.loads(model_bytes)


if __name__ == "__main__":
    from data_generator import generate_initial_training_data, generate_transactions

    # Train on clean data
    txns, labels = generate_initial_training_data(n_rows=50000)
    result = train_model(txns, labels, model_version="champion_v1")
    print(f"Champion trained: {result['metrics']}")

    # Evaluate on drifted data
    for batch in range(1, 6):
        txns_b, labels_b = generate_transactions(n_rows=10000, batch_id=batch)
        metrics = evaluate_model(result["model"], txns_b, labels_b)
        print(f"Batch {batch} performance: accuracy={metrics['accuracy']}, f1={metrics['f1']}, auc={metrics['auc_roc']}")
