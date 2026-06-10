"""
Prefect flow: Fraud Detection MLOps Pipeline on SPCS.

Orchestrates the full ML lifecycle:
1. Simulate incoming transactions
2. Run inference with current champion model
3. Receive delayed ground truth labels
4. Detect drift (compare predictions vs actuals)
5. If performance < threshold: retrain on latest data
6. Evaluate challenger vs champion
7. If challenger wins: pause for human approval, then promote
8. Log all metrics to Snowflake, notify Slack
"""

import os
import json
from datetime import datetime

import numpy as np
import pandas as pd
import snowflake.connector
from prefect import flow, task, get_run_logger, pause_flow_run
from prefect.input import RunInput
from prefect.tasks import exponential_backoff
from snowflake.connector.pandas_tools import write_pandas

from data_generator import generate_transactions, generate_initial_training_data
from model import train_model, evaluate_model, predict, serialize_model, deserialize_model, prepare_features

SF_CONNECTION = os.environ.get("SNOWFLAKE_CONNECTION_NAME", "ARAMASAGARAM_AWS1")
SF_WAREHOUSE = os.environ.get("SNOWFLAKE_WAREHOUSE", "PREFECT_WH")
PERFORMANCE_THRESHOLD = 0.75
SLACK_BOT_TOKEN = os.environ.get("SLACK_BOT_TOKEN", "")
SLACK_CHANNEL = os.environ.get("SLACK_CHANNEL", "prefect-snowflake-demo")

_sf_conn = None


def get_connection():
    global _sf_conn
    if _sf_conn is None or _sf_conn.is_closed():
        token_path = "/snowflake/session/token"
        if os.path.exists(token_path):
            with open(token_path) as f:
                token = f.read().strip()
            _sf_conn = snowflake.connector.connect(
                account=os.environ.get("SNOWFLAKE_ACCOUNT", ""),
                host=os.environ.get("SNOWFLAKE_HOST", ""),
                authenticator="oauth",
                token=token,
                database="FRAUD_DETECTION_MLOPS",
                warehouse=SF_WAREHOUSE,
                schema="RAW",
            )
        else:
            _sf_conn = snowflake.connector.connect(connection_name=SF_CONNECTION)
            _sf_conn.cursor().execute(f"USE WAREHOUSE {SF_WAREHOUSE}")
        _sf_conn.cursor().execute("USE DATABASE FRAUD_DETECTION_MLOPS")
        _sf_conn.cursor().execute("ALTER SESSION SET QUERY_TAG = 'prefect-fraud-mlops'")
    return _sf_conn


class ModelPromotionDecision(RunInput):
    approved: bool
    reviewer_name: str
    notes: str = ""


@task(retries=2, retry_delay_seconds=exponential_backoff(backoff_factor=2), log_prints=True)
def setup_database() -> None:
    logger = get_run_logger()
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("CREATE DATABASE IF NOT EXISTS FRAUD_DETECTION_MLOPS")
    cur.execute("USE DATABASE FRAUD_DETECTION_MLOPS")
    cur.execute("CREATE SCHEMA IF NOT EXISTS RAW")
    cur.execute("CREATE SCHEMA IF NOT EXISTS MODELS")
    cur.execute("CREATE SCHEMA IF NOT EXISTS MONITORING")

    cur.execute("""
        CREATE TABLE IF NOT EXISTS RAW.TRANSACTIONS (
            TRANSACTION_ID VARCHAR, TIMESTAMP TIMESTAMP_NTZ,
            AMOUNT FLOAT, MERCHANT_CATEGORY VARCHAR,
            HOURS_SINCE_LAST_TXN FLOAT, DISTANCE_FROM_HOME_KM FLOAT,
            IS_WEEKEND INT, IS_NIGHT INT,
            NUM_TXNS_LAST_HOUR INT, CARD_PRESENT INT,
            BATCH_ID INT, LOADED_AT TIMESTAMP_NTZ DEFAULT CURRENT_TIMESTAMP()
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS RAW.GROUND_TRUTH (
            TRANSACTION_ID VARCHAR, IS_FRAUD INT,
            LABEL_TIMESTAMP TIMESTAMP_NTZ, BATCH_ID INT,
            LOADED_AT TIMESTAMP_NTZ DEFAULT CURRENT_TIMESTAMP()
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS RAW.PREDICTIONS (
            TRANSACTION_ID VARCHAR, MODEL_VERSION VARCHAR,
            PREDICTED_FRAUD INT, FRAUD_PROBABILITY FLOAT,
            PREDICTED_AT TIMESTAMP_NTZ, BATCH_ID INT
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS MODELS.MODEL_REGISTRY (
            MODEL_VERSION VARCHAR, STATUS VARCHAR,
            METRICS VARIANT, TRAINED_AT TIMESTAMP_NTZ,
            PROMOTED_AT TIMESTAMP_NTZ, PROMOTED_BY VARCHAR,
            MODEL_BLOB BINARY
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS MONITORING.DRIFT_LOG (
            BATCH_ID INT, MODEL_VERSION VARCHAR,
            ACCURACY FLOAT, PRECISION_SCORE FLOAT,
            RECALL FLOAT, F1 FLOAT, AUC_ROC FLOAT,
            N_SAMPLES INT, MEASURED_AT TIMESTAMP_NTZ DEFAULT CURRENT_TIMESTAMP(),
            DRIFT_DETECTED BOOLEAN
        )
    """)

    cur.close()
    logger.info("Database and tables created")


@task(retries=2, retry_delay_seconds=exponential_backoff(backoff_factor=2), log_prints=True)
def load_transactions(batch_id: int) -> dict:
    logger = get_run_logger()
    conn = get_connection()

    txns, ground_truth = generate_transactions(n_rows=10000, batch_id=batch_id)

    write_pandas(conn, txns, "TRANSACTIONS", database="FRAUD_DETECTION_MLOPS", schema="RAW")
    write_pandas(conn, ground_truth, "GROUND_TRUTH", database="FRAUD_DETECTION_MLOPS", schema="RAW")

    fraud_rate = ground_truth["IS_FRAUD"].mean()
    logger.info(f"Batch {batch_id}: loaded {len(txns)} transactions, fraud rate: {fraud_rate:.3f}")

    return {"batch_id": batch_id, "n_transactions": len(txns), "fraud_rate": round(fraud_rate, 4)}


@task(retries=2, retry_delay_seconds=exponential_backoff(backoff_factor=2), log_prints=True)
def run_inference(batch_id: int, model_version: str) -> dict:
    logger = get_run_logger()
    conn = get_connection()

    cur = conn.cursor()
    cur.execute(
        "SELECT MODEL_BLOB FROM FRAUD_DETECTION_MLOPS.MODELS.MODEL_REGISTRY "
        "WHERE MODEL_VERSION = %s AND STATUS = 'champion'",
        (model_version,),
    )
    row = cur.fetchone()
    cur.close()

    if not row:
        logger.warning(f"No champion model found for version {model_version}")
        return {"batch_id": batch_id, "predictions": 0}

    model_result = deserialize_model(row[0])
    model = model_result["model"]

    cur = conn.cursor()
    cur.execute(
        "SELECT TRANSACTION_ID, AMOUNT, MERCHANT_CATEGORY, HOURS_SINCE_LAST_TXN, "
        "DISTANCE_FROM_HOME_KM, IS_WEEKEND, IS_NIGHT, NUM_TXNS_LAST_HOUR, CARD_PRESENT, BATCH_ID "
        "FROM FRAUD_DETECTION_MLOPS.RAW.TRANSACTIONS WHERE BATCH_ID = %s",
        (batch_id,),
    )
    columns = [desc[0] for desc in cur.description]
    txns = pd.DataFrame(cur.fetchall(), columns=columns)
    cur.close()

    predictions = predict(model, txns)
    predictions["BATCH_ID"] = batch_id
    predictions["MODEL_VERSION"] = model_version

    write_pandas(conn, predictions, "PREDICTIONS", database="FRAUD_DETECTION_MLOPS", schema="RAW")

    n_flagged = int(predictions["PREDICTED_FRAUD"].sum())
    logger.info(f"Batch {batch_id}: {n_flagged}/{len(predictions)} flagged as fraud")

    return {"batch_id": batch_id, "predictions": len(predictions), "flagged": n_flagged}


@task(retries=2, retry_delay_seconds=exponential_backoff(backoff_factor=2), log_prints=True)
def detect_drift(batch_id: int, model_version: str) -> dict:
    logger = get_run_logger()
    conn = get_connection()

    cur = conn.cursor()
    cur.execute("""
        SELECT p.TRANSACTION_ID, p.PREDICTED_FRAUD, p.FRAUD_PROBABILITY, g.IS_FRAUD
        FROM FRAUD_DETECTION_MLOPS.RAW.PREDICTIONS p
        JOIN FRAUD_DETECTION_MLOPS.RAW.GROUND_TRUTH g ON p.TRANSACTION_ID = g.TRANSACTION_ID
        WHERE p.BATCH_ID = %s
    """, (batch_id,))
    columns = [desc[0] for desc in cur.description]
    results = pd.DataFrame(cur.fetchall(), columns=columns)
    cur.close()

    if len(results) == 0:
        logger.warning(f"No labeled data available for batch {batch_id}")
        return {"drift_detected": False, "metrics": {}}

    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

    metrics = {
        "accuracy": round(accuracy_score(results["IS_FRAUD"], results["PREDICTED_FRAUD"]), 4),
        "precision": round(precision_score(results["IS_FRAUD"], results["PREDICTED_FRAUD"], zero_division=0), 4),
        "recall": round(recall_score(results["IS_FRAUD"], results["PREDICTED_FRAUD"], zero_division=0), 4),
        "f1": round(f1_score(results["IS_FRAUD"], results["PREDICTED_FRAUD"], zero_division=0), 4),
        "auc_roc": round(roc_auc_score(results["IS_FRAUD"], results["FRAUD_PROBABILITY"]), 4),
    }

    drift_detected = metrics["auc_roc"] < PERFORMANCE_THRESHOLD

    drift_log = pd.DataFrame([{
        "BATCH_ID": batch_id,
        "MODEL_VERSION": model_version,
        "ACCURACY": metrics["accuracy"],
        "PRECISION_SCORE": metrics["precision"],
        "RECALL": metrics["recall"],
        "F1": metrics["f1"],
        "AUC_ROC": metrics["auc_roc"],
        "N_SAMPLES": len(results),
        "DRIFT_DETECTED": drift_detected,
    }])
    write_pandas(conn, drift_log, "DRIFT_LOG", database="FRAUD_DETECTION_MLOPS", schema="MONITORING")

    logger.info(
        f"Batch {batch_id}: auc={metrics['auc_roc']}, f1={metrics['f1']} "
        f"{'⚠️ DRIFT DETECTED' if drift_detected else '✓ OK'}"
    )

    return {"drift_detected": drift_detected, "metrics": metrics, "batch_id": batch_id}


@task(retries=2, retry_delay_seconds=exponential_backoff(backoff_factor=2), log_prints=True)
def retrain_model(use_batches_from: int = 0) -> dict:
    logger = get_run_logger()
    conn = get_connection()

    cur = conn.cursor()
    cur.execute("""
        SELECT t.TRANSACTION_ID, t.AMOUNT, t.MERCHANT_CATEGORY, t.HOURS_SINCE_LAST_TXN,
               t.DISTANCE_FROM_HOME_KM, t.IS_WEEKEND, t.IS_NIGHT, t.NUM_TXNS_LAST_HOUR,
               t.CARD_PRESENT, t.BATCH_ID, g.IS_FRAUD
        FROM FRAUD_DETECTION_MLOPS.RAW.TRANSACTIONS t
        JOIN FRAUD_DETECTION_MLOPS.RAW.GROUND_TRUTH g ON t.TRANSACTION_ID = g.TRANSACTION_ID
        WHERE t.BATCH_ID >= %s
    """, (use_batches_from,))
    columns = [desc[0] for desc in cur.description]
    training_data = pd.DataFrame(cur.fetchall(), columns=columns)
    cur.close()

    txns = training_data.drop(columns=["IS_FRAUD"])
    labels = training_data[["TRANSACTION_ID", "IS_FRAUD"]]

    logger.info(f"Retraining on {len(training_data)} rows (batches >= {use_batches_from})")

    result = train_model(txns, labels)

    model_bytes = serialize_model(result)
    model_version = result["version"]

    cur = conn.cursor()
    cur.execute(
        "INSERT INTO FRAUD_DETECTION_MLOPS.MODELS.MODEL_REGISTRY "
        "(MODEL_VERSION, STATUS, METRICS, TRAINED_AT, MODEL_BLOB) "
        "SELECT %s, %s, PARSE_JSON(%s), %s, %s",
        (model_version, "challenger", json.dumps(result["metrics"]), result["trained_at"], model_bytes),
    )
    cur.close()

    logger.info(f"Challenger model {model_version} trained: {result['metrics']}")

    return {"version": model_version, "metrics": result["metrics"]}


@task(retries=2, retry_delay_seconds=exponential_backoff(backoff_factor=2), log_prints=True)
def compare_models(champion_version: str, challenger_version: str) -> dict:
    logger = get_run_logger()
    conn = get_connection()

    cur = conn.cursor()
    cur.execute(
        "SELECT METRICS FROM FRAUD_DETECTION_MLOPS.MODELS.MODEL_REGISTRY WHERE MODEL_VERSION = %s",
        (champion_version,),
    )
    champion_metrics = json.loads(cur.fetchone()[0])

    cur.execute(
        "SELECT METRICS FROM FRAUD_DETECTION_MLOPS.MODELS.MODEL_REGISTRY WHERE MODEL_VERSION = %s",
        (challenger_version,),
    )
    challenger_metrics = json.loads(cur.fetchone()[0])
    cur.close()

    challenger_wins = challenger_metrics["auc_roc"] > champion_metrics["auc_roc"]

    logger.info(
        f"Champion ({champion_version}): auc={champion_metrics['auc_roc']} | "
        f"Challenger ({challenger_version}): auc={challenger_metrics['auc_roc']} | "
        f"Winner: {'challenger' if challenger_wins else 'champion'}"
    )

    return {
        "challenger_wins": challenger_wins,
        "champion_metrics": champion_metrics,
        "challenger_metrics": challenger_metrics,
    }


@task(retries=2, retry_delay_seconds=exponential_backoff(backoff_factor=2), log_prints=True)
def promote_model(challenger_version: str, champion_version: str, promoted_by: str) -> None:
    logger = get_run_logger()
    conn = get_connection()
    cur = conn.cursor()

    cur.execute(
        "UPDATE FRAUD_DETECTION_MLOPS.MODELS.MODEL_REGISTRY SET STATUS = 'retired' WHERE MODEL_VERSION = %s",
        (champion_version,),
    )
    cur.execute(
        "UPDATE FRAUD_DETECTION_MLOPS.MODELS.MODEL_REGISTRY "
        "SET STATUS = 'champion', PROMOTED_AT = CURRENT_TIMESTAMP(), PROMOTED_BY = %s "
        "WHERE MODEL_VERSION = %s",
        (promoted_by, challenger_version),
    )
    cur.close()

    logger.info(f"Model {challenger_version} promoted to champion by {promoted_by}")


@task(retries=1, retry_delay_seconds=exponential_backoff(backoff_factor=2), log_prints=True)
def notify_slack(message: str) -> None:
    logger = get_run_logger()
    import requests

    if SLACK_BOT_TOKEN:
        requests.post(
            "https://slack.com/api/chat.postMessage",
            headers={"Authorization": f"Bearer {SLACK_BOT_TOKEN}", "Content-Type": "application/json"},
            json={"channel": SLACK_CHANNEL, "text": message},
            timeout=10,
        )
        logger.info("Slack notification sent")
    else:
        logger.info(f"[Slack] {message}")


@task(retries=2, retry_delay_seconds=exponential_backoff(backoff_factor=2), log_prints=True)
def train_initial_model() -> str:
    logger = get_run_logger()
    conn = get_connection()

    txns, labels = generate_initial_training_data(n_rows=50000)
    write_pandas(conn, txns, "TRANSACTIONS", database="FRAUD_DETECTION_MLOPS", schema="RAW")
    write_pandas(conn, labels, "GROUND_TRUTH", database="FRAUD_DETECTION_MLOPS", schema="RAW")

    result = train_model(txns, labels, model_version="champion_v1")
    model_bytes = serialize_model(result)

    cur = conn.cursor()
    cur.execute(
        "INSERT INTO FRAUD_DETECTION_MLOPS.MODELS.MODEL_REGISTRY "
        "(MODEL_VERSION, STATUS, METRICS, TRAINED_AT, PROMOTED_AT, PROMOTED_BY, MODEL_BLOB) "
        "SELECT %s, %s, PARSE_JSON(%s), %s, CURRENT_TIMESTAMP(), %s, %s",
        ("champion_v1", "champion", json.dumps(result["metrics"]), result["trained_at"], "system", model_bytes),
    )
    cur.close()

    logger.info(f"Initial champion model trained: {result['metrics']}")
    return "champion_v1"


@flow(name="fraud-detection-mlops", log_prints=True)
def fraud_detection_pipeline(n_batches: int = 10):
    logger = get_run_logger()

    from prefect.runtime import flow_run
    flow_run_id = str(flow_run.id)

    get_connection()
    logger.info("Snowflake connection established")

    try:
        setup_database()
        champion_version = train_initial_model()

        notify_slack(f"🚀 Fraud detection pipeline started. Champion model: {champion_version}")

        for batch_id in range(1, n_batches + 1):
            logger.info(f"\n{'='*50}\nBatch {batch_id}/{n_batches}\n{'='*50}")

            load_transactions(batch_id)
            run_inference(batch_id, champion_version)
            drift_result = detect_drift(batch_id, champion_version)

            if drift_result["drift_detected"]:
                notify_slack(
                    f"⚠️ *Drift detected* in batch {batch_id}\n"
                    f"AUC-ROC: {drift_result['metrics']['auc_roc']} (threshold: {PERFORMANCE_THRESHOLD})\n"
                    f"Triggering retraining..."
                )

                challenger = retrain_model(use_batches_from=max(0, batch_id - 5))
                comparison = compare_models(champion_version, challenger["version"])

                if comparison["challenger_wins"]:
                    notify_slack(
                        f"🏆 Challenger model outperforms champion!\n"
                        f"Champion AUC: {comparison['champion_metrics']['auc_roc']} → "
                        f"Challenger AUC: {comparison['challenger_metrics']['auc_roc']}\n"
                        f"Awaiting human approval to promote..."
                    )

                    review = pause_flow_run(
                        wait_for_input=ModelPromotionDecision.with_initial_data(
                            approved=False, reviewer_name="",
                        ),
                        timeout=86400,
                    )

                    if review.approved:
                        promote_model(challenger["version"], champion_version, review.reviewer_name)
                        champion_version = challenger["version"]
                        notify_slack(
                            f"✅ Model {champion_version} promoted to champion by {review.reviewer_name}"
                        )
                    else:
                        notify_slack(
                            f"❌ Model promotion rejected by {review.reviewer_name}: {review.notes}"
                        )
                else:
                    notify_slack(
                        f"📊 Challenger did not outperform champion. Keeping current model.\n"
                        f"Champion AUC: {comparison['champion_metrics']['auc_roc']} | "
                        f"Challenger AUC: {comparison['challenger_metrics']['auc_roc']}"
                    )

        notify_slack(f"✅ Pipeline complete. Final champion: {champion_version}")
        logger.info(f"Pipeline complete. Final champion: {champion_version}")

    finally:
        global _sf_conn
        if _sf_conn and not _sf_conn.is_closed():
            _sf_conn.close()
            _sf_conn = None
        logger.info("Snowflake connection closed")


if __name__ == "__main__":
    fraud_detection_pipeline(n_batches=10)
