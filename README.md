# Run Prefect Workers on Snowpark Container Services

Companion repository for the guide: [Run Orchestration Where Your Data Lives: Prefect Workers on SPCS](https://www.snowflake.com/en/developers/guides/prefect-spcs-fraud-detection-mlops/)

This repo contains a complete working example of deploying a Prefect worker on Snowpark Container Services (SPCS) with a fraud detection MLOps pipeline as the sample workload.

## Architecture

![Architecture](assets/architecture.png)

**Prefect Cloud** handles orchestration — scheduling, state management, retries, human approvals, observability.  
**Snowpark Container Services** provides the execution layer — managed containers, automatic authentication, governed network access.

## Repository Structure

```
├── pipeline.py          # Prefect flow: fraud detection with drift monitoring
├── model.py             # XGBoost model training, evaluation, serialization
├── data_generator.py    # Synthetic transaction generator with concept drift
├── deploy.py            # Register the deployment with Prefect Cloud
├── Dockerfile           # Worker container image
├── requirements.txt     # Python dependencies
├── setup_spcs.sql       # Snowflake infrastructure setup (compute pool, image repo, EAI)
└── assets/
    └── architecture.png # Architecture diagram
```

## Prerequisites

- Snowflake account with ACCOUNTADMIN role
- [Docker Desktop](https://www.docker.com/products/docker-desktop/)
- [Prefect Cloud](https://app.prefect.cloud) account (free tier works)
- [Snowflake CLI](https://docs.snowflake.com/en/developer-guide/snowflake-cli/index) (`snow`)
- Python 3.11+

## Quick Start

### 1. Snowflake Infrastructure

Run `setup_spcs.sql` in a Snowflake worksheet to create:
- Compute pool (`PREFECT_FRAUD_POOL`)
- Image repository (`FRAUD_DETECTION_MLOPS.IMAGES.REPO`)
- Network rule + External Access Integration (allows Prefect Cloud + Slack)
- Database and tables for the fraud pipeline

```sql
-- Run setup_spcs.sql in Snowsight or via SnowSQL
```

Note the image repository URL from `SHOW IMAGE REPOSITORIES`.

### 2. Build and Push the Docker Image

```bash
# Login to Snowflake image registry
snow spcs image-registry login --connection <your_connection>

# Build for linux/amd64
REPO_URL="<org>-<acct>.registry.snowflakecomputing.com/fraud_detection_mlops/images/repo"
docker build --platform linux/amd64 -t "${REPO_URL}/fraud-pipeline:latest" .

# Push
docker push "${REPO_URL}/fraud-pipeline:latest"
```

### 3. Deploy the Worker Service

```sql
CREATE SERVICE FRAUD_DETECTION_MLOPS.IMAGES.PREFECT_WORKER
  IN COMPUTE POOL PREFECT_FRAUD_POOL
  FROM SPECIFICATION $$
  spec:
    containers:
    - name: worker
      image: <REPO_URL>/fraud-pipeline:latest
      env:
        PREFECT_API_URL: "<your-prefect-api-url>"
        PREFECT_API_KEY: "<your-prefect-api-key>"
        SNOWFLAKE_WAREHOUSE: "PREFECT_WH"
      resources:
        requests:
          cpu: 1
          memory: 2Gi
        limits:
          cpu: 2
          memory: 4Gi
  $$
  EXTERNAL_ACCESS_INTEGRATIONS = (PREFECT_EAI)
  MIN_INSTANCES = 1
  MAX_INSTANCES = 1;
```

Verify the worker is running:

```sql
SELECT SYSTEM$GET_SERVICE_LOGS('FRAUD_DETECTION_MLOPS.IMAGES.PREFECT_WORKER', '0', 'worker', 10);
-- → Worker 'ProcessWorker ...' started!
```

### 4. Register the Deployment

```bash
export PREFECT_API_URL="https://api.prefect.cloud/api/accounts/<id>/workspaces/<id>"
export PREFECT_API_KEY="pnu_..."

python deploy.py
```

### 5. Trigger a Run

```bash
prefect deployment run 'fraud-detection-mlops/fraud-detection-continuous'
```

Or wait for the CRON schedule (every 6 hours).

## Running Locally (Without SPCS)

You can test the pipeline locally against your Snowflake account:

```bash
export SNOWFLAKE_CONNECTION_NAME=<your_connection>
export PREFECT_RESULTS_PERSIST_BY_DEFAULT=true

python pipeline.py
```

The same code works locally (named connection) and on SPCS (auto-injected OAuth token).

## How It Works

The pipeline runs 10 batches of synthetic transactions, each with increasing concept drift:

1. **Load** — Generate transactions and ground truth labels
2. **Infer** — Score with current champion model (XGBoost)
3. **Detect** — Compare predictions vs actuals; flag if AUC-ROC < 0.75
4. **Retrain** — If drift detected, train challenger on recent batches
5. **Compare** — Head-to-head champion vs challenger on AUC-ROC
6. **Approve** — If challenger wins, pause for human approval in Prefect Cloud
7. **Promote** — Swap champion/challenger status in model registry

Expected drift pattern:
```
Batch 1: AUC=0.89 → OK
Batch 2: AUC=0.79 → OK
Batch 3: AUC=0.66 → DRIFT DETECTED
Batch 4: AUC=0.52 → DRIFT DETECTED
```

## Cleanup

```sql
ALTER COMPUTE POOL PREFECT_FRAUD_POOL STOP ALL;
DROP SERVICE IF EXISTS FRAUD_DETECTION_MLOPS.IMAGES.PREFECT_WORKER;
DROP COMPUTE POOL IF EXISTS PREFECT_FRAUD_POOL;
DROP DATABASE IF EXISTS FRAUD_DETECTION_MLOPS;
DROP NETWORK RULE IF EXISTS PREFECT_EGRESS;
DROP EXTERNAL ACCESS INTEGRATION IF EXISTS PREFECT_EAI;
```

## Resources

- [Guide: Run Prefect Workers on SPCS](https://www.snowflake.com/en/developers/guides/prefect-spcs-fraud-detection-mlops/)
- [Prefect Workers documentation](https://docs.prefect.io/v3/deploy/infrastructure-concepts/workers)
- [SPCS documentation](https://docs.snowflake.com/en/developer-guide/snowpark-container-services/overview)
- [Prefect + Snowflake: Getting Started](https://www.snowflake.com/en/developers/guides/getting-started-with-prefect-and-snowflake/)
