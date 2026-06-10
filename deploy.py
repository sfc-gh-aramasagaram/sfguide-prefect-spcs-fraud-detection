"""
Register the fraud detection pipeline as a Prefect deployment.

The flow code lives at /app/ inside the SPCS container. We override
the pull step to just set_working_directory to /app/.
"""

import os
from prefect.client.orchestration import get_client
from prefect.client.schemas.schedules import CronSchedule
import asyncio


async def register():
    async with get_client() as client:
        flow_id = await client.create_flow_from_name("fraud-detection-mlops")

        schedule = CronSchedule(cron="0 */6 * * *")

        deployment_id = await client.create_deployment(
            flow_id=flow_id,
            name="fraud-detection-continuous",
            work_pool_name="spcs-fraud-pool",
            schedules=[{"schedule": schedule, "active": True}],
            tags=["fraud", "mlops", "spcs"],
            description="Continuous fraud model retraining with drift detection",
            parameters={"n_batches": 10},
            entrypoint="pipeline.py:fraud_detection_pipeline",
            pull_steps=[
                {"prefect.deployments.steps.set_working_directory": {"directory": "/app"}}
            ],
        )
        print(f"Deployment created: {deployment_id}")


if __name__ == "__main__":
    asyncio.run(register())
