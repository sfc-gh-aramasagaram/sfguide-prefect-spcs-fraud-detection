FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY data_generator.py model.py pipeline.py deploy.py ./

ENV PREFECT_RESULTS_PERSIST_BY_DEFAULT=true

# The worker polls Prefect Cloud for scheduled flow runs and executes them
CMD ["prefect", "worker", "start", "--pool", "spcs-fraud-pool", "--type", "process"]
