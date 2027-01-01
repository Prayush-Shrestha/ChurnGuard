# ChurnGuard — End-to-End Local MLOps Pipeline

**ChurnGuard** is a production-style local MLOps platform for **Customer Churn Prediction** featuring synthetic data generation (with controllable distribution shift), experiment tracking and model registry promotion with **MLflow**, data drift monitoring with **Evidently AI**, automated drift-triggered retraining orchestrated by **Prefect**, and real-time model serving via **FastAPI**.

---

## Architecture Overview

```text
+-----------------------+      +---------------------------+      +-------------------------+
| src/data_generator.py | ---> | data/reference.csv        | ---> | src/train.py            |
| (baseline & --drift)  |      | data/incoming.csv         |      | (RandomForest + MLflow) |
+-----------------------+      +---------------------------+      +-----------+-------------+
                                           |                                  |
                                           v                                  v
                               +---------------------------+      +-------------------------+
                               | src/monitor.py            |      | MLflow SQLite Registry  |
                               | (Evidently AI Drift Check)|      | ChurnGuardModel@champion|
                               +-----------+---------------+      +-----------+-------------+
                                           |                                  |
                    reports/drift_report.html + drift_metrics.json            |
                                           |                                  v
                               +-----------v---------------+      +-------------------------+
                               | src/pipeline.py (Prefect) |      | src/api.py (FastAPI)    |
                               | Auto-retrain on drift     |      | /health /predict        |
                               +---------------------------+      | /drift-report /reload   |
                                                                  +-----------+-------------+
                                                                              |
                                                                              v
                                                                   data/predictions_log.csv
```

---

## Project Structure

```text
ChurnGuard/
├── data/                     # Generated baseline/incoming CSVs & prediction logs
├── reports/                  # Evidently AI HTML drift report & JSON drift metrics
├── src/
│   ├── config.py             # Paths, schema constants, and MLflow settings
│   ├── validation.py         # Schema, null, dtype, and range validation
│   ├── data_generator.py     # Baseline and --drift synthetic churn data generator
│   ├── train.py              # Sklearn pipeline training + MLflow Registry champion gate
│   ├── monitor.py            # Evidently AI drift report + JSON metrics generator
│   ├── pipeline.py           # Prefect flow: Ingest -> Validate -> Drift -> Retrain/Promote
│   └── api.py                # FastAPI service (/health, /predict, /drift-report, /reload)
├── tests/
│   ├── test_validation.py    # Unit tests for data generation and validation rules
│   └── test_api.py           # Unit tests for FastAPI endpoints and CSV prediction logging
├── requirements.txt          # Pinned compatible dependencies (Python 3.11+)
├── Dockerfile
├── docker-compose.yml
└── README.md
```

---

## Quickstart on Windows PowerShell (Local Virtual Environment)

### 1. Create and Activate the Virtual Environment
```powershell
cd D:\ChurnGuard
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Generate Baseline Customer Churn Dataset
Creates `data/reference.csv` (2,000 rows by default):
```powershell
python -m src.data_generator
```

### 3. Run Initial Model Training & MLflow Registration
Validates `data/reference.csv`, trains the `RandomForestClassifier` pipeline, logs parameters/metrics/artifacts to local SQLite (`mlflow.db`), registers `ChurnGuardModel`, and promotes Version 1 to alias `champion`:
```powershell
python -m src.train
```

*(Optional)* Launch the MLflow UI in a separate PowerShell window to inspect runs and registered models:
```powershell
.\.venv\Scripts\Activate.ps1
mlflow ui --backend-store-uri sqlite:///D:/ChurnGuard/mlflow.db --default-artifact-root ./mlartifacts --port 5000
```
Open http://127.0.0.1:5000 in your browser.

### 4. Simulate Incoming Data Drift & Run the Prefect Auto-Retrain Flow
Generate a drifted incoming batch (`data/incoming.csv` with higher `monthly_charges`, more `support_tickets`, and lower `usage_hours`):
```powershell
python -m src.data_generator --drift
```

Run standalone drift monitoring (optional — the Prefect pipeline also runs this step):
```powershell
python -m src.monitor
```

Run the full Prefect MLOps pipeline (`Ingest -> Validate -> Check Drift -> Retrain -> Re-evaluate & Promote`):
```powershell
python -m src.pipeline
```
This saves:
- `reports/drift_report.html` — interactive Evidently AI report
- `reports/drift_metrics.json` — structured dataset & per-column drift metrics
- Registers a retrained challenger in MLflow and promotes it to `@champion` **only if** its F1 score beats the current champion on the holdout evaluation split.

### 5. Start the FastAPI Model Serving API
```powershell
uvicorn src.api:app --host 127.0.0.1 --port 8000 --reload
```

Test the endpoints from another PowerShell window:

- **Health check (shows loaded champion version):**
```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/health -Method Get
```

- **Predict customer churn (logs every request to `data/predictions_log.csv`):**
```powershell
$body = @{
    tenure = 5
    monthly_charges = 104.50
    support_tickets = 5
    contract_type = "month-to-month"
    usage_hours = 11.5
} | ConvertTo-Json

Invoke-RestMethod -Uri http://127.0.0.1:8000/predict -Method Post -ContentType "application/json" -Body $body
```

- **Reload champion model after retraining (without restarting the API):**
```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/reload -Method Post
```

- **View Evidently AI HTML Drift Report:**
  Open http://127.0.0.1:8000/drift-report in your browser (or JSON summary at http://127.0.0.1:8000/drift-metrics).
- **Interactive Swagger API Docs:**
  Open http://127.0.0.1:8000/docs in your browser.

### 6. Run Unit Tests
```powershell
pytest -v
```

---

## Optional: Run with Docker Compose

Start MLflow Tracking Server (port `5000`) and FastAPI Serving API (port `8000`):
```powershell
docker compose up --build -d
```

Generate baseline data, train the initial model, and run the drift + retraining pipeline inside containers:
```powershell
docker compose exec api python -m src.data_generator
docker compose exec api python -m src.train
docker compose --profile pipeline run --rm pipeline
Invoke-RestMethod -Uri http://127.0.0.1:8000/reload -Method Post
```

Stop and clean up containers:
```powershell
docker compose down
```
