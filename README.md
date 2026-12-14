# Customer Churn Prediction & Analytics Platform

An end-to-end **Database and Machine Learning Integration** platform built with **PostgreSQL 16**, **SQLAlchemy 2.0**, **Alembic**, **FastAPI**, **Scikit-learn**, **Streamlit**, **Plotly**, **Docker Compose**, and **Pytest**.

## Mandatory Data Flow

```text
Kaggle Telco CSV (one-time ingestion)
  → PostgreSQL (customers, data_ingestion_batches)
  → SQL Queries (SQLAlchemy)
  → Data Preprocessing (SimpleImputer, StandardScaler, OneHotEncoder)
  → Machine Learning (Logistic Regression & Random Forest)
  → Predictions & Metrics → PostgreSQL (model_registry, model_metrics, prediction_runs, predictions)
  → FastAPI (/api/v1/*)
  → Streamlit + Plotly Dashboard
```

## Quick Start (Docker Compose)

1. **Configure environment:**
   ```bash
   cp .env.example .env
   ```
2. **Start PostgreSQL, FastAPI, and Streamlit:**
   ```bash
   docker compose up --build -d
   ```
3. **Verify services:**
   - FastAPI Swagger Docs: `http://localhost:8000/docs`
   - Streamlit Dashboard: `http://localhost:8501`
4. **Ingest the Kaggle Telco Customer Churn CSV (`WA_Fn-UseC_-Telco-Customer-Churn.csv`):**
   - Open `http://localhost:8501` → **Overview** page → upload the CSV, **or** use `curl`:
     ```bash
     curl -F "file=@data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv" http://localhost:8000/api/v1/ingestion/csv
     ```
5. **Run the automated test suite against the isolated `churn_test` PostgreSQL database:**
   ```bash
   docker compose exec api pytest
   ```

## Database Migrations (Alembic)

Migrations run automatically on `api` container startup (`alembic upgrade head`). To run or create migrations manually:

```bash
docker compose exec api alembic upgrade head
docker compose exec api alembic downgrade -1
```
