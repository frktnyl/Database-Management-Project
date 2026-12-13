"""End-to-end smoke test covering the full mandatory PostgreSQL -> ML -> PostgreSQL -> API flow."""

from fastapi.testclient import TestClient


def test_end_to_end_churn_pipeline_and_benchmark(
    client: TestClient, sample_telco_csv_bytes: bytes
) -> None:
    # 1. Ingest initial CSV into PostgreSQL
    ingest_res = client.post(
        "/api/v1/ingestion/csv",
        files={"file": ("telco.csv", sample_telco_csv_bytes, "text/csv")},
    )
    assert ingest_res.status_code == 201
    assert ingest_res.json()["inserted_count"] == 30

    # 2. Train both Logistic Regression and Random Forest from PostgreSQL
    train_res = client.post(
        "/api/v1/models/train",
        json={
            "algorithms": ["logistic_regression", "random_forest"],
            "test_size": 0.2,
            "activate_best": True,
        },
    )
    assert train_res.status_code == 201
    assert len(train_res.json()["trained_models"]) == 2

    # 3. Compare models
    compare_res = client.get("/api/v1/models/compare")
    assert compare_res.status_code == 200
    assert len(compare_res.json()["models"]) == 2

    # 4. Single prediction by customer_id
    single_res = client.post(
        "/api/v1/predictions/single",
        json={"customer_id": 1, "decision_threshold": 0.5},
    )
    assert single_res.status_code == 201
    assert single_res.json()["run"]["run_type"] == "single"

    # 5. Batch prediction from PostgreSQL
    batch_res = client.post(
        "/api/v1/predictions/batch",
        json={"contract_type": "Month-to-month", "limit": 50},
    )
    assert batch_res.status_code == 201
    batch_run_id = batch_res.json()["run"]["run_id"]
    assert batch_res.json()["run"]["total_records"] > 0

    # 6. Verify prediction history persistence
    history_res = client.get(f"/api/v1/predictions/runs/{batch_run_id}")
    assert history_res.status_code == 200
    assert len(history_res.json()["predictions"]) == batch_res.json()["run"]["total_records"]

    # 7. Run 3-way Relational vs JSONB storage benchmark
    bench_res = client.post(
        "/api/v1/benchmarks/storage",
        json={"warmup_runs": 1, "repetitions": 3},
    )
    assert bench_res.status_code == 200
    bench_body = bench_res.json()
    assert len(bench_body["footprints"]) == 3
    assert len(bench_body["query_results"]) == 9
    assert len(bench_body["limitations"]) >= 3
