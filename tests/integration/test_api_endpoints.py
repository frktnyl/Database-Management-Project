"""Integration tests for FastAPI endpoints."""

from fastapi.testclient import TestClient


def test_health_and_empty_states(client: TestClient) -> None:
    res = client.get("/api/v1/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok", "database": "connected"}

    stats_res = client.get("/api/v1/customers/stats")
    assert stats_res.status_code == 200
    assert stats_res.json()["total_customers"] == 0


def test_ingestion_and_customer_pagination_api(
    client: TestClient, sample_telco_csv_bytes: bytes
) -> None:
    upload_res = client.post(
        "/api/v1/ingestion/csv",
        files={"file": ("telco.csv", sample_telco_csv_bytes, "text/csv")},
        data={"notes": "test batch"},
    )
    assert upload_res.status_code == 201
    assert upload_res.json()["inserted_count"] == 30

    list_res = client.get("/api/v1/customers?limit=10&offset=0")
    assert list_res.status_code == 200
    body = list_res.json()
    assert len(body["items"]) == 10
    assert body["pagination"]["total"] == 30


def test_error_handling_for_missing_resources(client: TestClient) -> None:
    res = client.post("/api/v1/models/9999/activate")
    assert res.status_code == 404
    assert res.json()["error_code"] == "model_not_found"

    res_run = client.get("/api/v1/predictions/runs/9999")
    assert res_run.status_code == 404
    assert res_run.json()["error_code"] == "prediction_run_not_found"
