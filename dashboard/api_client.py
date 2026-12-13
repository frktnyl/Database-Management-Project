"""HTTP client wrapper for communicating strictly with the FastAPI backend."""

import os
from typing import Any

import httpx


class ApiClientError(RuntimeError):
    """Raised when the FastAPI backend returns an error or is unreachable."""


class ChurnApiClient:
    """Thin HTTP client for all FastAPI endpoints."""

    def __init__(self, base_url: str | None = None, timeout: float = 120.0) -> None:
        self.base_url = (
            base_url or os.getenv("API_BASE_URL", "http://localhost:8000/api/v1")
        ).rstrip("/")
        self.timeout = timeout

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        url = f"{self.base_url}{path}"
        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.request(method, url, **kwargs)
        except httpx.HTTPError as exc:
            raise ApiClientError(f"Failed to reach FastAPI at {url}: {exc}") from exc

        if response.status_code >= 400:
            try:
                detail = response.json().get("detail", response.text)
            except Exception:
                detail = response.text
            raise ApiClientError(f"API error ({response.status_code}): {detail}")

        return response.json()

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    def upload_csv(self, file_bytes: bytes, filename: str, notes: str | None = None) -> dict[str, Any]:
        files = {"file": (filename, file_bytes, "text/csv")}
        data = {"notes": notes} if notes else {}
        return self._request("POST", "/ingestion/csv", files=files, data=data)

    def list_batches(self, limit: int = 20, offset: int = 0) -> dict[str, Any]:
        return self._request("GET", "/ingestion/batches", params={"limit": limit, "offset": offset})

    def list_customers(
        self,
        limit: int = 50,
        offset: int = 0,
        contract_type: str | None = None,
        internet_service: str | None = None,
        churn_label: bool | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        if contract_type:
            params["contract_type"] = contract_type
        if internet_service:
            params["internet_service"] = internet_service
        if churn_label is not None:
            params["churn_label"] = churn_label
        return self._request("GET", "/customers", params=params)

    def get_customer_stats(self) -> dict[str, Any]:
        return self._request("GET", "/customers/stats")

    def get_customer_analytics(self) -> dict[str, Any]:
        return self._request("GET", "/customers/analytics")

    def train_models(
        self,
        algorithms: list[str],
        test_size: float = 0.2,
        activate_best: bool = True,
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/models/train",
            json={
                "algorithms": algorithms,
                "test_size": test_size,
                "activate_best": activate_best,
            },
        )

    def list_models(self, limit: int = 20, offset: int = 0) -> dict[str, Any]:
        return self._request("GET", "/models", params={"limit": limit, "offset": offset})

    def compare_models(self) -> dict[str, Any]:
        return self._request("GET", "/models/compare")

    def activate_model(self, model_id: int) -> dict[str, Any]:
        return self._request("POST", f"/models/{model_id}/activate")

    def predict_single(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/predictions/single", json=payload)

    def predict_batch(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/predictions/batch", json=payload)

    def list_prediction_runs(self, limit: int = 20, offset: int = 0) -> dict[str, Any]:
        return self._request("GET", "/predictions/runs", params={"limit": limit, "offset": offset})

    def get_prediction_run_detail(
        self, run_id: int, limit: int = 100, offset: int = 0
    ) -> dict[str, Any]:
        return self._request(
            "GET",
            f"/predictions/runs/{run_id}",
            params={"limit": limit, "offset": offset},
        )

    def run_storage_benchmark(self, warmup_runs: int = 3, repetitions: int = 20) -> dict[str, Any]:
        return self._request(
            "POST",
            "/benchmarks/storage",
            json={"warmup_runs": warmup_runs, "repetitions": repetitions},
        )
