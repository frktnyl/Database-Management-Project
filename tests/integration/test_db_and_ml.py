"""Integration tests for PostgreSQL ingestion, analytics, and ML registry."""

from pathlib import Path

import pytest
from sqlalchemy.orm import Session

from src.core.config import get_settings
from src.services.analytics_service import get_customer_analytics, get_customer_stats
from src.services.ingestion_service import ingest_csv_bytes
from src.services.ml_service import activate_model, train_and_register_models


def test_ingestion_skips_duplicate_customers(
    db_session: Session, sample_telco_csv_bytes: bytes
) -> None:
    batch1 = ingest_csv_bytes(db_session, sample_telco_csv_bytes, "telco.csv")
    assert batch1.row_count == 30
    assert batch1.inserted_count == 30
    assert batch1.skipped_count == 0
    assert batch1.status == "completed"

    batch2 = ingest_csv_bytes(db_session, sample_telco_csv_bytes, "telco.csv")
    assert batch2.row_count == 30
    assert batch2.inserted_count == 0
    assert batch2.skipped_count == 30
    assert batch2.status == "partial"


def test_analytics_queries_match_ingested_data(
    db_session: Session, sample_telco_csv_bytes: bytes
) -> None:
    ingest_csv_bytes(db_session, sample_telco_csv_bytes, "telco.csv")
    stats = get_customer_stats(db_session)
    assert stats.total_customers == 30
    assert stats.churned_customers == 10
    assert stats.retained_customers == 20
    assert stats.churn_rate == pytest.approx(10 / 30, abs=1e-4)

    analytics = get_customer_analytics(db_session)
    assert len(analytics.by_contract_type) >= 2
    assert len(analytics.by_internet_service) >= 2


def test_ml_training_persists_registry_metrics_and_artifacts(
    db_session: Session,
    sample_telco_csv_bytes: bytes,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = get_settings()
    monkeypatch.setattr(settings, "model_dir", tmp_path / "models")

    ingest_csv_bytes(db_session, sample_telco_csv_bytes, "telco.csv")
    trained, class_dist, imbalance_ratio = train_and_register_models(
        db=db_session,
        algorithms=["logistic_regression", "random_forest"],
        test_size=0.2,
        activate_best=True,
    )
    assert len(trained) == 2
    assert class_dist == {"churn_no": 20, "churn_yes": 10}
    assert imbalance_ratio == 2.0
    assert sum(1 for m in trained if m.is_active) == 1

    for m in trained:
        assert Path(m.artifact_path).exists()
        assert m.metrics is not None
        assert 0.0 <= float(m.metrics.f1_score) <= 1.0

    other = next(m for m in trained if not m.is_active)
    activated = activate_model(db_session, other.model_id)
    assert activated.is_active is True
