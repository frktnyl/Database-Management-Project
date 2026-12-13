"""Pytest fixtures for isolated PostgreSQL testing and FastAPI TestClient."""

from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from src.api.deps import get_db
from src.api.main import app
from src.core.config import get_settings
from src.core.database import Base
from src.db import models  # noqa: F401 - ensure all tables are registered


@pytest.fixture(scope="session")
def test_engine():
    """Create a SQLAlchemy engine pointing to the isolated test PostgreSQL database."""
    settings = get_settings()
    engine = create_engine(settings.test_database_url, pool_pre_ping=True, future=True)
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    yield engine
    Base.metadata.drop_all(bind=engine)
    engine.dispose()


@pytest.fixture()
def db_session(test_engine) -> Generator[Session, None, None]:
    """Provide a clean PostgreSQL session with all tables truncated before each test."""
    TestingSessionLocal = sessionmaker(
        bind=test_engine,
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
        class_=Session,
    )
    with test_engine.begin() as conn:
        conn.execute(
            text(
                "TRUNCATE TABLE predictions, prediction_runs, model_metrics, "
                "model_registry, customers, data_ingestion_batches, "
                "customers_jsonb_raw, customers_jsonb_gin RESTART IDENTITY CASCADE"
            )
        )

    session = TestingSessionLocal()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture()
def client(db_session: Session, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Generator[TestClient, None, None]:
    """FastAPI TestClient wired to the isolated test DB and temporary model directory."""
    settings = get_settings()
    monkeypatch.setattr(settings, "model_dir", tmp_path / "models")

    def _override_get_db() -> Generator[Session, None, None]:
        yield db_session

    app.dependency_overrides[get_db] = _override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


@pytest.fixture()
def sample_telco_csv_bytes() -> bytes:
    """Return 30 realistic Kaggle Telco Customer Churn CSV rows (including blank TotalCharges)."""
    header = (
        "customerID,gender,SeniorCitizen,Partner,Dependents,tenure,PhoneService,"
        "MultipleLines,InternetService,OnlineSecurity,OnlineBackup,DeviceProtection,"
        "TechSupport,StreamingTV,StreamingMovies,Contract,PaperlessBilling,"
        "PaymentMethod,MonthlyCharges,TotalCharges,Churn\n"
    )
    rows = []
    for i in range(1, 31):
        churn = "Yes" if i % 3 == 0 else "No"
        contract = "Month-to-month" if churn == "Yes" else ("One year" if i % 2 == 0 else "Two year")
        internet = "Fiber optic" if churn == "Yes" else "DSL"
        tenure = 0 if i == 1 else i * 2
        total_charges = " " if i == 1 else f"{tenure * (50 + i):.2f}"
        monthly_charges = f"{50 + i:.2f}"
        rows.append(
            f"CUST-{i:04d},{'Female' if i % 2 == 0 else 'Male'},{i % 2},"
            f"{'Yes' if i % 2 == 0 else 'No'},{'No' if i % 3 == 0 else 'Yes'},"
            f"{tenure},Yes,No,{internet},No,Yes,No,No,Yes,No,{contract},Yes,"
            f"Electronic check,{monthly_charges},{total_charges},{churn}\n"
        )
    return (header + "".join(rows)).encode("utf-8")
