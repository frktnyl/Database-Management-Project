"""SQLAlchemy ORM models for the Customer Churn Prediction & Analytics Platform."""

from datetime import datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.core.database import Base


class DataIngestionBatch(Base):
    """Audit log for initial CSV dataset ingestion batches."""

    __tablename__ = "data_ingestion_batches"
    __table_args__ = (
        CheckConstraint("row_count >= 0", name="ck_batches_row_count_nonneg"),
        CheckConstraint("inserted_count >= 0", name="ck_batches_inserted_nonneg"),
        CheckConstraint("skipped_count >= 0", name="ck_batches_skipped_nonneg"),
        CheckConstraint(
            "status IN ('completed', 'partial', 'failed')",
            name="ck_batches_status_valid",
        ),
    )

    batch_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    source_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    file_checksum: Mapped[str | None] = mapped_column(String(64), nullable=True)
    row_count: Mapped[int] = mapped_column(Integer, nullable=False)
    inserted_count: Mapped[int] = mapped_column(Integer, nullable=False)
    skipped_count: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    ingested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    notes: Mapped[str | None] = mapped_column(Text, nullable=True)

    customers: Mapped[list["Customer"]] = relationship(
        back_populates="batch", passive_deletes=True
    )
    models: Mapped[list["ModelRegistry"]] = relationship(back_populates="training_batch")


class Customer(Base):
    """Normalized customer records from the Kaggle Telco Customer Churn dataset."""

    __tablename__ = "customers"
    __table_args__ = (
        CheckConstraint("tenure_months >= 0", name="ck_customers_tenure_nonneg"),
        CheckConstraint("monthly_charges >= 0", name="ck_customers_monthly_charges_nonneg"),
        CheckConstraint(
            "total_charges IS NULL OR total_charges >= 0",
            name="ck_customers_total_charges_nonneg",
        ),
        Index("idx_customers_batch_id", "batch_id"),
        Index("idx_customers_churn_label", "churn_label"),
        Index("idx_customers_contract_type", "contract_type"),
        Index("idx_customers_tenure_monthly", "tenure_months", "monthly_charges"),
    )

    customer_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    external_customer_id: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    batch_id: Mapped[int] = mapped_column(
        ForeignKey("data_ingestion_batches.batch_id", ondelete="RESTRICT"), nullable=False
    )

    gender: Mapped[str] = mapped_column(String(16), nullable=False)
    senior_citizen: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="false")
    partner: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="false")
    dependents: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="false")
    tenure_months: Mapped[int] = mapped_column(Integer, nullable=False)
    phone_service: Mapped[bool] = mapped_column(Boolean, nullable=False)
    multiple_lines: Mapped[str] = mapped_column(String(32), nullable=False)
    internet_service: Mapped[str] = mapped_column(String(32), nullable=False)
    online_security: Mapped[str] = mapped_column(String(32), nullable=False)
    online_backup: Mapped[str] = mapped_column(String(32), nullable=False)
    device_protection: Mapped[str] = mapped_column(String(32), nullable=False)
    tech_support: Mapped[str] = mapped_column(String(32), nullable=False)
    streaming_tv: Mapped[str] = mapped_column(String(32), nullable=False)
    streaming_movies: Mapped[str] = mapped_column(String(32), nullable=False)
    contract_type: Mapped[str] = mapped_column(String(32), nullable=False)
    paperless_billing: Mapped[bool] = mapped_column(Boolean, nullable=False)
    payment_method: Mapped[str] = mapped_column(String(64), nullable=False)
    monthly_charges: Mapped[Decimal] = mapped_column(Numeric(10, 2), nullable=False)
    total_charges: Mapped[Decimal | None] = mapped_column(Numeric(10, 2), nullable=True)
    churn_label: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    batch: Mapped["DataIngestionBatch"] = relationship(back_populates="customers")
    predictions: Mapped[list["Prediction"]] = relationship(back_populates="customer")


class ModelRegistry(Base):
    """Tracks trained ML model versions, hyperparameters, features, and artifacts."""

    __tablename__ = "model_registry"
    __table_args__ = (
        CheckConstraint(
            "algorithm IN ('logistic_regression', 'random_forest')",
            name="ck_model_registry_algorithm_valid",
        ),
        CheckConstraint("train_sample_count > 0", name="ck_model_registry_train_count_pos"),
        CheckConstraint("test_sample_count > 0", name="ck_model_registry_test_count_pos"),
        UniqueConstraint("algorithm", "version", name="uq_model_registry_algo_version"),
        Index(
            "uq_model_registry_active",
            "is_active",
            unique=True,
            postgresql_where=text("is_active = TRUE"),
        ),
    )

    model_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_name: Mapped[str] = mapped_column(String(100), nullable=False)
    algorithm: Mapped[str] = mapped_column(String(50), nullable=False)
    version: Mapped[str] = mapped_column(String(32), nullable=False)
    training_batch_id: Mapped[int | None] = mapped_column(
        ForeignKey("data_ingestion_batches.batch_id", ondelete="SET NULL"), nullable=True
    )
    dataset_info: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    train_sample_count: Mapped[int] = mapped_column(Integer, nullable=False)
    test_sample_count: Mapped[int] = mapped_column(Integer, nullable=False)
    hyperparameters: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    feature_info: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    artifact_path: Mapped[str] = mapped_column(String(512), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="false")
    trained_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    training_batch: Mapped["DataIngestionBatch | None"] = relationship(back_populates="models")
    metrics: Mapped["ModelMetric | None"] = relationship(
        back_populates="model", uselist=False, cascade="all, delete-orphan"
    )
    prediction_runs: Mapped[list["PredictionRun"]] = relationship(back_populates="model")
    predictions: Mapped[list["Prediction"]] = relationship(back_populates="model")


class ModelMetric(Base):
    """Stores classification evaluation metrics and confusion matrix for each model."""

    __tablename__ = "model_metrics"
    __table_args__ = (
        CheckConstraint("accuracy BETWEEN 0 AND 1", name="ck_metrics_accuracy_range"),
        CheckConstraint("precision_score BETWEEN 0 AND 1", name="ck_metrics_precision_range"),
        CheckConstraint("recall_score BETWEEN 0 AND 1", name="ck_metrics_recall_range"),
        CheckConstraint("f1_score BETWEEN 0 AND 1", name="ck_metrics_f1_range"),
        CheckConstraint(
            "roc_auc IS NULL OR (roc_auc BETWEEN 0 AND 1)",
            name="ck_metrics_roc_auc_range",
        ),
    )

    metric_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_id: Mapped[int] = mapped_column(
        ForeignKey("model_registry.model_id", ondelete="CASCADE"), nullable=False, unique=True
    )
    accuracy: Mapped[Decimal] = mapped_column(Numeric(6, 4), nullable=False)
    precision_score: Mapped[Decimal] = mapped_column(Numeric(6, 4), nullable=False)
    recall_score: Mapped[Decimal] = mapped_column(Numeric(6, 4), nullable=False)
    f1_score: Mapped[Decimal] = mapped_column(Numeric(6, 4), nullable=False)
    roc_auc: Mapped[Decimal | None] = mapped_column(Numeric(6, 4), nullable=True)
    confusion_matrix: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    classification_report: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    evaluated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    model: Mapped["ModelRegistry"] = relationship(back_populates="metrics")


class PredictionRun(Base):
    """Groups single and batch prediction executions for auditing."""

    __tablename__ = "prediction_runs"
    __table_args__ = (
        CheckConstraint("run_type IN ('single', 'batch')", name="ck_runs_type_valid"),
        CheckConstraint(
            "decision_threshold BETWEEN 0 AND 1", name="ck_runs_threshold_range"
        ),
        CheckConstraint("total_records >= 0", name="ck_runs_total_nonneg"),
        CheckConstraint("churn_predicted_count >= 0", name="ck_runs_churn_count_nonneg"),
        CheckConstraint("status IN ('completed', 'failed')", name="ck_runs_status_valid"),
        Index("idx_prediction_runs_model_id", "model_id"),
        Index("idx_prediction_runs_executed_at", text("executed_at DESC")),
    )

    run_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_id: Mapped[int] = mapped_column(
        ForeignKey("model_registry.model_id", ondelete="RESTRICT"), nullable=False
    )
    run_type: Mapped[str] = mapped_column(String(16), nullable=False)
    decision_threshold: Mapped[Decimal] = mapped_column(
        Numeric(4, 3), nullable=False, server_default="0.500"
    )
    total_records: Mapped[int] = mapped_column(Integer, nullable=False)
    churn_predicted_count: Mapped[int] = mapped_column(Integer, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    executed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    model: Mapped["ModelRegistry"] = relationship(back_populates="prediction_runs")
    predictions: Mapped[list["Prediction"]] = relationship(
        back_populates="run", cascade="all, delete-orphan"
    )


class Prediction(Base):
    """Individual customer churn predictions persisted with feature snapshots."""

    __tablename__ = "predictions"
    __table_args__ = (
        CheckConstraint(
            "churn_probability BETWEEN 0 AND 1", name="ck_predictions_probability_range"
        ),
        CheckConstraint(
            "risk_segment IN ('low', 'medium', 'high')", name="ck_predictions_risk_valid"
        ),
        Index("idx_predictions_run_id", "run_id"),
        Index("idx_predictions_customer_id", "customer_id"),
        Index("idx_predictions_predicted_at", text("predicted_at DESC")),
    )

    prediction_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[int] = mapped_column(
        ForeignKey("prediction_runs.run_id", ondelete="CASCADE"), nullable=False
    )
    customer_id: Mapped[int | None] = mapped_column(
        ForeignKey("customers.customer_id", ondelete="SET NULL"), nullable=True
    )
    model_id: Mapped[int] = mapped_column(
        ForeignKey("model_registry.model_id", ondelete="RESTRICT"), nullable=False
    )
    input_snapshot: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    predicted_churn: Mapped[bool] = mapped_column(Boolean, nullable=False)
    churn_probability: Mapped[Decimal] = mapped_column(Numeric(5, 4), nullable=False)
    risk_segment: Mapped[str] = mapped_column(String(16), nullable=False)
    predicted_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    run: Mapped["PredictionRun"] = relationship(back_populates="predictions")
    customer: Mapped["Customer | None"] = relationship(back_populates="predictions")
    model: Mapped["ModelRegistry"] = relationship(back_populates="predictions")


class CustomerJsonbRaw(Base):
    """Unindexed JSONB customer storage table for relational vs. JSONB benchmarking."""

    __tablename__ = "customers_jsonb_raw"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    external_customer_id: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )


class CustomerJsonbGin(Base):
    """GIN-indexed JSONB customer storage table for relational vs. JSONB benchmarking."""

    __tablename__ = "customers_jsonb_gin"
    __table_args__ = (
        Index("idx_customers_jsonb_gin", "payload", postgresql_using="gin"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    external_customer_id: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
