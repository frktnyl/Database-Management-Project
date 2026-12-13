"""Initial PostgreSQL schema for churn platform.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-15 00:40:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0001_initial_schema"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "data_ingestion_batches",
        sa.Column("batch_id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("source_filename", sa.String(length=255), nullable=False),
        sa.Column("file_checksum", sa.String(length=64), nullable=True),
        sa.Column("row_count", sa.Integer(), nullable=False),
        sa.Column("inserted_count", sa.Integer(), nullable=False),
        sa.Column("skipped_count", sa.Integer(), server_default="0", nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column(
            "ingested_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("notes", sa.Text(), nullable=True),
        sa.CheckConstraint("row_count >= 0", name="ck_batches_row_count_nonneg"),
        sa.CheckConstraint("inserted_count >= 0", name="ck_batches_inserted_nonneg"),
        sa.CheckConstraint("skipped_count >= 0", name="ck_batches_skipped_nonneg"),
        sa.CheckConstraint(
            "status IN ('completed', 'partial', 'failed')", name="ck_batches_status_valid"
        ),
        sa.PrimaryKeyConstraint("batch_id"),
    )

    op.create_table(
        "customers",
        sa.Column("customer_id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("external_customer_id", sa.String(length=64), nullable=False),
        sa.Column("batch_id", sa.Integer(), nullable=False),
        sa.Column("gender", sa.String(length=16), nullable=False),
        sa.Column("senior_citizen", sa.Boolean(), server_default="false", nullable=False),
        sa.Column("partner", sa.Boolean(), server_default="false", nullable=False),
        sa.Column("dependents", sa.Boolean(), server_default="false", nullable=False),
        sa.Column("tenure_months", sa.Integer(), nullable=False),
        sa.Column("phone_service", sa.Boolean(), nullable=False),
        sa.Column("multiple_lines", sa.String(length=32), nullable=False),
        sa.Column("internet_service", sa.String(length=32), nullable=False),
        sa.Column("online_security", sa.String(length=32), nullable=False),
        sa.Column("online_backup", sa.String(length=32), nullable=False),
        sa.Column("device_protection", sa.String(length=32), nullable=False),
        sa.Column("tech_support", sa.String(length=32), nullable=False),
        sa.Column("streaming_tv", sa.String(length=32), nullable=False),
        sa.Column("streaming_movies", sa.String(length=32), nullable=False),
        sa.Column("contract_type", sa.String(length=32), nullable=False),
        sa.Column("paperless_billing", sa.Boolean(), nullable=False),
        sa.Column("payment_method", sa.String(length=64), nullable=False),
        sa.Column("monthly_charges", sa.Numeric(precision=10, scale=2), nullable=False),
        sa.Column("total_charges", sa.Numeric(precision=10, scale=2), nullable=True),
        sa.Column("churn_label", sa.Boolean(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint("tenure_months >= 0", name="ck_customers_tenure_nonneg"),
        sa.CheckConstraint("monthly_charges >= 0", name="ck_customers_monthly_charges_nonneg"),
        sa.CheckConstraint(
            "total_charges IS NULL OR total_charges >= 0",
            name="ck_customers_total_charges_nonneg",
        ),
        sa.ForeignKeyConstraint(
            ["batch_id"], ["data_ingestion_batches.batch_id"], ondelete="RESTRICT"
        ),
        sa.PrimaryKeyConstraint("customer_id"),
        sa.UniqueConstraint("external_customer_id"),
    )
    op.create_index("idx_customers_batch_id", "customers", ["batch_id"], unique=False)
    op.create_index("idx_customers_churn_label", "customers", ["churn_label"], unique=False)
    op.create_index("idx_customers_contract_type", "customers", ["contract_type"], unique=False)
    op.create_index(
        "idx_customers_tenure_monthly",
        "customers",
        ["tenure_months", "monthly_charges"],
        unique=False,
    )

    op.create_table(
        "model_registry",
        sa.Column("model_id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("model_name", sa.String(length=100), nullable=False),
        sa.Column("algorithm", sa.String(length=50), nullable=False),
        sa.Column("version", sa.String(length=32), nullable=False),
        sa.Column("training_batch_id", sa.Integer(), nullable=True),
        sa.Column("dataset_info", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("train_sample_count", sa.Integer(), nullable=False),
        sa.Column("test_sample_count", sa.Integer(), nullable=False),
        sa.Column(
            "hyperparameters",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column("feature_info", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("artifact_path", sa.String(length=512), nullable=False),
        sa.Column("is_active", sa.Boolean(), server_default="false", nullable=False),
        sa.Column(
            "trained_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "algorithm IN ('logistic_regression', 'random_forest')",
            name="ck_model_registry_algorithm_valid",
        ),
        sa.CheckConstraint("train_sample_count > 0", name="ck_model_registry_train_count_pos"),
        sa.CheckConstraint("test_sample_count > 0", name="ck_model_registry_test_count_pos"),
        sa.ForeignKeyConstraint(
            ["training_batch_id"],
            ["data_ingestion_batches.batch_id"],
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("model_id"),
        sa.UniqueConstraint("algorithm", "version", name="uq_model_registry_algo_version"),
    )
    op.create_index(
        "uq_model_registry_active",
        "model_registry",
        ["is_active"],
        unique=True,
        postgresql_where=sa.text("is_active = TRUE"),
    )

    op.create_table(
        "model_metrics",
        sa.Column("metric_id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("model_id", sa.Integer(), nullable=False),
        sa.Column("accuracy", sa.Numeric(precision=6, scale=4), nullable=False),
        sa.Column("precision_score", sa.Numeric(precision=6, scale=4), nullable=False),
        sa.Column("recall_score", sa.Numeric(precision=6, scale=4), nullable=False),
        sa.Column("f1_score", sa.Numeric(precision=6, scale=4), nullable=False),
        sa.Column("roc_auc", sa.Numeric(precision=6, scale=4), nullable=True),
        sa.Column("confusion_matrix", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column(
            "classification_report", postgresql.JSONB(astext_type=sa.Text()), nullable=False
        ),
        sa.Column(
            "evaluated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint("accuracy BETWEEN 0 AND 1", name="ck_metrics_accuracy_range"),
        sa.CheckConstraint("precision_score BETWEEN 0 AND 1", name="ck_metrics_precision_range"),
        sa.CheckConstraint("recall_score BETWEEN 0 AND 1", name="ck_metrics_recall_range"),
        sa.CheckConstraint("f1_score BETWEEN 0 AND 1", name="ck_metrics_f1_range"),
        sa.CheckConstraint(
            "roc_auc IS NULL OR (roc_auc BETWEEN 0 AND 1)",
            name="ck_metrics_roc_auc_range",
        ),
        sa.ForeignKeyConstraint(["model_id"], ["model_registry.model_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("metric_id"),
        sa.UniqueConstraint("model_id"),
    )

    op.create_table(
        "prediction_runs",
        sa.Column("run_id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("model_id", sa.Integer(), nullable=False),
        sa.Column("run_type", sa.String(length=16), nullable=False),
        sa.Column(
            "decision_threshold",
            sa.Numeric(precision=4, scale=3),
            server_default="0.500",
            nullable=False,
        ),
        sa.Column("total_records", sa.Integer(), nullable=False),
        sa.Column("churn_predicted_count", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column(
            "executed_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint("run_type IN ('single', 'batch')", name="ck_runs_type_valid"),
        sa.CheckConstraint(
            "decision_threshold BETWEEN 0 AND 1", name="ck_runs_threshold_range"
        ),
        sa.CheckConstraint("total_records >= 0", name="ck_runs_total_nonneg"),
        sa.CheckConstraint("churn_predicted_count >= 0", name="ck_runs_churn_count_nonneg"),
        sa.CheckConstraint("status IN ('completed', 'failed')", name="ck_runs_status_valid"),
        sa.ForeignKeyConstraint(["model_id"], ["model_registry.model_id"], ondelete="RESTRICT"),
        sa.PrimaryKeyConstraint("run_id"),
    )
    op.create_index("idx_prediction_runs_model_id", "prediction_runs", ["model_id"], unique=False)
    op.create_index(
        "idx_prediction_runs_executed_at",
        "prediction_runs",
        [sa.text("executed_at DESC")],
        unique=False,
    )

    op.create_table(
        "predictions",
        sa.Column("prediction_id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("run_id", sa.Integer(), nullable=False),
        sa.Column("customer_id", sa.Integer(), nullable=True),
        sa.Column("model_id", sa.Integer(), nullable=False),
        sa.Column("input_snapshot", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("predicted_churn", sa.Boolean(), nullable=False),
        sa.Column("churn_probability", sa.Numeric(precision=5, scale=4), nullable=False),
        sa.Column("risk_segment", sa.String(length=16), nullable=False),
        sa.Column(
            "predicted_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "churn_probability BETWEEN 0 AND 1", name="ck_predictions_probability_range"
        ),
        sa.CheckConstraint(
            "risk_segment IN ('low', 'medium', 'high')", name="ck_predictions_risk_valid"
        ),
        sa.ForeignKeyConstraint(["customer_id"], ["customers.customer_id"], ondelete="SET NULL"),
        sa.ForeignKeyConstraint(["model_id"], ["model_registry.model_id"], ondelete="RESTRICT"),
        sa.ForeignKeyConstraint(["run_id"], ["prediction_runs.run_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("prediction_id"),
    )
    op.create_index("idx_predictions_run_id", "predictions", ["run_id"], unique=False)
    op.create_index("idx_predictions_customer_id", "predictions", ["customer_id"], unique=False)
    op.create_index(
        "idx_predictions_predicted_at",
        "predictions",
        [sa.text("predicted_at DESC")],
        unique=False,
    )

    op.create_table(
        "customers_jsonb_raw",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("external_customer_id", sa.String(length=64), nullable=False),
        sa.Column("payload", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("external_customer_id"),
    )

    op.create_table(
        "customers_jsonb_gin",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("external_customer_id", sa.String(length=64), nullable=False),
        sa.Column("payload", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("external_customer_id"),
    )
    op.create_index(
        "idx_customers_jsonb_gin",
        "customers_jsonb_gin",
        ["payload"],
        unique=False,
        postgresql_using="gin",
    )


def downgrade() -> None:
    op.drop_index("idx_customers_jsonb_gin", table_name="customers_jsonb_gin", postgresql_using="gin")
    op.drop_table("customers_jsonb_gin")
    op.drop_table("customers_jsonb_raw")
    op.drop_index("idx_predictions_predicted_at", table_name="predictions")
    op.drop_index("idx_predictions_customer_id", table_name="predictions")
    op.drop_index("idx_predictions_run_id", table_name="predictions")
    op.drop_table("predictions")
    op.drop_index("idx_prediction_runs_executed_at", table_name="prediction_runs")
    op.drop_index("idx_prediction_runs_model_id", table_name="prediction_runs")
    op.drop_table("prediction_runs")
    op.drop_table("model_metrics")
    op.drop_index(
        "uq_model_registry_active",
        table_name="model_registry",
        postgresql_where=sa.text("is_active = TRUE"),
    )
    op.drop_table("model_registry")
    op.drop_index("idx_customers_tenure_monthly", table_name="customers")
    op.drop_index("idx_customers_contract_type", table_name="customers")
    op.drop_index("idx_customers_churn_label", table_name="customers")
    op.drop_index("idx_customers_batch_id", table_name="customers")
    op.drop_table("customers")
    op.drop_table("data_ingestion_batches")
