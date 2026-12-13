"""One-time Kaggle Telco Customer Churn CSV ingestion service."""

import hashlib
import io
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from src.db.models import Customer, DataIngestionBatch

REQUIRED_COLUMNS: tuple[str, ...] = (
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
)


class CsvValidationError(ValueError):
    """Raised when an uploaded CSV fails structural or value validation."""


def _parse_bool(value: Any, field_name: str, nullable: bool = False) -> bool | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        if nullable:
            return None
        raise CsvValidationError(f"Missing required boolean value in '{field_name}'.")

    text_val = str(value).strip().lower()
    if text_val == "" and nullable:
        return None
    if text_val in {"yes", "true", "1"}:
        return True
    if text_val in {"no", "false", "0"}:
        return False
    raise CsvValidationError(f"Invalid boolean value '{value}' in '{field_name}'.")


def _parse_decimal(value: Any, field_name: str, nullable: bool = False) -> Decimal | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        if nullable:
            return None
        raise CsvValidationError(f"Missing required decimal value in '{field_name}'.")

    text_val = str(value).strip()
    if text_val == "":
        if nullable:
            return None
        raise CsvValidationError(f"Blank required decimal value in '{field_name}'.")

    try:
        parsed = Decimal(text_val)
    except InvalidOperation as exc:
        raise CsvValidationError(
            f"Invalid numeric value '{value}' in '{field_name}'."
        ) from exc

    if parsed < 0:
        raise CsvValidationError(f"Negative value '{parsed}' is not allowed in '{field_name}'.")
    return parsed


def _parse_int(value: Any, field_name: str) -> int:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        raise CsvValidationError(f"Missing required integer value in '{field_name}'.")
    try:
        parsed = int(str(value).strip())
    except ValueError as exc:
        raise CsvValidationError(f"Invalid integer value '{value}' in '{field_name}'.") from exc
    if parsed < 0:
        raise CsvValidationError(f"Negative integer '{parsed}' not allowed in '{field_name}'.")
    return parsed


def _clean_str(value: Any, field_name: str) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        raise CsvValidationError(f"Missing required string value in '{field_name}'.")
    cleaned = str(value).strip()
    if not cleaned:
        raise CsvValidationError(f"Empty string value in '{field_name}'.")
    return cleaned


def parse_telco_csv_bytes(content: bytes) -> tuple[list[dict[str, Any]], str]:
    """Validate and transform raw Kaggle Telco CSV bytes into DB-ready dictionaries."""
    if not content:
        raise CsvValidationError("Uploaded CSV file is empty.")

    checksum = hashlib.sha256(content).hexdigest()
    try:
        df = pd.read_csv(io.BytesIO(content), dtype=str, keep_default_na=False)
    except Exception as exc:
        raise CsvValidationError(f"Failed to parse CSV: {exc}") from exc

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise CsvValidationError(f"Missing required CSV columns: {', '.join(missing_cols)}")

    if df.empty:
        raise CsvValidationError("CSV contains headers but zero data rows.")

    has_churn = "Churn" in df.columns
    records: list[dict[str, Any]] = []
    for row in df.to_dict(orient="records"):
        records.append(
            {
                "external_customer_id": _clean_str(row["customerID"], "customerID"),
                "gender": _clean_str(row["gender"], "gender"),
                "senior_citizen": _parse_bool(row["SeniorCitizen"], "SeniorCitizen"),
                "partner": _parse_bool(row["Partner"], "Partner"),
                "dependents": _parse_bool(row["Dependents"], "Dependents"),
                "tenure_months": _parse_int(row["tenure"], "tenure"),
                "phone_service": _parse_bool(row["PhoneService"], "PhoneService"),
                "multiple_lines": _clean_str(row["MultipleLines"], "MultipleLines"),
                "internet_service": _clean_str(row["InternetService"], "InternetService"),
                "online_security": _clean_str(row["OnlineSecurity"], "OnlineSecurity"),
                "online_backup": _clean_str(row["OnlineBackup"], "OnlineBackup"),
                "device_protection": _clean_str(row["DeviceProtection"], "DeviceProtection"),
                "tech_support": _clean_str(row["TechSupport"], "TechSupport"),
                "streaming_tv": _clean_str(row["StreamingTV"], "StreamingTV"),
                "streaming_movies": _clean_str(row["StreamingMovies"], "StreamingMovies"),
                "contract_type": _clean_str(row["Contract"], "Contract"),
                "paperless_billing": _parse_bool(row["PaperlessBilling"], "PaperlessBilling"),
                "payment_method": _clean_str(row["PaymentMethod"], "PaymentMethod"),
                "monthly_charges": _parse_decimal(row["MonthlyCharges"], "MonthlyCharges"),
                "total_charges": _parse_decimal(
                    row["TotalCharges"], "TotalCharges", nullable=True
                ),
                "churn_label": _parse_bool(row["Churn"], "Churn", nullable=True)
                if has_churn
                else None,
            }
        )

    return records, checksum


def ingest_csv_bytes(
    db: Session,
    content: bytes,
    filename: str,
    notes: str | None = None,
) -> DataIngestionBatch:
    """Ingest a Kaggle Telco CSV into PostgreSQL, skipping duplicate customer IDs."""
    records, checksum = parse_telco_csv_bytes(content)
    total_rows = len(records)

    batch = DataIngestionBatch(
        source_filename=filename,
        file_checksum=checksum,
        row_count=total_rows,
        inserted_count=0,
        skipped_count=0,
        status="completed",
        notes=notes,
    )
    db.add(batch)
    db.flush()

    inserted_total = 0
    chunk_size = 1000
    for idx in range(0, total_rows, chunk_size):
        chunk = [{**rec, "batch_id": batch.batch_id} for rec in records[idx : idx + chunk_size]]
        stmt = (
            pg_insert(Customer)
            .values(chunk)
            .on_conflict_do_nothing(index_elements=["external_customer_id"])
            .returning(Customer.customer_id)
        )
        inserted_ids = db.execute(stmt).scalars().all()
        inserted_total += len(inserted_ids)

    skipped_total = total_rows - inserted_total
    batch.inserted_count = inserted_total
    batch.skipped_count = skipped_total
    batch.status = "completed" if inserted_total > 0 else "partial"

    db.commit()
    db.refresh(batch)
    return batch


def ingest_csv_file(
    db: Session,
    file_path: Path,
    notes: str | None = None,
) -> DataIngestionBatch:
    """Convenience wrapper to ingest a local CSV file path into PostgreSQL."""
    if not file_path.exists():
        raise FileNotFoundError(f"CSV file not found: {file_path}")
    return ingest_csv_bytes(
        db=db,
        content=file_path.read_bytes(),
        filename=file_path.name,
        notes=notes,
    )


def list_ingestion_batches(
    db: Session,
    limit: int = 20,
    offset: int = 0,
) -> tuple[list[DataIngestionBatch], int]:
    """Return paginated ingestion batches ordered newest first."""
    total = db.scalar(select(func.count()).select_from(DataIngestionBatch)) or 0
    items = (
        db.execute(
            select(DataIngestionBatch)
            .order_by(DataIngestionBatch.ingested_at.desc(), DataIngestionBatch.batch_id.desc())
            .limit(limit)
            .offset(offset)
        )
        .scalars()
        .all()
    )
    return list(items), total
