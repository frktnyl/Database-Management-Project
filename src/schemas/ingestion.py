"""Pydantic schemas for CSV ingestion batches."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict

from src.schemas.common import PaginationMeta


class IngestionBatchOut(BaseModel):
    """Serialized representation of a data ingestion batch."""

    model_config = ConfigDict(from_attributes=True)

    batch_id: int
    source_filename: str
    file_checksum: str | None
    row_count: int
    inserted_count: int
    skipped_count: int
    status: str
    ingested_at: datetime
    notes: str | None


class IngestionBatchListResponse(BaseModel):
    """Paginated list of ingestion batches."""

    items: list[IngestionBatchOut]
    pagination: PaginationMeta
