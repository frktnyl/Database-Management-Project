"""CSV ingestion endpoints."""

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile, status
from sqlalchemy.orm import Session

from src.api.deps import get_db
from src.schemas.common import PaginationMeta
from src.schemas.ingestion import IngestionBatchListResponse, IngestionBatchOut
from src.services.ingestion_service import ingest_csv_bytes, list_ingestion_batches

router = APIRouter(prefix="/ingestion", tags=["Ingestion"])


@router.post(
    "/csv",
    response_model=IngestionBatchOut,
    status_code=status.HTTP_201_CREATED,
    summary="Ingest Kaggle Telco Customer Churn CSV into PostgreSQL",
)
async def upload_csv(
    file: UploadFile = File(...),
    notes: str | None = Form(default=None),
    db: Session = Depends(get_db),
) -> IngestionBatchOut:
    """Parse and validate an initial CSV file and persist customers in PostgreSQL."""
    content = await file.read()
    batch = ingest_csv_bytes(
        db=db,
        content=content,
        filename=file.filename or "uploaded.csv",
        notes=notes,
    )
    return IngestionBatchOut.model_validate(batch)


@router.get(
    "/batches",
    response_model=IngestionBatchListResponse,
    summary="List CSV ingestion batches",
)
def get_batches(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> IngestionBatchListResponse:
    """Return paginated ingestion batch history."""
    items, total = list_ingestion_batches(db=db, limit=limit, offset=offset)
    return IngestionBatchListResponse(
        items=[IngestionBatchOut.model_validate(item) for item in items],
        pagination=PaginationMeta(total=total, limit=limit, offset=offset),
    )
