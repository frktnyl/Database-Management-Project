"""Single, batch, and historical churn prediction endpoints."""

from fastapi import APIRouter, Depends, Query, status
from pydantic import BaseModel
from sqlalchemy.orm import Session

from src.api.deps import get_db
from src.schemas.common import PaginationMeta
from src.schemas.prediction import (
    BatchPredictionRequest,
    PredictionOut,
    PredictionRunDetailResponse,
    PredictionRunListResponse,
    PredictionRunOut,
    SinglePredictionRequest,
)
from src.services.prediction_service import (
    get_prediction_run_detail,
    list_prediction_runs,
    predict_batch,
    predict_single,
)

router = APIRouter(prefix="/predictions", tags=["Predictions"])


class SinglePredictionResponse(BaseModel):
    """Response for a single customer churn prediction."""

    run: PredictionRunOut
    prediction: PredictionOut


@router.post(
    "/single",
    response_model=SinglePredictionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Predict churn for a single customer",
)
def run_single_prediction(
    payload: SinglePredictionRequest,
    db: Session = Depends(get_db),
) -> SinglePredictionResponse:
    """Score a single customer (by ID or feature payload) and persist to PostgreSQL."""
    run, prediction = predict_single(db=db, request=payload)
    return SinglePredictionResponse(
        run=PredictionRunOut.model_validate(run),
        prediction=PredictionOut.model_validate(prediction),
    )


@router.post(
    "/batch",
    response_model=PredictionRunDetailResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Run batch churn predictions from PostgreSQL customers",
)
def run_batch_prediction(
    payload: BatchPredictionRequest,
    db: Session = Depends(get_db),
) -> PredictionRunDetailResponse:
    """Score SQL-filtered customers in batch and persist all predictions."""
    run, predictions = predict_batch(db=db, request=payload)
    total = len(predictions)
    return PredictionRunDetailResponse(
        run=PredictionRunOut.model_validate(run),
        predictions=[PredictionOut.model_validate(p) for p in predictions],
        pagination=PaginationMeta(total=total, limit=total or 1, offset=0),
    )


@router.get(
    "/runs",
    response_model=PredictionRunListResponse,
    summary="List prediction run history",
)
def get_prediction_runs(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> PredictionRunListResponse:
    """Return paginated prediction run summaries."""
    items, total = list_prediction_runs(db=db, limit=limit, offset=offset)
    return PredictionRunListResponse(
        items=[PredictionRunOut.model_validate(r) for r in items],
        pagination=PaginationMeta(total=total, limit=limit, offset=offset),
    )


@router.get(
    "/runs/{run_id}",
    response_model=PredictionRunDetailResponse,
    summary="Get predictions for a specific run",
)
def get_run_predictions(
    run_id: int,
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> PredictionRunDetailResponse:
    """Return a prediction run and its paginated individual predictions."""
    run, predictions, total = get_prediction_run_detail(
        db=db, run_id=run_id, limit=limit, offset=offset
    )
    return PredictionRunDetailResponse(
        run=PredictionRunOut.model_validate(run),
        predictions=[PredictionOut.model_validate(p) for p in predictions],
        pagination=PaginationMeta(total=total, limit=limit, offset=offset),
    )
