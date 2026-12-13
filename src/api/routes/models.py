"""ML model training, registry listing, comparison, and activation endpoints."""

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.orm import Session

from src.api.deps import get_db
from src.schemas.common import PaginationMeta
from src.schemas.model import (
    ModelCompareResponse,
    ModelListResponse,
    ModelRegistryOut,
    TrainModelsRequest,
    TrainModelsResponse,
)
from src.services.ml_service import (
    activate_model,
    compare_models,
    list_models,
    train_and_register_models,
)

router = APIRouter(prefix="/models", tags=["Models"])


@router.post(
    "/train",
    response_model=TrainModelsResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Train Logistic Regression and/or Random Forest from PostgreSQL",
)
def train_models(
    payload: TrainModelsRequest,
    db: Session = Depends(get_db),
) -> TrainModelsResponse:
    """Train requested models on PostgreSQL customer data and persist metrics."""
    trained, class_dist, imbalance_ratio = train_and_register_models(
        db=db,
        algorithms=payload.algorithms,
        test_size=payload.test_size,
        activate_best=payload.activate_best,
    )
    return TrainModelsResponse(
        trained_models=[ModelRegistryOut.model_validate(m) for m in trained],
        class_distribution=class_dist,
        imbalance_ratio=imbalance_ratio,
    )


@router.get("", response_model=ModelListResponse, summary="List registered models")
def get_models(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> ModelListResponse:
    """Return paginated list of registered models and their metrics."""
    items, total = list_models(db=db, limit=limit, offset=offset)
    return ModelListResponse(
        items=[ModelRegistryOut.model_validate(m) for m in items],
        pagination=PaginationMeta(total=total, limit=limit, offset=offset),
    )


@router.get(
    "/compare",
    response_model=ModelCompareResponse,
    summary="Compare trained models side by side",
)
def get_model_comparison(db: Session = Depends(get_db)) -> ModelCompareResponse:
    """Return all evaluated models ranked by F1-score descending."""
    models, recommended_id = compare_models(db)
    return ModelCompareResponse(
        models=[ModelRegistryOut.model_validate(m) for m in models],
        recommended_model_id=recommended_id,
    )


@router.post(
    "/{model_id}/activate",
    response_model=ModelRegistryOut,
    summary="Activate a registered model version",
)
def set_active_model(model_id: int, db: Session = Depends(get_db)) -> ModelRegistryOut:
    """Promote the specified model_id as the active prediction model."""
    model = activate_model(db=db, model_id=model_id)
    return ModelRegistryOut.model_validate(model)
