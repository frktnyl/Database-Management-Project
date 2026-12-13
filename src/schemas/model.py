"""Pydantic schemas for ML model training, registry, and evaluation metrics."""

from datetime import datetime
from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.schemas.common import PaginationMeta


class TrainModelsRequest(BaseModel):
    """Request payload to train one or both churn classification algorithms."""

    algorithms: list[Literal["logistic_regression", "random_forest"]] = Field(
        default=["logistic_regression", "random_forest"],
        min_length=1,
    )
    test_size: float = Field(default=0.2, gt=0.05, lt=0.5)
    activate_best: bool = Field(default=True)


class ModelMetricOut(BaseModel):
    """Evaluation metrics persisted for a trained model."""

    model_config = ConfigDict(from_attributes=True)

    metric_id: int
    model_id: int
    accuracy: Decimal
    precision_score: Decimal
    recall_score: Decimal
    f1_score: Decimal
    roc_auc: Decimal | None
    confusion_matrix: dict[str, int]
    classification_report: dict[str, Any]
    evaluated_at: datetime


class ModelRegistryOut(BaseModel):
    """Registered model metadata and its evaluation metrics."""

    model_config = ConfigDict(from_attributes=True)

    model_id: int
    model_name: str
    algorithm: str
    version: str
    training_batch_id: int | None
    dataset_info: dict[str, Any]
    train_sample_count: int
    test_sample_count: int
    hyperparameters: dict[str, Any]
    feature_info: dict[str, Any]
    artifact_path: str
    is_active: bool
    trained_at: datetime
    metrics: ModelMetricOut | None = None


class ModelListResponse(BaseModel):
    """Paginated list of registered models."""

    items: list[ModelRegistryOut]
    pagination: PaginationMeta


class ModelCompareResponse(BaseModel):
    """Side-by-side comparison of registered models and metrics."""

    models: list[ModelRegistryOut]
    recommended_model_id: int | None
    comparison_criterion: str = "f1_score"


class TrainModelsResponse(BaseModel):
    """Response returned after training and persisting models."""

    trained_models: list[ModelRegistryOut]
    class_distribution: dict[str, int]
    imbalance_ratio: float
