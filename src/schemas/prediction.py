"""Pydantic schemas for single and batch churn predictions."""

from datetime import datetime
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.schemas.common import PaginationMeta


class CustomerFeaturesInput(BaseModel):
    """Feature payload for ad-hoc single customer churn prediction."""

    gender: str
    senior_citizen: bool = False
    partner: bool = False
    dependents: bool = False
    tenure_months: int = Field(ge=0)
    phone_service: bool
    multiple_lines: str
    internet_service: str
    online_security: str
    online_backup: str
    device_protection: str
    tech_support: str
    streaming_tv: str
    streaming_movies: str
    contract_type: str
    paperless_billing: bool
    payment_method: str
    monthly_charges: float = Field(ge=0)
    total_charges: float | None = Field(default=None, ge=0)


class SinglePredictionRequest(BaseModel):
    """Request to predict churn for an existing customer ID or custom feature payload."""

    customer_id: int | None = Field(default=None, ge=1)
    features: CustomerFeaturesInput | None = None
    model_id: int | None = Field(default=None, ge=1)
    decision_threshold: float = Field(default=0.5, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def check_customer_or_features(self) -> "SinglePredictionRequest":
        if self.customer_id is None and self.features is None:
            raise ValueError("Provide either 'customer_id' or 'features'.")
        if self.customer_id is not None and self.features is not None:
            raise ValueError("Provide only one of 'customer_id' or 'features', not both.")
        return self


class BatchPredictionRequest(BaseModel):
    """Request to run batch predictions on SQL-filtered customers from PostgreSQL."""

    model_id: int | None = Field(default=None, ge=1)
    decision_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    contract_type: str | None = None
    internet_service: str | None = None
    only_unlabeled: bool = False
    limit: int = Field(default=500, ge=1, le=10000)


class PredictionOut(BaseModel):
    """Persisted individual prediction record."""

    model_config = ConfigDict(from_attributes=True)

    prediction_id: int
    run_id: int
    customer_id: int | None
    model_id: int
    input_snapshot: dict[str, Any]
    predicted_churn: bool
    churn_probability: Decimal
    risk_segment: str
    predicted_at: datetime


class PredictionRunOut(BaseModel):
    """Persisted prediction run summary."""

    model_config = ConfigDict(from_attributes=True)

    run_id: int
    model_id: int
    run_type: str
    decision_threshold: Decimal
    total_records: int
    churn_predicted_count: int
    status: str
    executed_at: datetime


class PredictionRunListResponse(BaseModel):
    """Paginated list of prediction runs."""

    items: list[PredictionRunOut]
    pagination: PaginationMeta


class PredictionRunDetailResponse(BaseModel):
    """Run summary paired with paginated individual predictions."""

    run: PredictionRunOut
    predictions: list[PredictionOut]
    pagination: PaginationMeta

