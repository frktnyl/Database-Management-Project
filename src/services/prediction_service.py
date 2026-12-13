"""Single and batch churn prediction service backed by PostgreSQL."""

from decimal import Decimal
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from src.db.models import Customer, ModelRegistry, Prediction, PredictionRun
from src.schemas.prediction import BatchPredictionRequest, SinglePredictionRequest
from src.services.ml_service import prepare_feature_dataframe


class ActiveModelNotFoundError(LookupError):
    """Raised when no active or requested model is available."""


class CustomerNotFoundError(LookupError):
    """Raised when a requested customer_id does not exist."""


class PredictionRunNotFoundError(LookupError):
    """Raised when a requested run_id does not exist."""


def classify_risk_segment(probability: float) -> str:
    """Map churn probability to low, medium, or high risk segment."""
    if probability < 0.35:
        return "low"
    if probability < 0.65:
        return "medium"
    return "high"


def _resolve_model_and_pipeline(
    db: Session,
    model_id: int | None,
) -> tuple[ModelRegistry, Any]:
    if model_id is not None:
        model_row = db.execute(
            select(ModelRegistry).where(ModelRegistry.model_id == model_id)
        ).scalar_one_or_none()
        if model_row is None:
            raise ActiveModelNotFoundError(f"Model ID {model_id} not found.")
    else:
        model_row = db.execute(
            select(ModelRegistry).where(ModelRegistry.is_active.is_(True))
        ).scalar_one_or_none()
        if model_row is None:
            raise ActiveModelNotFoundError(
                "No active model found in model_registry. Train or activate a model first."
            )

    artifact = Path(model_row.artifact_path)
    if not artifact.exists():
        raise FileNotFoundError(f"Model artifact not found at: {artifact}")

    pipeline = joblib.load(artifact)
    return model_row, pipeline


def _customer_to_feature_dict(customer: Customer) -> dict[str, Any]:
    return {
        "gender": customer.gender,
        "senior_citizen": customer.senior_citizen,
        "partner": customer.partner,
        "dependents": customer.dependents,
        "tenure_months": customer.tenure_months,
        "phone_service": customer.phone_service,
        "multiple_lines": customer.multiple_lines,
        "internet_service": customer.internet_service,
        "online_security": customer.online_security,
        "online_backup": customer.online_backup,
        "device_protection": customer.device_protection,
        "tech_support": customer.tech_support,
        "streaming_tv": customer.streaming_tv,
        "streaming_movies": customer.streaming_movies,
        "contract_type": customer.contract_type,
        "paperless_billing": customer.paperless_billing,
        "payment_method": customer.payment_method,
        "monthly_charges": float(customer.monthly_charges),
        "total_charges": float(customer.total_charges)
        if customer.total_charges is not None
        else None,
    }


def predict_single(
    db: Session,
    request: SinglePredictionRequest,
) -> tuple[PredictionRun, Prediction]:
    """Run churn prediction for a single customer and persist run + prediction."""
    model_row, pipeline = _resolve_model_and_pipeline(db, request.model_id)

    customer_id: int | None = None
    if request.customer_id is not None:
        customer = db.execute(
            select(Customer).where(Customer.customer_id == request.customer_id)
        ).scalar_one_or_none()
        if customer is None:
            raise CustomerNotFoundError(f"Customer ID {request.customer_id} not found.")
        customer_id = customer.customer_id
        snapshot = _customer_to_feature_dict(customer)
    else:
        assert request.features is not None
        snapshot = request.features.model_dump()

    df_input = prepare_feature_dataframe(
        pd.DataFrame(
            [
                {
                    **snapshot,
                    "total_charges": snapshot["total_charges"]
                    if snapshot["total_charges"] is not None
                    else np.nan,
                }
            ]
        )
    )
    prob = float(pipeline.predict_proba(df_input)[0, 1])
    predicted_churn = prob >= request.decision_threshold
    risk_segment = classify_risk_segment(prob)

    run = PredictionRun(
        model_id=model_row.model_id,
        run_type="single",
        decision_threshold=Decimal(f"{request.decision_threshold:.3f}"),
        total_records=1,
        churn_predicted_count=1 if predicted_churn else 0,
        status="completed",
    )
    db.add(run)
    db.flush()

    prediction = Prediction(
        run_id=run.run_id,
        customer_id=customer_id,
        model_id=model_row.model_id,
        input_snapshot=snapshot,
        predicted_churn=predicted_churn,
        churn_probability=Decimal(f"{prob:.4f}"),
        risk_segment=risk_segment,
    )
    db.add(prediction)
    db.commit()
    db.refresh(run)
    db.refresh(prediction)
    return run, prediction


def predict_batch(
    db: Session,
    request: BatchPredictionRequest,
) -> tuple[PredictionRun, list[Prediction]]:
    """Query customers from PostgreSQL, score in batch, and persist all predictions."""
    model_row, pipeline = _resolve_model_and_pipeline(db, request.model_id)

    stmt = select(Customer).order_by(Customer.customer_id.asc()).limit(request.limit)
    if request.contract_type is not None:
        stmt = stmt.where(Customer.contract_type == request.contract_type)
    if request.internet_service is not None:
        stmt = stmt.where(Customer.internet_service == request.internet_service)
    if request.only_unlabeled:
        stmt = stmt.where(Customer.churn_label.is_(None))

    customers = db.execute(stmt).scalars().all()
    if not customers:
        raise CustomerNotFoundError("No customers matched the specified batch filter criteria.")

    snapshots = [_customer_to_feature_dict(c) for c in customers]
    df_rows = [
        {**s, "total_charges": s["total_charges"] if s["total_charges"] is not None else np.nan}
        for s in snapshots
    ]
    df_input = prepare_feature_dataframe(pd.DataFrame(df_rows))
    probs = pipeline.predict_proba(df_input)[:, 1]

    churn_count = int((probs >= request.decision_threshold).sum())
    run = PredictionRun(
        model_id=model_row.model_id,
        run_type="batch",
        decision_threshold=Decimal(f"{request.decision_threshold:.3f}"),
        total_records=len(customers),
        churn_predicted_count=churn_count,
        status="completed",
    )
    db.add(run)
    db.flush()

    predictions: list[Prediction] = []
    for customer, snapshot, prob in zip(customers, snapshots, probs, strict=True):
        prob_val = float(prob)
        pred_row = Prediction(
            run_id=run.run_id,
            customer_id=customer.customer_id,
            model_id=model_row.model_id,
            input_snapshot=snapshot,
            predicted_churn=prob_val >= request.decision_threshold,
            churn_probability=Decimal(f"{prob_val:.4f}"),
            risk_segment=classify_risk_segment(prob_val),
        )
        db.add(pred_row)
        predictions.append(pred_row)

    db.commit()
    db.refresh(run)
    for pred in predictions:
        db.refresh(pred)

    return run, predictions


def list_prediction_runs(
    db: Session,
    limit: int = 20,
    offset: int = 0,
) -> tuple[list[PredictionRun], int]:
    """Return paginated prediction runs ordered newest first."""
    total = db.scalar(select(func.count()).select_from(PredictionRun)) or 0
    items = (
        db.execute(
            select(PredictionRun)
            .order_by(PredictionRun.executed_at.desc(), PredictionRun.run_id.desc())
            .limit(limit)
            .offset(offset)
        )
        .scalars()
        .all()
    )
    return list(items), total


def get_prediction_run_detail(
    db: Session,
    run_id: int,
    limit: int = 100,
    offset: int = 0,
) -> tuple[PredictionRun, list[Prediction], int]:
    """Return a prediction run and its paginated individual predictions."""
    run = db.execute(
        select(PredictionRun).where(PredictionRun.run_id == run_id)
    ).scalar_one_or_none()
    if run is None:
        raise PredictionRunNotFoundError(f"Prediction run ID {run_id} not found.")

    total = (
        db.scalar(
            select(func.count()).select_from(Prediction).where(Prediction.run_id == run_id)
        )
        or 0
    )
    items = (
        db.execute(
            select(Prediction)
            .where(Prediction.run_id == run_id)
            .order_by(Prediction.prediction_id.asc())
            .limit(limit)
            .offset(offset)
        )
        .scalars()
        .all()
    )
    return run, list(items), total
