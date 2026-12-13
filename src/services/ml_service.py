"""Leakage-free ML preprocessing, training, evaluation, and registry service."""

from decimal import Decimal
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session, joinedload

from src.core.config import get_settings
from src.db.models import Customer, ModelMetric, ModelRegistry

NUMERICAL_FEATURES: list[str] = ["tenure_months", "monthly_charges", "total_charges"]
CATEGORICAL_FEATURES: list[str] = [
    "gender",
    "senior_citizen",
    "partner",
    "dependents",
    "phone_service",
    "multiple_lines",
    "internet_service",
    "online_security",
    "online_backup",
    "device_protection",
    "tech_support",
    "streaming_tv",
    "streaming_movies",
    "contract_type",
    "paperless_billing",
    "payment_method",
]
ALL_FEATURES: list[str] = NUMERICAL_FEATURES + CATEGORICAL_FEATURES


class InsufficientTrainingDataError(ValueError):
    """Raised when PostgreSQL does not contain enough labeled rows for training."""


class ModelNotFoundError(LookupError):
    """Raised when a requested model_id does not exist in model_registry."""


def build_preprocessor() -> ColumnTransformer:
    """Build a leakage-free preprocessing ColumnTransformer."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERICAL_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def prepare_feature_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column types for Scikit-learn preprocessing."""
    prepared = df[ALL_FEATURES].copy()
    for col in NUMERICAL_FEATURES:
        prepared[col] = pd.to_numeric(prepared[col], errors="coerce")
    for col in CATEGORICAL_FEATURES:
        prepared[col] = prepared[col].astype(str)
    return prepared


def load_labeled_customers_from_db(db: Session) -> tuple[pd.DataFrame, int | None]:
    """Retrieve labeled customer records directly from PostgreSQL via SQLAlchemy."""
    stmt = (
        select(Customer)
        .where(Customer.churn_label.is_not(None))
        .order_by(Customer.customer_id.asc())
    )
    rows = db.execute(stmt).scalars().all()
    if len(rows) < 20:
        raise InsufficientTrainingDataError(
            f"At least 20 labeled customer rows are required for training; found {len(rows)}."
        )

    records = [
        {
            "batch_id": row.batch_id,
            "gender": row.gender,
            "senior_citizen": row.senior_citizen,
            "partner": row.partner,
            "dependents": row.dependents,
            "tenure_months": row.tenure_months,
            "phone_service": row.phone_service,
            "multiple_lines": row.multiple_lines,
            "internet_service": row.internet_service,
            "online_security": row.online_security,
            "online_backup": row.online_backup,
            "device_protection": row.device_protection,
            "tech_support": row.tech_support,
            "streaming_tv": row.streaming_tv,
            "streaming_movies": row.streaming_movies,
            "contract_type": row.contract_type,
            "paperless_billing": row.paperless_billing,
            "payment_method": row.payment_method,
            "monthly_charges": float(row.monthly_charges),
            "total_charges": float(row.total_charges) if row.total_charges is not None else np.nan,
            "churn_label": int(bool(row.churn_label)),
        }
        for row in rows
    ]
    df = pd.DataFrame(records)
    latest_batch_id = int(df["batch_id"].max()) if not df.empty else None
    return df, latest_batch_id


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None,
) -> dict[str, Any]:
    """Compute standard binary classification metrics, confusion matrix, and report."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    roc_auc = (
        float(roc_auc_score(y_true, y_prob))
        if y_prob is not None and len(np.unique(y_true)) > 1
        else None
    )
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)

    return {
        "accuracy": Decimal(f"{accuracy_score(y_true, y_pred):.4f}"),
        "precision_score": Decimal(f"{precision_score(y_true, y_pred, zero_division=0):.4f}"),
        "recall_score": Decimal(f"{recall_score(y_true, y_pred, zero_division=0):.4f}"),
        "f1_score": Decimal(f"{f1_score(y_true, y_pred, zero_division=0):.4f}"),
        "roc_auc": Decimal(f"{roc_auc:.4f}") if roc_auc is not None else None,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "classification_report": report,
    }


def _build_estimator(algorithm: str, random_state: int) -> tuple[str, Any, dict[str, Any]]:
    if algorithm == "logistic_regression":
        params = {"max_iter": 1000, "class_weight": "balanced", "random_state": random_state}
        return "Logistic Regression", LogisticRegression(**params), params
    if algorithm == "random_forest":
        params = {
            "n_estimators": 200,
            "class_weight": "balanced",
            "random_state": random_state,
            "n_jobs": -1,
        }
        return "Random Forest Classifier", RandomForestClassifier(**params), params
    raise ValueError(f"Unsupported algorithm: {algorithm}")


def _next_version(db: Session, algorithm: str) -> str:
    count = (
        db.scalar(
            select(func.count())
            .select_from(ModelRegistry)
            .where(ModelRegistry.algorithm == algorithm)
        )
        or 0
    )
    return f"v{count + 1}"


def activate_model(db: Session, model_id: int) -> ModelRegistry:
    """Set the specified model as active, deactivating any previously active model."""
    target = db.execute(
        select(ModelRegistry)
        .options(joinedload(ModelRegistry.metrics))
        .where(ModelRegistry.model_id == model_id)
    ).scalar_one_or_none()
    if target is None:
        raise ModelNotFoundError(f"Model ID {model_id} not found.")

    db.execute(update(ModelRegistry).values(is_active=False))
    db.flush()
    target.is_active = True
    db.commit()
    db.refresh(target)
    return target


def train_and_register_models(
    db: Session,
    algorithms: list[str],
    test_size: float = 0.2,
    activate_best: bool = True,
) -> tuple[list[ModelRegistry], dict[str, int], float]:
    """Train requested models from PostgreSQL data, evaluate, and persist registry + metrics."""
    settings = get_settings()
    settings.model_dir.mkdir(parents=True, exist_ok=True)

    df, latest_batch_id = load_labeled_customers_from_db(db)
    y = df["churn_label"].to_numpy()
    X = prepare_feature_dataframe(df)

    pos_count = int((y == 1).sum())
    neg_count = int((y == 0).sum())
    if pos_count < 2 or neg_count < 2:
        raise InsufficientTrainingDataError(
            "Both churn classes must have at least 2 samples for stratified splitting."
        )

    class_distribution = {"churn_no": neg_count, "churn_yes": pos_count}
    imbalance_ratio = round(neg_count / pos_count, 4)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=settings.random_state,
    )

    dataset_info = {
        "total_labeled_rows": len(df),
        "test_size": test_size,
        "random_state": settings.random_state,
        "class_distribution": class_distribution,
        "imbalance_ratio": imbalance_ratio,
    }
    feature_info = {
        "numerical_features": NUMERICAL_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "total_input_features": len(ALL_FEATURES),
    }

    registered_models: list[ModelRegistry] = []
    for algo in dict.fromkeys(algorithms):
        model_name, estimator, hyperparams = _build_estimator(algo, settings.random_state)
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("classifier", estimator),
            ]
        )
        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)
        y_prob = (
            pipeline.predict_proba(X_test)[:, 1]
            if hasattr(pipeline, "predict_proba")
            else None
        )
        metrics_data = compute_classification_metrics(y_test, y_pred, y_prob)

        version = _next_version(db, algo)
        artifact_path = Path(settings.model_dir) / f"{algo}_{version}.joblib"
        joblib.dump(pipeline, artifact_path)

        registry_row = ModelRegistry(
            model_name=model_name,
            algorithm=algo,
            version=version,
            training_batch_id=latest_batch_id,
            dataset_info=dataset_info,
            train_sample_count=len(X_train),
            test_sample_count=len(X_test),
            hyperparameters=hyperparams,
            feature_info=feature_info,
            artifact_path=str(artifact_path),
            is_active=False,
        )
        db.add(registry_row)
        db.flush()

        metric_row = ModelMetric(
            model_id=registry_row.model_id,
            **metrics_data,
        )
        db.add(metric_row)
        db.flush()
        registered_models.append(registry_row)

    db.commit()

    if activate_best and registered_models:
        best_model = max(
            registered_models,
            key=lambda m: float(m.metrics.f1_score) if m.metrics else 0.0,
        )
        activate_model(db, best_model.model_id)

    for m in registered_models:
        db.refresh(m)

    return registered_models, class_distribution, imbalance_ratio


def list_models(
    db: Session,
    limit: int = 20,
    offset: int = 0,
) -> tuple[list[ModelRegistry], int]:
    """Return paginated registered models with metrics."""
    total = db.scalar(select(func.count()).select_from(ModelRegistry)) or 0
    items = (
        db.execute(
            select(ModelRegistry)
            .options(joinedload(ModelRegistry.metrics))
            .order_by(ModelRegistry.trained_at.desc(), ModelRegistry.model_id.desc())
            .limit(limit)
            .offset(offset)
        )
        .scalars()
        .unique()
        .all()
    )
    return list(items), total


def compare_models(db: Session) -> tuple[list[ModelRegistry], int | None]:
    """Return all registered models ordered by F1-score descending."""
    models = (
        db.execute(
            select(ModelRegistry)
            .options(joinedload(ModelRegistry.metrics))
            .join(ModelMetric, ModelRegistry.model_id == ModelMetric.model_id)
            .order_by(ModelMetric.f1_score.desc(), ModelRegistry.trained_at.desc())
        )
        .scalars()
        .unique()
        .all()
    )
    recommended_id = models[0].model_id if models else None
    return list(models), recommended_id
