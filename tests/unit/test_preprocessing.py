"""Unit tests for CSV cleaning, ML preprocessing, metrics, and risk segmentation."""

import numpy as np
import pandas as pd
import pytest

from src.services.ingestion_service import CsvValidationError, parse_telco_csv_bytes
from src.services.ml_service import (
    ALL_FEATURES,
    build_preprocessor,
    compute_classification_metrics,
    prepare_feature_dataframe,
)
from src.services.prediction_service import classify_risk_segment


def test_parse_telco_csv_coerces_blank_total_charges(sample_telco_csv_bytes: bytes) -> None:
    records, checksum = parse_telco_csv_bytes(sample_telco_csv_bytes)
    assert len(records) == 30
    assert len(checksum) == 64
    assert records[0]["external_customer_id"] == "CUST-0001"
    assert records[0]["total_charges"] is None
    assert records[1]["total_charges"] is not None


def test_parse_telco_csv_rejects_missing_columns() -> None:
    bad_csv = b"customerID,gender\nCUST-1,Male\n"
    with pytest.raises(CsvValidationError, match="Missing required CSV columns"):
        parse_telco_csv_bytes(bad_csv)


def test_preprocessor_handles_missing_and_unseen_categories() -> None:
    df_train = pd.DataFrame(
        [
            {
                "gender": "Female",
                "senior_citizen": False,
                "partner": True,
                "dependents": False,
                "tenure_months": 12,
                "phone_service": True,
                "multiple_lines": "No",
                "internet_service": "DSL",
                "online_security": "Yes",
                "online_backup": "No",
                "device_protection": "No",
                "tech_support": "Yes",
                "streaming_tv": "No",
                "streaming_movies": "No",
                "contract_type": "One year",
                "paperless_billing": True,
                "payment_method": "Mailed check",
                "monthly_charges": 55.0,
                "total_charges": np.nan,
            },
            {
                "gender": "Male",
                "senior_citizen": True,
                "partner": False,
                "dependents": False,
                "tenure_months": 2,
                "phone_service": True,
                "multiple_lines": "Yes",
                "internet_service": "Fiber optic",
                "online_security": "No",
                "online_backup": "No",
                "device_protection": "No",
                "tech_support": "No",
                "streaming_tv": "Yes",
                "streaming_movies": "Yes",
                "contract_type": "Month-to-month",
                "paperless_billing": True,
                "payment_method": "Electronic check",
                "monthly_charges": 89.5,
                "total_charges": 179.0,
            },
        ]
    )
    preprocessor = build_preprocessor()
    X_train = prepare_feature_dataframe(df_train)
    assert list(X_train.columns) == ALL_FEATURES

    transformed_train = preprocessor.fit_transform(X_train)
    assert not np.isnan(transformed_train).any()

    df_unseen = df_train.iloc[[0]].copy()
    df_unseen["payment_method"] = "Crypto wallet"
    transformed_test = preprocessor.transform(prepare_feature_dataframe(df_unseen))
    assert transformed_test.shape[1] == transformed_train.shape[1]


def test_classify_risk_segment_boundaries() -> None:
    assert classify_risk_segment(0.10) == "low"
    assert classify_risk_segment(0.3499) == "low"
    assert classify_risk_segment(0.35) == "medium"
    assert classify_risk_segment(0.6499) == "medium"
    assert classify_risk_segment(0.65) == "high"
    assert classify_risk_segment(0.99) == "high"


def test_compute_classification_metrics_structure() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])
    y_prob = np.array([0.1, 0.6, 0.8, 0.9])

    metrics = compute_classification_metrics(y_true, y_pred, y_prob)
    assert metrics["confusion_matrix"] == {"tn": 1, "fp": 1, "fn": 0, "tp": 2}
    assert float(metrics["accuracy"]) == pytest.approx(0.75)
    assert float(metrics["recall_score"]) == pytest.approx(1.0)
    assert "weighted avg" in metrics["classification_report"]
