"""Centralized exception-to-HTTP error handlers for FastAPI."""

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from src.services.benchmark_service import EmptyDatasetBenchmarkError
from src.services.ingestion_service import CsvValidationError
from src.services.ml_service import InsufficientTrainingDataError, ModelNotFoundError
from src.services.prediction_service import (
    ActiveModelNotFoundError,
    CustomerNotFoundError,
    PredictionRunNotFoundError,
)


def register_exception_handlers(app: FastAPI) -> None:
    """Register domain exception handlers on the FastAPI application."""

    @app.exception_handler(CsvValidationError)
    async def csv_validation_handler(_: Request, exc: CsvValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"detail": str(exc), "error_code": "csv_validation_error"},
        )

    @app.exception_handler(InsufficientTrainingDataError)
    async def insufficient_data_handler(
        _: Request, exc: InsufficientTrainingDataError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"detail": str(exc), "error_code": "insufficient_training_data"},
        )

    @app.exception_handler(EmptyDatasetBenchmarkError)
    async def empty_benchmark_handler(
        _: Request, exc: EmptyDatasetBenchmarkError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content={"detail": str(exc), "error_code": "empty_benchmark_dataset"},
        )

    @app.exception_handler(ModelNotFoundError)
    async def model_not_found_handler(_: Request, exc: ModelNotFoundError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"detail": str(exc), "error_code": "model_not_found"},
        )

    @app.exception_handler(ActiveModelNotFoundError)
    async def active_model_not_found_handler(
        _: Request, exc: ActiveModelNotFoundError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"detail": str(exc), "error_code": "active_model_not_found"},
        )

    @app.exception_handler(CustomerNotFoundError)
    async def customer_not_found_handler(
        _: Request, exc: CustomerNotFoundError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"detail": str(exc), "error_code": "customer_not_found"},
        )

    @app.exception_handler(PredictionRunNotFoundError)
    async def run_not_found_handler(
        _: Request, exc: PredictionRunNotFoundError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"detail": str(exc), "error_code": "prediction_run_not_found"},
        )
