"""FastAPI application entrypoint."""

from fastapi import FastAPI

from src.api.error_handlers import register_exception_handlers
from src.api.routes import (
    benchmarks,
    customers,
    health,
    ingestion,
    models,
    predictions,
)
from src.core.config import get_settings


def create_app() -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Customer Churn Prediction & Analytics Platform integrating PostgreSQL, "
            "Scikit-learn (Logistic Regression & Random Forest), and FastAPI."
        ),
        docs_url="/docs",
        redoc_url="/redoc",
    )

    register_exception_handlers(app)

    prefix = settings.api_v1_prefix
    app.include_router(health.router, prefix=prefix)
    app.include_router(ingestion.router, prefix=prefix)
    app.include_router(customers.router, prefix=prefix)
    app.include_router(models.router, prefix=prefix)
    app.include_router(predictions.router, prefix=prefix)
    app.include_router(benchmarks.router, prefix=prefix)

    return app


app = create_app()
