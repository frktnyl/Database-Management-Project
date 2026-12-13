"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized settings for API, database, ML pipeline, and dashboard."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "Customer Churn Prediction & Analytics Platform"
    app_version: str = "0.1.0"
    api_v1_prefix: str = "/api/v1"
    log_level: str = "INFO"

    # Database
    postgres_user: str = "churn_user"
    postgres_password: str = "churn_password"
    postgres_db: str = "churn_db"
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    database_url: str = "postgresql+psycopg://churn_user:churn_password@localhost:5432/churn_db"
    test_database_url: str = (
        "postgresql+psycopg://churn_user:churn_password@localhost:5432/churn_test"
    )

    # Paths & ML
    model_dir: Path = Path("./models")
    data_raw_dir: Path = Path("./data/raw")
    api_base_url: str = "http://localhost:8000/api/v1"
    random_state: int = 42


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
