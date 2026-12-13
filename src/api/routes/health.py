"""Health check endpoint."""

from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.orm import Session

from src.api.deps import get_db

router = APIRouter(prefix="/health", tags=["Health"])


@router.get("", summary="Check API and PostgreSQL connectivity")
def health_check(db: Session = Depends(get_db)) -> dict[str, str]:
    """Verify the API and PostgreSQL database are reachable."""
    db.execute(text("SELECT 1"))
    return {"status": "ok", "database": "connected"}
