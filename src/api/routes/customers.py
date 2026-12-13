"""Customer listing, KPI, and churn analytics endpoints."""

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from src.api.deps import get_db
from src.schemas.common import PaginationMeta
from src.schemas.customer import (
    CustomerAnalyticsResponse,
    CustomerListResponse,
    CustomerOut,
    CustomerStatsResponse,
)
from src.services.analytics_service import (
    get_customer_analytics,
    get_customer_stats,
    list_customers,
)

router = APIRouter(prefix="/customers", tags=["Customers"])


@router.get("", response_model=CustomerListResponse, summary="List customers from PostgreSQL")
def get_customers(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    contract_type: str | None = Query(default=None),
    internet_service: str | None = Query(default=None),
    churn_label: bool | None = Query(default=None),
    db: Session = Depends(get_db),
) -> CustomerListResponse:
    """Return paginated customer records with optional filters."""
    items, total = list_customers(
        db=db,
        limit=limit,
        offset=offset,
        contract_type=contract_type,
        internet_service=internet_service,
        churn_label=churn_label,
    )
    return CustomerListResponse(
        items=[CustomerOut.model_validate(c) for c in items],
        pagination=PaginationMeta(total=total, limit=limit, offset=offset),
    )


@router.get("/stats", response_model=CustomerStatsResponse, summary="Get customer KPIs")
def get_stats(db: Session = Depends(get_db)) -> CustomerStatsResponse:
    """Return overall customer statistics computed via SQL."""
    return get_customer_stats(db)


@router.get(
    "/analytics",
    response_model=CustomerAnalyticsResponse,
    summary="Get grouped churn analytics",
)
def get_analytics(db: Session = Depends(get_db)) -> CustomerAnalyticsResponse:
    """Return grouped churn distributions across key dimensions."""
    return get_customer_analytics(db)
