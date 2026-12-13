"""Pydantic schemas for customer records, KPIs, and churn analytics."""

from datetime import datetime
from decimal import Decimal

from pydantic import BaseModel, ConfigDict

from src.schemas.common import PaginationMeta


class CustomerOut(BaseModel):
    """Serialized customer record from PostgreSQL."""

    model_config = ConfigDict(from_attributes=True)

    customer_id: int
    external_customer_id: str
    batch_id: int
    gender: str
    senior_citizen: bool
    partner: bool
    dependents: bool
    tenure_months: int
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
    monthly_charges: Decimal
    total_charges: Decimal | None
    churn_label: bool | None
    created_at: datetime


class CustomerListResponse(BaseModel):
    """Paginated customer listing."""

    items: list[CustomerOut]
    pagination: PaginationMeta


class CustomerStatsResponse(BaseModel):
    """High-level customer KPIs computed via SQL."""

    total_customers: int
    labeled_customers: int
    churned_customers: int
    retained_customers: int
    churn_rate: float
    avg_tenure_months: float
    avg_monthly_charges: float
    avg_total_charges: float


class GroupedChurnStat(BaseModel):
    """Churn breakdown for a single category value."""

    category: str
    total_count: int
    churned_count: int
    retained_count: int
    churn_rate: float


class CustomerAnalyticsResponse(BaseModel):
    """Grouped churn analytics across key customer dimensions."""

    by_contract_type: list[GroupedChurnStat]
    by_internet_service: list[GroupedChurnStat]
    by_payment_method: list[GroupedChurnStat]
    by_tenure_bucket: list[GroupedChurnStat]
    by_senior_citizen: list[GroupedChurnStat]
