"""SQL-based customer listing, KPIs, and churn analytics service."""

from sqlalchemy import Integer, case, cast, func, select
from sqlalchemy.orm import Session

from src.db.models import Customer
from src.schemas.customer import (
    CustomerAnalyticsResponse,
    CustomerStatsResponse,
    GroupedChurnStat,
)


def list_customers(
    db: Session,
    limit: int = 50,
    offset: int = 0,
    contract_type: str | None = None,
    internet_service: str | None = None,
    churn_label: bool | None = None,
) -> tuple[list[Customer], int]:
    """Return paginated customer records with optional SQL filters."""
    filters = []
    if contract_type is not None:
        filters.append(Customer.contract_type == contract_type)
    if internet_service is not None:
        filters.append(Customer.internet_service == internet_service)
    if churn_label is not None:
        filters.append(Customer.churn_label == churn_label)

    count_stmt = select(func.count()).select_from(Customer)
    data_stmt = select(Customer)
    if filters:
        count_stmt = count_stmt.where(*filters)
        data_stmt = data_stmt.where(*filters)

    total = db.scalar(count_stmt) or 0
    items = (
        db.execute(data_stmt.order_by(Customer.customer_id.asc()).limit(limit).offset(offset))
        .scalars()
        .all()
    )
    return list(items), total


def get_customer_stats(db: Session) -> CustomerStatsResponse:
    """Compute summary customer KPIs directly in PostgreSQL."""
    stmt = select(
        func.count(Customer.customer_id).label("total_customers"),
        func.count(Customer.churn_label).label("labeled_customers"),
        func.coalesce(
            func.sum(case((Customer.churn_label.is_(True), 1), else_=0)), 0
        ).label("churned_customers"),
        func.coalesce(
            func.sum(case((Customer.churn_label.is_(False), 1), else_=0)), 0
        ).label("retained_customers"),
        func.coalesce(func.avg(Customer.tenure_months), 0).label("avg_tenure_months"),
        func.coalesce(func.avg(Customer.monthly_charges), 0).label("avg_monthly_charges"),
        func.coalesce(func.avg(Customer.total_charges), 0).label("avg_total_charges"),
    )
    row = db.execute(stmt).one()

    labeled = int(row.labeled_customers or 0)
    churned = int(row.churned_customers or 0)
    retained = int(row.retained_customers or 0)
    churn_rate = round(churned / labeled, 4) if labeled > 0 else 0.0

    return CustomerStatsResponse(
        total_customers=int(row.total_customers or 0),
        labeled_customers=labeled,
        churned_customers=churned,
        retained_customers=retained,
        churn_rate=churn_rate,
        avg_tenure_months=round(float(row.avg_tenure_months), 2),
        avg_monthly_charges=round(float(row.avg_monthly_charges), 2),
        avg_total_charges=round(float(row.avg_total_charges), 2),
    )


def _query_grouped_churn(db: Session, group_expr) -> list[GroupedChurnStat]:
    """Execute a SQL GROUP BY churn breakdown for any column or SQL expression."""
    churn_sum = func.coalesce(
        func.sum(case((Customer.churn_label.is_(True), 1), else_=0)), 0
    )
    retained_sum = func.coalesce(
        func.sum(case((Customer.churn_label.is_(False), 1), else_=0)), 0
    )
    stmt = (
        select(
            group_expr.label("category"),
            func.count(Customer.customer_id).label("total_count"),
            churn_sum.label("churned_count"),
            retained_sum.label("retained_count"),
        )
        .where(Customer.churn_label.is_not(None))
        .group_by(group_expr)
        .order_by(churn_sum.desc())
    )
    rows = db.execute(stmt).all()
    results: list[GroupedChurnStat] = []
    for row in rows:
        total = int(row.total_count)
        churned = int(row.churned_count)
        retained = int(row.retained_count)
        results.append(
            GroupedChurnStat(
                category=str(row.category),
                total_count=total,
                churned_count=churned,
                retained_count=retained,
                churn_rate=round(churned / total, 4) if total > 0 else 0.0,
            )
        )
    return results


def get_customer_analytics(db: Session) -> CustomerAnalyticsResponse:
    """Return churn breakdowns across contract, internet, payment, tenure, and senior status."""
    tenure_bucket_expr = case(
        (Customer.tenure_months <= 12, "0-12 months"),
        (Customer.tenure_months <= 24, "13-24 months"),
        (Customer.tenure_months <= 48, "25-48 months"),
        else_="49+ months",
    )
    senior_expr = case(
        (Customer.senior_citizen.is_(True), "Senior"),
        else_="Non-Senior",
    )

    return CustomerAnalyticsResponse(
        by_contract_type=_query_grouped_churn(db, Customer.contract_type),
        by_internet_service=_query_grouped_churn(db, Customer.internet_service),
        by_payment_method=_query_grouped_churn(db, Customer.payment_method),
        by_tenure_bucket=_query_grouped_churn(db, tenure_bucket_expr),
        by_senior_citizen=_query_grouped_churn(db, senior_expr),
    )
