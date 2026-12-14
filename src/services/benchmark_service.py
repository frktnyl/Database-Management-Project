"""3-way PostgreSQL storage benchmark: Normalized Relational vs. Unindexed JSONB vs. GIN-Indexed JSONB."""

import statistics
import time
from typing import Any

from sqlalchemy import func, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from src.db.models import Customer, CustomerJsonbGin, CustomerJsonbRaw
from src.schemas.benchmark import (
    BenchmarkResponse,
    QueryBenchmarkOut,
    TableFootprintOut,
)


class EmptyDatasetBenchmarkError(ValueError):
    """Raised when customers table has no rows to benchmark."""


def _customer_to_jsonb_payload(c: Customer) -> dict[str, Any]:
    return {
        "external_customer_id": c.external_customer_id,
        "gender": c.gender,
        "senior_citizen": c.senior_citizen,
        "partner": c.partner,
        "dependents": c.dependents,
        "tenure_months": c.tenure_months,
        "phone_service": c.phone_service,
        "multiple_lines": c.multiple_lines,
        "internet_service": c.internet_service,
        "online_security": c.online_security,
        "online_backup": c.online_backup,
        "device_protection": c.device_protection,
        "tech_support": c.tech_support,
        "streaming_tv": c.streaming_tv,
        "streaming_movies": c.streaming_movies,
        "contract_type": c.contract_type,
        "paperless_billing": c.paperless_billing,
        "payment_method": c.payment_method,
        "monthly_charges": float(c.monthly_charges),
        "total_charges": float(c.total_charges) if c.total_charges is not None else None,
        "churn_label": c.churn_label,
    }


def sync_jsonb_benchmark_tables(db: Session) -> tuple[int, str]:
    """Ensure customers_jsonb_raw and customers_jsonb_gin contain identical records to customers."""
    customers = db.execute(select(Customer).order_by(Customer.customer_id.asc())).scalars().all()
    if not customers:
        raise EmptyDatasetBenchmarkError(
            "Cannot run storage benchmark: 'customers' table is empty. Ingest CSV data first."
        )

    rel_count = len(customers)
    raw_count = db.scalar(select(func.count()).select_from(CustomerJsonbRaw)) or 0
    gin_count = db.scalar(select(func.count()).select_from(CustomerJsonbGin)) or 0

    if raw_count != rel_count or gin_count != rel_count:
        records = [
            {
                "external_customer_id": c.external_customer_id,
                "payload": _customer_to_jsonb_payload(c),
            }
            for c in customers
        ]
        chunk_size = 1000
        for model_cls in (CustomerJsonbRaw, CustomerJsonbGin):
            for idx in range(0, len(records), chunk_size):
                stmt = (
                    pg_insert(model_cls)
                    .values(records[idx : idx + chunk_size])
                    .on_conflict_do_nothing(index_elements=["external_customer_id"])
                )
                db.execute(stmt)
        db.commit()

    sample_external_id = customers[len(customers) // 2].external_customer_id
    return rel_count, sample_external_id


def _measure_footprint(
    db: Session,
    storage_mode: str,
    table_name: str,
    row_count: int,
) -> TableFootprintOut:
    row = db.execute(
        text(
            """
            SELECT
                pg_total_relation_size(:tbl) AS total_bytes,
                pg_relation_size(:tbl) AS heap_bytes,
                pg_indexes_size(:tbl) AS index_bytes
            """
        ),
        {"tbl": table_name},
    ).one()
    total_bytes = int(row.total_bytes)
    return TableFootprintOut(
        storage_mode=storage_mode,
        table_name=table_name,
        row_count=row_count,
        total_bytes=total_bytes,
        heap_bytes=int(row.heap_bytes),
        index_bytes=int(row.index_bytes),
        total_mb=round(total_bytes / (1024 * 1024), 4),
    )


def _time_query(
    db: Session,
    sql: str,
    params: dict[str, Any],
    warmup_runs: int,
    repetitions: int,
) -> tuple[list[float], dict[str, Any]]:
    stmt = text(sql)
    for _ in range(warmup_runs):
        db.execute(stmt, params).fetchall()

    timings_ms: list[float] = []
    for _ in range(repetitions):
        start = time.perf_counter()
        db.execute(stmt, params).fetchall()
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        timings_ms.append(elapsed_ms)

    explain_rows = db.execute(
        text(f"EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) {sql}"), params
    ).scalar_one()
    explain_plan = explain_rows[0] if isinstance(explain_rows, list) and explain_rows else {}
    return timings_ms, explain_plan


def run_storage_benchmark(
    db: Session,
    warmup_runs: int = 3,
    repetitions: int = 20,
) -> BenchmarkResponse:
    """Run the 3-way Relational vs. Unindexed JSONB vs. GIN-Indexed JSONB benchmark."""
    row_count, sample_ext_id = sync_jsonb_benchmark_tables(db)

    # Refresh planner statistics so EXPLAIN ANALYZE reflects current data
    db.execute(text("ANALYZE customers"))
    db.execute(text("ANALYZE customers_jsonb_raw"))
    db.execute(text("ANALYZE customers_jsonb_gin"))
    db.commit()

    footprints = [
        _measure_footprint(db, "relational", "customers", row_count),
        _measure_footprint(db, "jsonb_raw", "customers_jsonb_raw", row_count),
        _measure_footprint(db, "jsonb_gin", "customers_jsonb_gin", row_count),
    ]

    queries: list[tuple[str, str, dict[str, tuple[str, dict[str, Any]]]]] = [
        (
            "Q1_point_lookup",
            "Point lookup by external_customer_id (relational = vs JSONB @> containment)",
            {
                "relational": (
                    "SELECT customer_id, external_customer_id, contract_type, monthly_charges "
                    "FROM customers WHERE external_customer_id = :ext_id",
                    {"ext_id": sample_ext_id},
                ),
                "jsonb_raw": (
                    "SELECT id, external_customer_id, payload->>'contract_type', "
                    "(payload->>'monthly_charges')::numeric "
                    "FROM customers_jsonb_raw "
                    "WHERE payload @> jsonb_build_object('external_customer_id', CAST(:ext_id AS text))",
                    {"ext_id": sample_ext_id},
                ),
                "jsonb_gin": (
                    "SELECT id, external_customer_id, payload->>'contract_type', "
                    "(payload->>'monthly_charges')::numeric "
                    "FROM customers_jsonb_gin "
                    "WHERE payload @> jsonb_build_object('external_customer_id', CAST(:ext_id AS text))",
                    {"ext_id": sample_ext_id},
                ),
            },
        ),
        (
            "Q2_multi_predicate_filter",
            "Filter Month-to-month contracts with tenure > 12 and monthly_charges > 70",
            {
                "relational": (
                    "SELECT customer_id, contract_type, tenure_months, monthly_charges "
                    "FROM customers "
                    "WHERE contract_type = 'Month-to-month' "
                    "AND tenure_months > 12 AND monthly_charges > 70",
                    {},
                ),
                "jsonb_raw": (
                    "SELECT id, payload->>'contract_type', "
                    "(payload->>'tenure_months')::int, (payload->>'monthly_charges')::numeric "
                    "FROM customers_jsonb_raw "
                    "WHERE payload @> '{\"contract_type\": \"Month-to-month\"}'::jsonb "
                    "AND (payload->>'tenure_months')::int > 12 "
                    "AND (payload->>'monthly_charges')::numeric > 70",
                    {},
                ),
                "jsonb_gin": (
                    "SELECT id, payload->>'contract_type', "
                    "(payload->>'tenure_months')::int, (payload->>'monthly_charges')::numeric "
                    "FROM customers_jsonb_gin "
                    "WHERE payload @> '{\"contract_type\": \"Month-to-month\"}'::jsonb "
                    "AND (payload->>'tenure_months')::int > 12 "
                    "AND (payload->>'monthly_charges')::numeric > 70",
                    {},
                ),
            },
        ),
        (
            "Q3_grouped_aggregation",
            "Customer count and churn rate grouped by contract_type",
            {
                "relational": (
                    "SELECT contract_type, COUNT(*) AS total_cnt, "
                    "SUM(CASE WHEN churn_label THEN 1 ELSE 0 END) AS churn_cnt "
                    "FROM customers WHERE churn_label IS NOT NULL "
                    "GROUP BY contract_type",
                    {},
                ),
                "jsonb_raw": (
                    "SELECT payload->>'contract_type' AS contract_type, COUNT(*) AS total_cnt, "
                    "SUM(CASE WHEN (payload->>'churn_label')::boolean THEN 1 ELSE 0 END) AS churn_cnt "
                    "FROM customers_jsonb_raw WHERE payload->>'churn_label' IS NOT NULL "
                    "GROUP BY payload->>'contract_type'",
                    {},
                ),
                "jsonb_gin": (
                    "SELECT payload->>'contract_type' AS contract_type, COUNT(*) AS total_cnt, "
                    "SUM(CASE WHEN (payload->>'churn_label')::boolean THEN 1 ELSE 0 END) AS churn_cnt "
                    "FROM customers_jsonb_gin WHERE payload->>'churn_label' IS NOT NULL "
                    "GROUP BY payload->>'contract_type'",
                    {},
                ),
            },
        ),
    ]

    query_results: list[QueryBenchmarkOut] = []
    for query_name, description, mode_map in queries:
        for storage_mode, (sql, params) in mode_map.items():
            timings, explain_plan = _time_query(
                db=db,
                sql=sql,
                params=params,
                warmup_runs=warmup_runs,
                repetitions=repetitions,
            )
            query_results.append(
                QueryBenchmarkOut(
                    query_name=query_name,
                    description=description,
                    storage_mode=storage_mode,
                    warmup_runs=warmup_runs,
                    repetitions=repetitions,
                    mean_ms=round(statistics.mean(timings), 4),
                    median_ms=round(statistics.median(timings), 4),
                    min_ms=round(min(timings), 4),
                    max_ms=round(max(timings), 4),
                    explain_plan=explain_plan,
                )
            )

    limitations = [
        "Executed on a single-node PostgreSQL container; results reflect local CPU/I/O characteristics.",
        "Warm-up runs and PostgreSQL shared_buffers/OS page cache favor in-memory reads over cold disk I/O.",
        f"Dataset contains {row_count} rows; at this scale PostgreSQL's planner may prefer sequential scans over index scans for broad filters.",
        "GIN indexes accelerate JSONB containment (@>) lookups but add index storage overhead and do not directly accelerate range comparisons on cast text fields.",
    ]

    return BenchmarkResponse(
        footprints=footprints,
        query_results=query_results,
        limitations=limitations,
    )
