"""Pydantic schemas for the 3-way Relational vs. JSONB storage benchmark."""

from typing import Any

from pydantic import BaseModel, Field


class BenchmarkRequest(BaseModel):
    """Configuration for executing the relational vs. JSONB benchmark."""

    warmup_runs: int = Field(default=3, ge=0, le=20)
    repetitions: int = Field(default=20, ge=1, le=100)


class TableFootprintOut(BaseModel):
    """PostgreSQL disk footprint breakdown for a storage mode."""

    storage_mode: str
    table_name: str
    row_count: int
    total_bytes: int
    heap_bytes: int
    index_bytes: int
    total_mb: float


class QueryBenchmarkOut(BaseModel):
    """Timed query latency statistics and EXPLAIN ANALYZE output."""

    query_name: str
    description: str
    storage_mode: str
    warmup_runs: int
    repetitions: int
    mean_ms: float
    median_ms: float
    min_ms: float
    max_ms: float
    explain_plan: dict[str, Any]


class BenchmarkResponse(BaseModel):
    """Complete 3-way storage and query benchmark report."""

    footprints: list[TableFootprintOut]
    query_results: list[QueryBenchmarkOut]
    limitations: list[str]
