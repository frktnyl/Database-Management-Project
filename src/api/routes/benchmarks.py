"""Storage benchmark endpoints (Relational vs. Unindexed JSONB vs. GIN JSONB)."""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from src.api.deps import get_db
from src.schemas.benchmark import BenchmarkRequest, BenchmarkResponse
from src.services.benchmark_service import run_storage_benchmark

router = APIRouter(prefix="/benchmarks", tags=["Benchmarks"])


@router.post(
    "/storage",
    response_model=BenchmarkResponse,
    summary="Run 3-way Relational vs. JSONB storage benchmark",
)
def execute_storage_benchmark(
    payload: BenchmarkRequest = BenchmarkRequest(),
    db: Session = Depends(get_db),
) -> BenchmarkResponse:
    """Execute warm-up + repeated benchmark queries and return footprints and EXPLAIN plans."""
    return run_storage_benchmark(
        db=db,
        warmup_runs=payload.warmup_runs,
        repetitions=payload.repetitions,
    )
