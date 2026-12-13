"""Shared Pydantic schemas for pagination and error responses."""

from pydantic import BaseModel, Field


class PaginationMeta(BaseModel):
    """Pagination metadata returned with list endpoints."""

    total: int = Field(ge=0)
    limit: int = Field(ge=1)
    offset: int = Field(ge=0)


class ErrorResponse(BaseModel):
    """Standardized API error payload."""

    detail: str
    error_code: str = "internal_error"
