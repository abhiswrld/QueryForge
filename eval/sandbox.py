"""Read-only SQLite execution sandbox and result-set comparator.

Core data contracts are established in Phase 0; read-only execution with hard
3-second timeouts and order-aware result comparison land in Phase 1B.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class ErrorCategory(StrEnum):
    """Standardized failure taxonomy for generated SQL evaluation."""

    NONE = "none"
    SYNTAX_ERROR = "syntax_error"
    NO_SUCH_COLUMN = "no_such_column"
    NO_SUCH_TABLE = "no_such_table"
    TIMEOUT = "timeout"
    UNSAFE_QUERY = "unsafe_query"
    RUNTIME_ERROR = "runtime_error"
    WRONG_RESULT = "wrong_result"
    EMPTY_MISMATCH = "empty_mismatch"


class ExecutionResult(BaseModel):
    """Result of executing a single SQL query inside the read-only sandbox."""

    success: bool
    columns: list[str] = Field(default_factory=list)
    rows: list[tuple[Any, ...]] = Field(default_factory=list)
    latency_ms: float = Field(ge=0.0)
    error_category: ErrorCategory = ErrorCategory.NONE
    error_message: str | None = None
