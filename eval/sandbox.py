"""Read-only SQLite execution sandbox and result-set comparator.

Enforces three layers of read-only safety (static SQL validation, SQLite
``?mode=ro`` + ``PRAGMA query_only``, and an engine-level ``set_authorizer``),
aborts runaway queries via ``set_progress_handler`` timeouts, and computes
order-aware Execution Accuracy (EX) against ground-truth result sets.
"""

from __future__ import annotations

import math
import re
import sqlite3
import time
from collections import Counter
from enum import StrEnum
from pathlib import Path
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


class ComparisonResult(BaseModel):
    """Outcome of comparing a predicted SQL execution against a gold execution."""

    exact_match: bool
    gold_result: ExecutionResult
    pred_result: ExecutionResult
    error_category: ErrorCategory = ErrorCategory.NONE
    reason: str | None = None


_ALLOWED_AUTHORIZER_ACTIONS = frozenset(
    {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
        sqlite3.SQLITE_RECURSIVE,
    }
)
_FENCE_RE = re.compile(r"^\s*```(?:sql|sqlite)?\s*(.*?)\s*```\s*$", re.IGNORECASE | re.DOTALL)
_SQL_PREFIX_RE = re.compile(r"^\s*SQL\s*:\s*", re.IGNORECASE)
_FIRST_WORD_RE = re.compile(r"^[\s(]*([A-Za-z_]+)")
_ORDER_BY_RE = re.compile(r"\bORDER\s+BY\b", re.IGNORECASE)


def clean_sql(raw_sql: str) -> str:
    """Strip markdown code fences, optional ``SQL:`` prefixes, and whitespace."""
    text = _SQL_PREFIX_RE.sub("", raw_sql.strip(), count=1).strip()
    fenced = _FENCE_RE.match(text)
    if fenced:
        text = fenced.group(1).strip()
        text = _SQL_PREFIX_RE.sub("", text, count=1).strip()
    return text


def _mask_sql_literals_and_comments(sql: str) -> str:
    """Replace SQL comments and quoted/bracketed identifiers/literals with spaces."""
    out: list[str] = []
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < n else ""

        if ch == "-" and nxt == "-":
            while i < n and sql[i] != "\n":
                out.append(" ")
                i += 1
            continue

        if ch == "/" and nxt == "*":
            out.extend((" ", " "))
            i += 2
            while i < n - 1 and not (sql[i] == "*" and sql[i + 1] == "/"):
                out.append(" ")
                i += 1
            if i < n - 1:
                out.extend((" ", " "))
                i += 2
            else:
                while i < n:
                    out.append(" ")
                    i += 1
            continue

        if ch in ("'", '"', "`"):
            quote = ch
            out.append(" ")
            i += 1
            while i < n:
                out.append(" ")
                if sql[i] == quote:
                    if i + 1 < n and sql[i + 1] == quote:
                        out.append(" ")
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            continue

        if ch == "[":
            out.append(" ")
            i += 1
            while i < n and sql[i] != "]":
                out.append(" ")
                i += 1
            if i < n:
                out.append(" ")
                i += 1
            continue

        out.append(ch)
        i += 1
    return "".join(out)


def validate_readonly_sql(sql: str) -> tuple[ErrorCategory, str] | None:
    """Validate that ``sql`` is a single read-only ``SELECT`` or ``WITH`` statement."""
    cleaned = clean_sql(sql)
    if not cleaned:
        return ErrorCategory.SYNTAX_ERROR, "Empty SQL query."

    masked = _mask_sql_literals_and_comments(cleaned).strip()
    if not masked:
        return ErrorCategory.SYNTAX_ERROR, "SQL query contains only comments."

    if masked.endswith(";"):
        masked = masked[:-1].rstrip()

    if ";" in masked:
        return ErrorCategory.UNSAFE_QUERY, "Multiple SQL statements are not allowed."

    match = _FIRST_WORD_RE.match(masked)
    first_word = match.group(1).upper() if match else ""
    if first_word not in {"SELECT", "WITH"}:
        return (
            ErrorCategory.UNSAFE_QUERY,
            f"Only read-only SELECT/WITH statements are allowed (got '{first_word or 'unknown'}').",
        )
    return None


def _readonly_authorizer(
    action: int,
    arg1: str | None,
    arg2: str | None,
    db_name: str | None,
    trigger_name: str | None,
) -> int:
    """SQLite engine authorizer permitting only read-only SELECT operations."""
    if action == sqlite3.SQLITE_FUNCTION and (arg1 or "").lower() == "load_extension":
        return sqlite3.SQLITE_DENY
    if action in _ALLOWED_AUTHORIZER_ACTIONS:
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _classify_sqlite_error(exc: sqlite3.Error) -> ErrorCategory:
    """Map a ``sqlite3`` exception message into an ``ErrorCategory``."""
    msg = str(exc).lower()
    if "interrupted" in msg:
        return ErrorCategory.TIMEOUT
    if "not authorized" in msg or "readonly" in msg or "attempt to write" in msg:
        return ErrorCategory.UNSAFE_QUERY
    if "no such column" in msg:
        return ErrorCategory.NO_SUCH_COLUMN
    if "no such table" in msg:
        return ErrorCategory.NO_SUCH_TABLE
    if "syntax error" in msg or "incomplete input" in msg or "unrecognized token" in msg:
        return ErrorCategory.SYNTAX_ERROR
    return ErrorCategory.RUNTIME_ERROR


def execute_readonly(
    db_path: Path | str,
    sql: str,
    timeout_s: float = 3.0,
    max_rows: int = 100_000,
) -> ExecutionResult:
    """Execute ``sql`` against ``db_path`` in a read-only sandbox with a hard timeout."""
    t0 = time.perf_counter()
    cleaned = clean_sql(sql)
    validation_error = validate_readonly_sql(cleaned)
    if validation_error is not None:
        category, message = validation_error
        return ExecutionResult(
            success=False,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            error_category=category,
            error_message=message,
        )

    resolved_db = Path(db_path).resolve()
    if not resolved_db.exists():
        return ExecutionResult(
            success=False,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            error_category=ErrorCategory.RUNTIME_ERROR,
            error_message=f"Database not found: {resolved_db}",
        )

    uri = f"file:{resolved_db}?mode=ro"
    conn: sqlite3.Connection | None = None
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=max(0.1, timeout_s))
        conn.execute("PRAGMA query_only = ON;")
        conn.set_authorizer(_readonly_authorizer)

        deadline = time.perf_counter() + timeout_s
        conn.set_progress_handler(
            lambda: 1 if time.perf_counter() >= deadline else 0,
            10_000,
        )

        cursor = conn.execute(cleaned)
        fetched = cursor.fetchmany(max_rows + 1)
        if len(fetched) > max_rows:
            return ExecutionResult(
                success=False,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                error_category=ErrorCategory.RUNTIME_ERROR,
                error_message=f"Query result exceeded max_rows={max_rows}.",
            )

        columns = [desc[0] for desc in (cursor.description or ())]
        rows = [tuple(row) for row in fetched]
        return ExecutionResult(
            success=True,
            columns=columns,
            rows=rows,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
    except sqlite3.Error as exc:
        return ExecutionResult(
            success=False,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            error_category=_classify_sqlite_error(exc),
            error_message=str(exc),
        )
    finally:
        if conn is not None:
            conn.set_progress_handler(None, 0)
            conn.set_authorizer(None)
            conn.close()


def _has_top_level_order_by(sql: str) -> bool:
    """Return True if ``sql`` contains an ``ORDER BY`` clause outside subqueries/windows."""
    masked = _mask_sql_literals_and_comments(clean_sql(sql))
    top_level_chars: list[str] = []
    depth = 0
    for ch in masked:
        if ch == "(":
            depth += 1
            top_level_chars.append(" ")
        elif ch == ")":
            depth = max(0, depth - 1)
            top_level_chars.append(" ")
        elif depth == 0:
            top_level_chars.append(ch)
        else:
            top_level_chars.append(" ")
    return bool(_ORDER_BY_RE.search("".join(top_level_chars)))


def _normalize_cell(value: Any, float_precision: int = 4) -> tuple[str, Any]:
    """Normalize a result cell so ints/floats/NULLs compare consistently and hash safely."""
    if value is None:
        return ("null", None)
    if isinstance(value, bool):
        return ("num", float(int(value)))
    if isinstance(value, int):
        if abs(value) > (1 << 53):
            return ("bigint", value)
        return ("num", float(value))
    if isinstance(value, float):
        if math.isnan(value):
            return ("nan", "nan")
        if math.isinf(value):
            return ("inf", "pos" if value > 0 else "neg")
        rounded = round(value, float_precision)
        if rounded == 0.0:
            rounded = 0.0
        return ("num", rounded)
    if isinstance(value, bytes):
        return ("bytes", value)
    return ("str", str(value))


def results_match(
    gold_rows: list[tuple[Any, ...]],
    pred_rows: list[tuple[Any, ...]],
    order_sensitive: bool,
    float_precision: int = 4,
) -> bool:
    """Compare two SQL result sets with order sensitivity determined by the gold query."""
    norm_gold = [tuple(_normalize_cell(cell, float_precision) for cell in row) for row in gold_rows]
    norm_pred = [tuple(_normalize_cell(cell, float_precision) for cell in row) for row in pred_rows]

    if order_sensitive:
        return norm_gold == norm_pred
    return Counter(norm_gold) == Counter(norm_pred)


def compare_results(
    gold_sql: str,
    gold_result: ExecutionResult,
    pred_result: ExecutionResult,
    float_precision: int = 4,
) -> ComparisonResult:
    """Score a predicted execution against a gold execution for Execution Accuracy."""
    if not pred_result.success:
        return ComparisonResult(
            exact_match=False,
            gold_result=gold_result,
            pred_result=pred_result,
            error_category=pred_result.error_category,
            reason=pred_result.error_message,
        )

    if not gold_result.success:
        return ComparisonResult(
            exact_match=False,
            gold_result=gold_result,
            pred_result=pred_result,
            error_category=gold_result.error_category,
            reason=f"Gold query failed: {gold_result.error_message}",
        )

    if (len(gold_result.rows) == 0) != (len(pred_result.rows) == 0):
        return ComparisonResult(
            exact_match=False,
            gold_result=gold_result,
            pred_result=pred_result,
            error_category=ErrorCategory.EMPTY_MISMATCH,
            reason=(
                f"Empty mismatch: gold returned {len(gold_result.rows)} rows, "
                f"predicted returned {len(pred_result.rows)} rows."
            ),
        )

    order_sensitive = _has_top_level_order_by(gold_sql)
    matched = results_match(
        gold_result.rows,
        pred_result.rows,
        order_sensitive=order_sensitive,
        float_precision=float_precision,
    )
    if matched:
        return ComparisonResult(
            exact_match=True,
            gold_result=gold_result,
            pred_result=pred_result,
            error_category=ErrorCategory.NONE,
        )

    return ComparisonResult(
        exact_match=False,
        gold_result=gold_result,
        pred_result=pred_result,
        error_category=ErrorCategory.WRONG_RESULT,
        reason=(
            f"Result mismatch (gold_rows={len(gold_result.rows)}, "
            f"pred_rows={len(pred_result.rows)}, order_sensitive={order_sensitive})."
        ),
    )


def evaluate_sql(
    db_path: Path | str,
    gold_sql: str,
    pred_sql: str,
    timeout_s: float = 3.0,
    max_rows: int = 100_000,
    float_precision: int = 4,
    gold_result: ExecutionResult | None = None,
) -> ComparisonResult:
    """Execute predicted SQL (and gold SQL if not cached) and return comparison score."""
    resolved_gold = gold_result or execute_readonly(
        db_path=db_path,
        sql=gold_sql,
        timeout_s=timeout_s,
        max_rows=max_rows,
    )
    pred_result = execute_readonly(
        db_path=db_path,
        sql=pred_sql,
        timeout_s=timeout_s,
        max_rows=max_rows,
    )
    return compare_results(
        gold_sql=gold_sql,
        gold_result=resolved_gold,
        pred_result=pred_result,
        float_precision=float_precision,
    )
