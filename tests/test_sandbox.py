"""Unit tests for the read-only SQLite sandbox and result-set comparator."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from eval.sandbox import (
    ErrorCategory,
    clean_sql,
    evaluate_sql,
    execute_readonly,
    validate_readonly_sql,
)


def _create_test_db(db_path: Path) -> Path:
    """Create a small SQLite database for sandbox tests."""
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT, score REAL, category TEXT)"
        )
        conn.executemany(
            "INSERT INTO items VALUES (?, ?, ?, ?)",
            [
                (1, "alpha", 1.0, "A"),
                (2, "beta", 0.33334, "A"),
                (3, "gamma", 2.5, "B"),
                (4, "delta", 2.5, "B"),
            ],
        )
        conn.commit()
    return db_path


def test_clean_sql_strips_fences_and_prefix() -> None:
    """Markdown SQL fences and SQL: prefixes are stripped cleanly."""
    raw = "SQL:\n```sql\nSELECT id, name FROM items;\n```"
    assert clean_sql(raw) == "SELECT id, name FROM items;"


def test_validate_readonly_sql_allows_safe_queries_and_blocks_mutations() -> None:
    """Read-only SELECT/WITH pass even with quoted strings; writes/multi-statements fail."""
    assert validate_readonly_sql("SELECT 'DROP TABLE items' FROM items;") is None
    assert validate_readonly_sql("WITH cte AS (SELECT id FROM items) SELECT * FROM cte") is None

    empty_err = validate_readonly_sql("   -- comment only\n")
    assert empty_err is not None and empty_err[0] == ErrorCategory.SYNTAX_ERROR

    multi_err = validate_readonly_sql("SELECT 1; DROP TABLE items")
    assert multi_err is not None and multi_err[0] == ErrorCategory.UNSAFE_QUERY

    for dangerous in (
        "DELETE FROM items",
        "INSERT INTO items VALUES (9, 'x', 1.0, 'C')",
        "UPDATE items SET score = 0",
        "PRAGMA table_info(items)",
        "ATTACH DATABASE ':memory:' AS mem",
    ):
        err = validate_readonly_sql(dangerous)
        assert err is not None and err[0] == ErrorCategory.UNSAFE_QUERY


def test_execute_readonly_error_taxonomy(tmp_path: Path) -> None:
    """Syntax errors, missing columns/tables, and unsafe calls map accurately."""
    db_path = _create_test_db(tmp_path / "test.sqlite")

    ok = execute_readonly(db_path, "SELECT id, name FROM items WHERE category = 'A'")
    assert ok.success is True
    assert ok.columns == ["id", "name"]
    assert ok.rows == [(1, "alpha"), (2, "beta")]

    bad_col = execute_readonly(db_path, "SELECT missing_col FROM items")
    assert bad_col.success is False
    assert bad_col.error_category == ErrorCategory.NO_SUCH_COLUMN

    bad_tbl = execute_readonly(db_path, "SELECT * FROM unknown_table")
    assert bad_tbl.success is False
    assert bad_tbl.error_category == ErrorCategory.NO_SUCH_TABLE

    syntax = execute_readonly(db_path, "SELECT FROM items")
    assert syntax.success is False
    assert syntax.error_category == ErrorCategory.SYNTAX_ERROR

    # Confirm load_extension is blocked by the SQLite authorizer.
    ext = execute_readonly(db_path, "SELECT load_extension('evil.so')")
    assert ext.success is False
    assert ext.error_category == ErrorCategory.UNSAFE_QUERY


def test_execute_readonly_enforces_timeout_and_row_cap(tmp_path: Path) -> None:
    """Runaway recursive queries abort on timeout and oversized results hit max_rows."""
    db_path = _create_test_db(tmp_path / "test.sqlite")

    slow_cte = (
        "WITH RECURSIVE cnt(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM cnt WHERE x < 100000000) "
        "SELECT COUNT(*) FROM cnt"
    )
    timed_out = execute_readonly(db_path, slow_cte, timeout_s=0.05)
    assert timed_out.success is False
    assert timed_out.error_category == ErrorCategory.TIMEOUT

    capped = execute_readonly(db_path, "SELECT id FROM items", max_rows=2)
    assert capped.success is False
    assert capped.error_category == ErrorCategory.RUNTIME_ERROR
    assert "max_rows=2" in (capped.error_message or "")


def test_evaluate_sql_order_sensitivity_and_normalization(tmp_path: Path) -> None:
    """Comparison respects top-level ORDER BY, ignores window ORDER BY, and normalizes numbers."""
    db_path = _create_test_db(tmp_path / "test.sqlite")

    # Unordered gold query matches reversed prediction and ignores alias difference.
    unordered = evaluate_sql(
        db_path,
        gold_sql="SELECT name FROM items WHERE category = 'A'",
        pred_sql="SELECT name AS item_name FROM items WHERE category = 'A' ORDER BY id DESC",
    )
    assert unordered.exact_match is True
    assert unordered.error_category == ErrorCategory.NONE

    # Multiset check still distinguishes duplicate counts.
    dup_mismatch = evaluate_sql(
        db_path,
        gold_sql="SELECT category FROM items",
        pred_sql="SELECT DISTINCT category FROM items",
    )
    assert dup_mismatch.exact_match is False
    assert dup_mismatch.error_category == ErrorCategory.WRONG_RESULT

    # Window ORDER BY does not force outer ordering.
    window_match = evaluate_sql(
        db_path,
        gold_sql=("SELECT name, ROW_NUMBER() OVER (ORDER BY id) FROM items WHERE category = 'A'"),
        pred_sql=(
            "SELECT name, ROW_NUMBER() OVER (ORDER BY id) FROM items "
            "WHERE category = 'A' ORDER BY id DESC"
        ),
    )
    assert window_match.exact_match is True

    # Top-level ORDER BY enforces row sequence.
    ordered_mismatch = evaluate_sql(
        db_path,
        gold_sql="SELECT id FROM items WHERE category = 'A' ORDER BY id ASC",
        pred_sql="SELECT id FROM items WHERE category = 'A' ORDER BY id DESC",
    )
    assert ordered_mismatch.exact_match is False
    assert ordered_mismatch.error_category == ErrorCategory.WRONG_RESULT

    # Float tolerance & int/float equivalence match.
    numeric_match = evaluate_sql(
        db_path,
        gold_sql="SELECT CAST(1 AS INTEGER), 0.33333",
        pred_sql="SELECT 1.0, score FROM items WHERE id = 2",
    )
    assert numeric_match.exact_match is True


def test_evaluate_sql_empty_mismatch_and_both_empty(tmp_path: Path) -> None:
    """Empty vs non-empty maps to EMPTY_MISMATCH; both empty matches."""
    db_path = _create_test_db(tmp_path / "test.sqlite")

    empty_err = evaluate_sql(
        db_path,
        gold_sql="SELECT id FROM items WHERE category = 'A'",
        pred_sql="SELECT id FROM items WHERE category = 'Z'",
    )
    assert empty_err.exact_match is False
    assert empty_err.error_category == ErrorCategory.EMPTY_MISMATCH

    both_empty = evaluate_sql(
        db_path,
        gold_sql="SELECT id FROM items WHERE category = 'Z'",
        pred_sql="SELECT id FROM items WHERE id < 0",
    )
    assert both_empty.exact_match is True
    assert both_empty.error_category == ErrorCategory.NONE
