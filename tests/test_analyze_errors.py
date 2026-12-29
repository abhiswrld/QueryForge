"""Unit tests for Phase 4 failure-mode classification and regression analysis."""

from __future__ import annotations

from pathlib import Path

from eval.analyze_errors import (
    ErrorAnalysisReport,
    FailureMode,
    analyze_report,
    classify_failure_mode,
    main,
)
from eval.run_eval import BenchmarkReport, BenchmarkSummary, PerQueryEvalRecord
from eval.sandbox import ErrorCategory


def _rec(
    qid: int,
    *,
    db_id: str = "shop",
    difficulty: str = "simple",
    gold_sql: str = "SELECT id FROM orders",
    pred_sql: str = "SELECT id FROM orders",
    exact_match: bool = False,
    error_category: str = ErrorCategory.WRONG_RESULT.value,
) -> PerQueryEvalRecord:
    """Construct a synthetic ``PerQueryEvalRecord`` for error-analysis tests."""
    return PerQueryEvalRecord(
        question_id=qid,
        db_id=db_id,
        difficulty=difficulty,
        question=f"Question {qid}",
        gold_sql=gold_sql,
        pred_sql=pred_sql,
        exact_match=exact_match,
        pred_valid=error_category in {ErrorCategory.NONE.value, ErrorCategory.WRONG_RESULT.value},
        error_category=error_category,
        gen_latency_ms=100.0,
        exec_latency_ms=2.0,
    )


def _report(run_name: str, records: list[PerQueryEvalRecord]) -> BenchmarkReport:
    """Wrap records in a minimal valid ``BenchmarkReport``."""
    exact = sum(1 for r in records if r.exact_match)
    total = len(records)
    return BenchmarkReport(
        run_name=run_name,
        model_name="qwen",
        runner="hf",
        split_path="data/splits/test.jsonl",
        created_at_utc="2026-12-28T00:00:00+00:00",
        timeout_s=3.0,
        summary=BenchmarkSummary(
            total_queries=total,
            exact_matches=exact,
            valid_sql_count=total,
            generation_errors=0,
            execution_accuracy=exact / total if total else 0.0,
            valid_sql_rate=1.0,
            p50_latency_ms=100.0,
            p95_latency_ms=100.0,
            mean_latency_ms=100.0,
            mean_exec_latency_ms=2.0,
            total_input_tokens=0,
            total_output_tokens=0,
            est_cost_per_1k_queries_usd=0.0,
        ),
        records=records,
    )


def test_classify_failure_mode_distinguishes_root_causes() -> None:
    """Classifier distinguishes schema hallucinations, joins, aggs, distinct, order, filters."""
    assert (
        classify_failure_mode(_rec(1, error_category=ErrorCategory.NO_SUCH_COLUMN.value))
        == FailureMode.HALLUCINATED_SCHEMA
    )
    assert (
        classify_failure_mode(_rec(2, error_category=ErrorCategory.SYNTAX_ERROR.value))
        == FailureMode.SYNTAX_OR_RUNTIME
    )
    assert (
        classify_failure_mode(
            _rec(
                3,
                gold_sql="SELECT a.id FROM orders a JOIN users u ON a.uid = u.id",
                pred_sql="SELECT id FROM orders",
            )
        )
        == FailureMode.WRONG_OR_MISSING_JOIN
    )
    assert (
        classify_failure_mode(
            _rec(
                4,
                gold_sql="SELECT SUM(amount) FROM orders GROUP BY customer",
                pred_sql="SELECT amount FROM orders",
            )
        )
        == FailureMode.AGGREGATION_OR_GROUPING
    )
    assert (
        classify_failure_mode(
            _rec(
                5,
                gold_sql="SELECT DISTINCT customer FROM orders",
                pred_sql="SELECT customer FROM orders",
            )
        )
        == FailureMode.MISSING_DISTINCT
    )
    assert (
        classify_failure_mode(
            _rec(
                6,
                gold_sql="SELECT id FROM orders ORDER BY amount DESC LIMIT 1",
                pred_sql="SELECT id FROM orders",
            )
        )
        == FailureMode.ORDERING_OR_LIMIT
    )
    assert (
        classify_failure_mode(
            _rec(
                7,
                gold_sql="SELECT id FROM orders WHERE status = 'paid'",
                pred_sql="SELECT id FROM orders WHERE status = 'open'",
            )
        )
        == FailureMode.FILTER_OR_PREDICATE
    )


def test_analyze_report_and_cli_compute_regression_diff(tmp_path: Path) -> None:
    """Analyzer computes fixed/regressed counts and persists JSON via CLI."""
    base_records = [
        _rec(1, exact_match=False, error_category=ErrorCategory.NO_SUCH_COLUMN.value),
        _rec(2, exact_match=True, error_category=ErrorCategory.NONE.value),
        _rec(3, exact_match=True, error_category=ErrorCategory.NONE.value),
    ]
    cand_records = [
        _rec(1, exact_match=True, error_category=ErrorCategory.NONE.value),
        _rec(
            2,
            db_id="finance",
            difficulty="moderate",
            gold_sql="SELECT DISTINCT acct FROM tx",
            pred_sql="SELECT acct FROM tx",
            exact_match=False,
        ),
        _rec(3, exact_match=True, error_category=ErrorCategory.NONE.value),
    ]

    base_path = tmp_path / "base.json"
    cand_path = tmp_path / "cand.json"
    out_path = tmp_path / "analysis.json"
    base_path.write_text(_report("base", base_records).model_dump_json(), encoding="utf-8")
    cand_path.write_text(_report("v1", cand_records).model_dump_json(), encoding="utf-8")

    analysis = analyze_report(
        candidate=_report("v1", cand_records),
        baseline=_report("base", base_records),
    )
    assert analysis.total_failures == 1
    assert analysis.failure_modes == {FailureMode.MISSING_DISTINCT.value: 1}
    assert analysis.regression_vs_baseline is not None
    assert analysis.regression_vs_baseline.fixed_count == 1
    assert analysis.regression_vs_baseline.regressed_count == 1
    assert analysis.regression_vs_baseline.net_gain == 0
    assert analysis.regression_vs_baseline.regressed_by_db == {"finance": 1}

    main(
        [
            "--candidate",
            str(cand_path),
            "--baseline",
            str(base_path),
            "--output",
            str(out_path),
        ]
    )
    loaded = ErrorAnalysisReport.model_validate_json(out_path.read_text(encoding="utf-8"))
    assert loaded.candidate_run == "v1"
    assert loaded.regression_vs_baseline is not None
    assert loaded.regression_vs_baseline.fixed_question_ids == [1]
