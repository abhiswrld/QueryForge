"""Automated failure-mode and regression analyzer for QueryForge Phase 4 iteration.

Compares a candidate ``BenchmarkReport`` (e.g., ``queryforge-qlora-v1.json``)
against an optional baseline report (e.g., ``base-qwen2.5-coder-3b.json``),
classifies SQL failures into actionable root causes (JOIN mismatch, aggregation
error, missing DISTINCT, ordering/LIMIT, filter predicate, hallucinated column),
and writes a structured JSON report for targeted v2 data/training iteration.
"""

from __future__ import annotations

import argparse
import re
from collections import Counter
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, Field

from eval.run_eval import BenchmarkReport, PerQueryEvalRecord
from eval.sandbox import ErrorCategory

_TABLE_REF_RE = re.compile(r"\b(?:FROM|JOIN)\s+([`\"\[]?[A-Za-z_][A-Za-z0-9_]*[`\"\]]?)", re.I)
_JOIN_RE = re.compile(r"\bJOIN\b", re.I)
_AGG_RE = re.compile(r"\b(?:COUNT|SUM|AVG|MIN|MAX|GROUP\s+BY|HAVING)\b", re.I)
_DISTINCT_RE = re.compile(r"\bDISTINCT\b", re.I)
_ORDER_LIMIT_RE = re.compile(r"\b(?:ORDER\s+BY|LIMIT)\b", re.I)
_COND_AGG_RE = re.compile(r"\b(?:CASE\s+WHEN|IIF\s*\()\b", re.I)


class FailureMode(StrEnum):
    """Fine-grained SQL failure taxonomy for Phase 4 error analysis."""

    HALLUCINATED_SCHEMA = "hallucinated_column_or_table"
    WRONG_OR_MISSING_JOIN = "wrong_or_missing_join"
    AGGREGATION_OR_GROUPING = "aggregation_or_grouping_error"
    MISSING_DISTINCT = "missing_or_extra_distinct"
    ORDERING_OR_LIMIT = "ordering_or_limit_error"
    FILTER_OR_PREDICATE = "filter_or_predicate_error"
    SYNTAX_OR_RUNTIME = "syntax_or_runtime_error"
    GENERATION_ERROR = "generation_error"


class FailureSample(BaseModel):
    """Representative failure record surfaced for qualitative inspection."""

    question_id: int | str
    db_id: str
    difficulty: str
    error_category: str
    failure_mode: FailureMode
    question: str
    evidence: str
    gold_sql: str
    pred_sql: str
    error_reason: str | None = None


class RegressionSummary(BaseModel):
    """Head-to-head comparison between baseline and candidate evaluation reports."""

    baseline_run: str
    candidate_run: str
    fixed_count: int = Field(ge=0)
    regressed_count: int = Field(ge=0)
    both_passed: int = Field(ge=0)
    both_failed: int = Field(ge=0)
    net_gain: int
    regressed_by_db: dict[str, int] = Field(default_factory=dict)
    regressed_by_difficulty: dict[str, int] = Field(default_factory=dict)
    fixed_question_ids: list[int | str] = Field(default_factory=list)
    regressed_question_ids: list[int | str] = Field(default_factory=list)


class ErrorAnalysisReport(BaseModel):
    """Structured Phase 4 error-analysis artifact."""

    candidate_run: str
    total_queries: int = Field(ge=0)
    exact_matches: int = Field(ge=0)
    total_failures: int = Field(ge=0)
    failure_modes: dict[str, int] = Field(default_factory=dict)
    failures_by_db: dict[str, int] = Field(default_factory=dict)
    failures_by_difficulty: dict[str, int] = Field(default_factory=dict)
    regression_vs_baseline: RegressionSummary | None = None
    samples_by_mode: dict[str, list[FailureSample]] = Field(default_factory=dict)


def _extract_tables(sql: str) -> list[str]:
    """Extract normalized table identifiers referenced in FROM/JOIN clauses."""
    return [m.group(1).strip('`"[]').lower() for m in _TABLE_REF_RE.finditer(sql)]


def _extract_keywords(pattern: re.Pattern[str], sql: str) -> Counter[str]:
    """Count normalized SQL clause keywords matching ``pattern``."""
    return Counter(" ".join(m.group(0).upper().split()) for m in pattern.finditer(sql))


def classify_failure_mode(record: PerQueryEvalRecord) -> FailureMode:
    """Map a failed ``PerQueryEvalRecord`` into a fine-grained ``FailureMode``."""
    cat = record.error_category
    if cat == "generation_error":
        return FailureMode.GENERATION_ERROR
    if cat in {ErrorCategory.NO_SUCH_COLUMN.value, ErrorCategory.NO_SUCH_TABLE.value}:
        return FailureMode.HALLUCINATED_SCHEMA
    if cat in {
        ErrorCategory.SYNTAX_ERROR.value,
        ErrorCategory.RUNTIME_ERROR.value,
        ErrorCategory.TIMEOUT.value,
        ErrorCategory.UNSAFE_QUERY.value,
    }:
        return FailureMode.SYNTAX_OR_RUNTIME

    gold = record.gold_sql
    pred = record.pred_sql

    gold_tables = Counter(_extract_tables(gold))
    pred_tables = Counter(_extract_tables(pred))
    gold_joins = len(_JOIN_RE.findall(gold))
    pred_joins = len(_JOIN_RE.findall(pred))
    if gold_tables != pred_tables or gold_joins != pred_joins:
        return FailureMode.WRONG_OR_MISSING_JOIN

    gold_aggs = _extract_keywords(_AGG_RE, gold)
    pred_aggs = _extract_keywords(_AGG_RE, pred)
    gold_cond = len(_COND_AGG_RE.findall(gold))
    pred_cond = len(_COND_AGG_RE.findall(pred))
    if gold_aggs != pred_aggs or gold_cond != pred_cond:
        return FailureMode.AGGREGATION_OR_GROUPING

    if bool(_DISTINCT_RE.search(gold)) != bool(_DISTINCT_RE.search(pred)):
        return FailureMode.MISSING_DISTINCT

    if _extract_keywords(_ORDER_LIMIT_RE, gold) != _extract_keywords(_ORDER_LIMIT_RE, pred):
        return FailureMode.ORDERING_OR_LIMIT

    return FailureMode.FILTER_OR_PREDICATE


def analyze_report(
    candidate: BenchmarkReport,
    baseline: BenchmarkReport | None = None,
    samples_per_mode: int = 3,
) -> ErrorAnalysisReport:
    """Compute fine-grained failure taxonomy and optional baseline regression diff."""
    mode_counts: Counter[str] = Counter()
    db_counts: Counter[str] = Counter()
    diff_counts: Counter[str] = Counter()
    samples_by_mode: dict[str, list[FailureSample]] = {}

    for rec in candidate.records:
        if rec.exact_match:
            continue
        mode = classify_failure_mode(rec)
        mode_counts[mode.value] += 1
        db_counts[rec.db_id] += 1
        diff_counts[rec.difficulty] += 1
        bucket = samples_by_mode.setdefault(mode.value, [])
        if len(bucket) < samples_per_mode:
            bucket.append(
                FailureSample(
                    question_id=rec.question_id,
                    db_id=rec.db_id,
                    difficulty=rec.difficulty,
                    error_category=rec.error_category,
                    failure_mode=mode,
                    question=rec.question,
                    evidence=rec.evidence,
                    gold_sql=rec.gold_sql,
                    pred_sql=rec.pred_sql,
                    error_reason=rec.error_reason,
                )
            )

    regression: RegressionSummary | None = None
    if baseline is not None:
        base_map = {str(r.question_id): r for r in baseline.records}
        fixed_ids: list[int | str] = []
        regressed_ids: list[int | str] = []
        reg_by_db: Counter[str] = Counter()
        reg_by_diff: Counter[str] = Counter()
        both_passed = 0
        both_failed = 0

        for rec in candidate.records:
            base_rec = base_map.get(str(rec.question_id))
            if base_rec is None:
                continue
            if base_rec.exact_match and rec.exact_match:
                both_passed += 1
            elif not base_rec.exact_match and not rec.exact_match:
                both_failed += 1
            elif not base_rec.exact_match and rec.exact_match:
                fixed_ids.append(rec.question_id)
            else:
                regressed_ids.append(rec.question_id)
                reg_by_db[rec.db_id] += 1
                reg_by_diff[rec.difficulty] += 1

        regression = RegressionSummary(
            baseline_run=baseline.run_name,
            candidate_run=candidate.run_name,
            fixed_count=len(fixed_ids),
            regressed_count=len(regressed_ids),
            both_passed=both_passed,
            both_failed=both_failed,
            net_gain=len(fixed_ids) - len(regressed_ids),
            regressed_by_db=dict(reg_by_db.most_common()),
            regressed_by_difficulty=dict(sorted(reg_by_diff.items())),
            fixed_question_ids=fixed_ids,
            regressed_question_ids=regressed_ids,
        )

    total_failures = sum(mode_counts.values())
    return ErrorAnalysisReport(
        candidate_run=candidate.run_name,
        total_queries=candidate.summary.total_queries,
        exact_matches=candidate.summary.exact_matches,
        total_failures=total_failures,
        failure_modes=dict(mode_counts.most_common()),
        failures_by_db=dict(db_counts.most_common()),
        failures_by_difficulty=dict(sorted(diff_counts.items())),
        regression_vs_baseline=regression,
        samples_by_mode=samples_by_mode,
    )


def format_analysis_summary(report: ErrorAnalysisReport) -> str:
    """Render a concise human-readable failure breakdown for CLI inspection."""
    lines = [
        (
            f"Error Analysis: {report.candidate_run} | "
            f"EX: {report.exact_matches}/{report.total_queries} | "
            f"Failures: {report.total_failures}"
        ),
        "Failure modes -> " + ", ".join(f"{k}={v}" for k, v in report.failure_modes.items()),
        "By database   -> " + ", ".join(f"{k}={v}" for k, v in report.failures_by_db.items()),
    ]
    if report.regression_vs_baseline is not None:
        reg = report.regression_vs_baseline
        lines.append(
            f"Vs {reg.baseline_run} -> fixed={reg.fixed_count}, "
            f"regressed={reg.regressed_count}, net={reg.net_gain:+d}"
        )
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for Phase 4 error analysis."""
    parser = argparse.ArgumentParser(description="Analyze QueryForge benchmark failures.")
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--samples-per-mode", type=int, default=3)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for Phase 4 failure-mode and regression analysis."""
    args = parse_args(argv)
    candidate = BenchmarkReport.model_validate_json(args.candidate.read_text(encoding="utf-8"))
    baseline = (
        BenchmarkReport.model_validate_json(args.baseline.read_text(encoding="utf-8"))
        if args.baseline is not None
        else None
    )
    analysis = analyze_report(
        candidate=candidate,
        baseline=baseline,
        samples_per_mode=args.samples_per_mode,
    )
    print(format_analysis_summary(analysis))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(analysis.model_dump_json(indent=2) + "\n", encoding="utf-8")
        print(f"Saved analysis -> {args.output}")


if __name__ == "__main__":
    main()
