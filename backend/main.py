"""FastAPI application serving benchmark summaries, schemas, and live SQL generation."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.inference import DEFAULT_MODEL_SPECS, InferenceMode, InferenceService
from data.download_bird import DEFAULT_RAW_DIR, discover_bird_layout
from data.prepare_dataset import introspect_sqlite_schema
from eval.analyze_errors import ErrorAnalysisReport
from eval.run_eval import DEFAULT_RESULTS_DIR, BenchmarkReport
from eval.sandbox import (
    ErrorCategory,
    ExecutionResult,
    clean_sql,
    compare_results,
    execute_readonly,
)


class SampleQuestionItem(BaseModel):
    """Preset BIRD-SQL test question attached to a database schema."""

    question_id: int | str
    difficulty: str
    question: str
    evidence: str = ""
    gold_sql: str


class SchemaSummaryItem(BaseModel):
    """Database schema metadata and sample questions for the SQL playground."""

    db_id: str
    has_sqlite: bool
    table_count: int = Field(ge=0)
    tables: list[str] = Field(default_factory=list)
    ddl: str = ""
    sample_questions: list[SampleQuestionItem] = Field(default_factory=list)


class SchemasResponse(BaseModel):
    """Response payload for ``GET /schemas``."""

    databases_dir: str | None = None
    schemas: list[SchemaSummaryItem] = Field(default_factory=list)


class ModelEvalCard(BaseModel):
    """Compact benchmark summary for one evaluated model."""

    key: str
    label: str
    run_name: str
    model_name: str
    runner: str
    adapter_path: str | None = None
    total_queries: int
    exact_matches: int
    valid_sql_count: int
    execution_accuracy: float
    valid_sql_rate: float
    p50_latency_ms: float
    p95_latency_ms: float
    mean_latency_ms: float
    est_cost_per_1k_queries_usd: float
    by_difficulty: dict[str, Any] = Field(default_factory=dict)
    error_breakdown: dict[str, int] = Field(default_factory=dict)
    by_database: dict[str, dict[str, Any]] = Field(default_factory=dict)


class EvalSummaryResponse(BaseModel):
    """Aggregated Phase 2–4 benchmark metrics and error-analysis summaries."""

    models: list[ModelEvalCard] = Field(default_factory=list)
    error_analyses: dict[str, ErrorAnalysisReport] = Field(default_factory=dict)


class SandboxExecutionPreview(BaseModel):
    """JSON-safe SQL execution preview returned by ``POST /generate``."""

    success: bool
    columns: list[str] = Field(default_factory=list)
    rows: list[list[Any]] = Field(default_factory=list)
    total_rows: int = Field(ge=0)
    truncated: bool = False
    latency_ms: float = Field(ge=0.0)
    error_category: str = ErrorCategory.NONE.value
    error_message: str | None = None


class ModelGenerationComparison(BaseModel):
    """Side-by-side SQL prediction and sandbox execution result for one model."""

    model_key: str
    model_label: str
    sql: str
    source: str
    gen_latency_ms: float = Field(ge=0.0)
    gen_error: str | None = None
    exact_match: bool | None = None
    error_category: str = ErrorCategory.NONE.value
    error_reason: str | None = None
    execution: SandboxExecutionPreview | None = None


class GenerateRequest(BaseModel):
    """Request payload for ``POST /generate``."""

    db_id: str
    question: str = Field(min_length=1)
    evidence: str = ""
    models: list[str] = Field(default_factory=lambda: ["qlora_v2", "base_3b", "frontier"])
    mode: InferenceMode = "auto"
    gold_sql: str | None = None
    timeout_s: float = Field(default=3.0, gt=0.0, le=15.0)


class GenerateResponse(BaseModel):
    """Response payload for ``POST /generate``."""

    db_id: str
    question: str
    evidence: str = ""
    has_sqlite: bool
    gold_sql: str | None = None
    gold_execution: SandboxExecutionPreview | None = None
    results: list[ModelGenerationComparison] = Field(default_factory=list)


def _json_safe_cell(val: Any) -> Any:
    """Convert SQLite values (such as ``bytes`` BLOBs) into JSON-safe values."""
    if isinstance(val, bytes):
        return "<BLOB>"
    return val


def _to_preview(result: ExecutionResult, row_limit: int = 50) -> SandboxExecutionPreview:
    """Convert a sandbox ``ExecutionResult`` into a bounded JSON preview."""
    total_rows = len(result.rows)
    sliced = [[_json_safe_cell(cell) for cell in row] for row in result.rows[:row_limit]]
    return SandboxExecutionPreview(
        success=result.success,
        columns=list(result.columns),
        rows=sliced,
        total_rows=total_rows,
        truncated=total_rows > row_limit,
        latency_ms=round(result.latency_ms, 2),
        error_category=str(result.error_category),
        error_message=result.error_message,
    )


def _resolve_databases_dir(raw_dir: Path, explicit_dir: Path | None) -> Path | None:
    """Discover local SQLite databases directory if available."""
    if explicit_dir is not None and explicit_dir.exists():
        return explicit_dir
    layout = discover_bird_layout(raw_dir)
    if layout.dev_databases_dir is not None and layout.dev_databases_dir.exists():
        return layout.dev_databases_dir
    if layout.train_databases_dir is not None and layout.train_databases_dir.exists():
        return layout.train_databases_dir
    return None


def _list_sqlite_tables(db_path: Path) -> list[str]:
    """Return user table names for a SQLite file in alphabetical order."""
    uri = f"file:{db_path.resolve()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        return [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master "
                "WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        ]


def _build_per_db_metrics(report: BenchmarkReport) -> dict[str, dict[str, Any]]:
    """Compute per-database EX and valid SQL counts from a ``BenchmarkReport``."""
    buckets: dict[str, list[Any]] = {}
    for rec in report.records:
        buckets.setdefault(rec.db_id, []).append(rec)
    out: dict[str, dict[str, Any]] = {}
    for db_id, items in sorted(buckets.items()):
        total = len(items)
        ex = sum(1 for i in items if i.exact_match)
        valid = sum(1 for i in items if i.pred_valid)
        out[db_id] = {
            "count": total,
            "exact_matches": ex,
            "execution_accuracy": round(ex / total, 4) if total else 0.0,
            "valid_sql_rate": round(valid / total, 4) if total else 0.0,
        }
    return out


def create_app(
    *,
    results_dir: Path | None = None,
    raw_dir: Path | None = None,
    databases_dir: Path | None = None,
    inference_service: InferenceService | None = None,
) -> FastAPI:
    """Create and configure the QueryForge FastAPI application."""
    resolved_results = results_dir or Path(
        os.environ.get("QUERYFORGE_RESULTS_DIR", str(DEFAULT_RESULTS_DIR))
    )
    resolved_raw = raw_dir or Path(os.environ.get("BIRD_DATA_DIR", str(DEFAULT_RAW_DIR)))
    resolved_dbs = _resolve_databases_dir(resolved_raw, databases_dir)
    service = inference_service or InferenceService(results_dir=resolved_results)

    app = FastAPI(
        title="QueryForge API",
        version="0.1.0",
        description="Benchmark metrics, schema explorer, and read-only Text-to-SQL playground API.",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    schema_cache: dict[str, SchemaSummaryItem] = {}
    db_path_map: dict[str, Path] = {}
    if resolved_dbs is not None:
        for sqlite_file in sorted(resolved_dbs.rglob("*.sqlite")):
            if "__MACOSX" not in sqlite_file.parts:
                db_path_map.setdefault(sqlite_file.stem, sqlite_file)

    def _get_schema(db_id: str) -> SchemaSummaryItem | None:
        if db_id in schema_cache:
            return schema_cache[db_id]
        db_path = db_path_map.get(db_id)
        samples = [
            SampleQuestionItem.model_validate(s) for s in service.replay.sample_questions(db_id)
        ]
        if db_path is None and not samples:
            return None

        if db_path is not None and db_path.exists():
            tables = _list_sqlite_tables(db_path)
            ddl = introspect_sqlite_schema(db_path, sample_rows=2)
            item = SchemaSummaryItem(
                db_id=db_id,
                has_sqlite=True,
                table_count=len(tables),
                tables=tables,
                ddl=ddl,
                sample_questions=samples,
            )
        else:
            item = SchemaSummaryItem(
                db_id=db_id,
                has_sqlite=False,
                table_count=0,
                tables=[],
                ddl="",
                sample_questions=samples,
            )
        schema_cache[db_id] = item
        return item

    @app.get("/health")
    def health() -> dict[str, Any]:
        """Return API health, active database count, and loaded live model keys."""
        all_dbs = sorted(set(db_path_map) | set(service.replay.known_db_ids()))
        return {
            "status": "ok",
            "inference_mode": service.default_mode,
            "databases_available": len(all_dbs),
            "sqlite_databases": len(db_path_map),
            "loaded_models": service.loaded_model_keys(),
        }

    @app.get("/eval-summary", response_model=EvalSummaryResponse)
    def eval_summary() -> EvalSummaryResponse:
        """Return tracked Phase 2–4 model benchmarks and error-analysis summaries."""
        ordered_keys = ["base_3b", "qlora_v1", "qlora_v2", "frontier"]
        models: list[ModelEvalCard] = []
        for key in ordered_keys:
            spec = service.specs.get(key) or DEFAULT_MODEL_SPECS.get(key)
            if spec is None or not spec.report_filename:
                continue
            path = resolved_results / spec.report_filename
            if not path.exists():
                continue
            report = BenchmarkReport.model_validate_json(path.read_text(encoding="utf-8"))
            s = report.summary
            models.append(
                ModelEvalCard(
                    key=key,
                    label=spec.label,
                    run_name=report.run_name,
                    model_name=report.model_name,
                    runner=report.runner,
                    adapter_path=report.adapter_path or spec.adapter_path,
                    total_queries=s.total_queries,
                    exact_matches=s.exact_matches,
                    valid_sql_count=s.valid_sql_count,
                    execution_accuracy=s.execution_accuracy,
                    valid_sql_rate=s.valid_sql_rate,
                    p50_latency_ms=s.p50_latency_ms,
                    p95_latency_ms=s.p95_latency_ms,
                    mean_latency_ms=s.mean_latency_ms,
                    est_cost_per_1k_queries_usd=s.est_cost_per_1k_queries_usd,
                    by_difficulty={k: v.model_dump() for k, v in s.by_difficulty.items()},
                    error_breakdown=s.error_breakdown,
                    by_database=_build_per_db_metrics(report),
                )
            )

        error_analyses: dict[str, ErrorAnalysisReport] = {}
        for name, filename in (
            ("v1", "error-analysis-v1.json"),
            ("v2", "error-analysis-v2.json"),
        ):
            ea_path = resolved_results / filename
            if ea_path.exists():
                error_analyses[name] = ErrorAnalysisReport.model_validate_json(
                    ea_path.read_text(encoding="utf-8")
                )

        return EvalSummaryResponse(models=models, error_analyses=error_analyses)

    @app.get("/schemas", response_model=SchemasResponse)
    def list_schemas() -> SchemasResponse:
        """List available databases, their DDL schemas, and preset test questions."""
        all_db_ids = sorted(set(db_path_map) | set(service.replay.known_db_ids()))
        schemas = [item for db_id in all_db_ids if (item := _get_schema(db_id)) is not None]
        return SchemasResponse(
            databases_dir=str(resolved_dbs) if resolved_dbs is not None else None,
            schemas=schemas,
        )

    @app.post("/generate", response_model=GenerateResponse)
    def generate(req: GenerateRequest) -> GenerateResponse:
        """Generate SQL across selected models and execute in the read-only SQLite sandbox."""
        schema_item = _get_schema(req.db_id)
        if schema_item is None:
            raise HTTPException(status_code=404, detail=f"Unknown database '{req.db_id}'.")

        unknown_models = [m for m in req.models if m not in service.specs]
        if unknown_models:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported model keys: {unknown_models}",
            )

        db_path = db_path_map.get(req.db_id)
        has_sqlite = db_path is not None and db_path.exists()

        gold_res: ExecutionResult | None = None
        gold_preview: SandboxExecutionPreview | None = None
        if req.gold_sql and has_sqlite and db_path is not None:
            gold_res = execute_readonly(db_path, req.gold_sql, timeout_s=req.timeout_s)
            gold_preview = _to_preview(gold_res)

        comparisons: list[ModelGenerationComparison] = []
        for model_key in req.models:
            pred = service.generate(
                model_key=model_key,
                db_id=req.db_id,
                schema_text=schema_item.ddl,
                question=req.question,
                evidence=req.evidence,
                mode=req.mode,
            )
            cleaned_sql = clean_sql(pred.sql) if pred.sql else ""

            if pred.error is not None:
                comparisons.append(
                    ModelGenerationComparison(
                        model_key=pred.model_key,
                        model_label=pred.model_label,
                        sql=cleaned_sql,
                        source=pred.source,
                        gen_latency_ms=pred.gen_latency_ms,
                        gen_error=pred.error,
                        error_category="generation_error",
                        error_reason=pred.error,
                    )
                )
                continue

            if has_sqlite and db_path is not None:
                exec_res = execute_readonly(db_path, cleaned_sql, timeout_s=req.timeout_s)
                preview = _to_preview(exec_res)
                if gold_res is not None and req.gold_sql:
                    cmp = compare_results(req.gold_sql, gold_res, exec_res)
                    comparisons.append(
                        ModelGenerationComparison(
                            model_key=pred.model_key,
                            model_label=pred.model_label,
                            sql=cleaned_sql,
                            source=pred.source,
                            gen_latency_ms=pred.gen_latency_ms,
                            exact_match=cmp.exact_match,
                            error_category=str(cmp.error_category),
                            error_reason=cmp.reason,
                            execution=preview,
                        )
                    )
                else:
                    comparisons.append(
                        ModelGenerationComparison(
                            model_key=pred.model_key,
                            model_label=pred.model_label,
                            sql=cleaned_sql,
                            source=pred.source,
                            gen_latency_ms=pred.gen_latency_ms,
                            error_category=str(exec_res.error_category),
                            error_reason=exec_res.error_message,
                            execution=preview,
                        )
                    )
            else:
                comparisons.append(
                    ModelGenerationComparison(
                        model_key=pred.model_key,
                        model_label=pred.model_label,
                        sql=cleaned_sql,
                        source=pred.source,
                        gen_latency_ms=pred.gen_latency_ms,
                    )
                )

        return GenerateResponse(
            db_id=req.db_id,
            question=req.question,
            evidence=req.evidence,
            has_sqlite=has_sqlite,
            gold_sql=req.gold_sql,
            gold_execution=gold_preview,
            results=comparisons,
        )

    return app


app = create_app()
