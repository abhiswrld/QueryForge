"""Unit and API tests for the QueryForge FastAPI backend and inference service."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient

from backend.export_static import export_static_demo, normalize_question
from backend.inference import DEFAULT_MODEL_SPECS, InferenceService, ModelSpec
from backend.main import create_app
from eval.analyze_errors import analyze_report
from eval.run_eval import BenchmarkReport, BenchmarkSummary, GenerationOutput, PerQueryEvalRecord
from eval.sandbox import ErrorCategory


def _seed_backend_fixtures(tmp_path: Path) -> tuple[Path, Path]:
    """Create a synthetic SQLite DB and tracked eval reports in ``tmp_path``."""
    db_dir = tmp_path / "databases" / "shop"
    db_dir.mkdir(parents=True)
    db_path = db_dir / "shop.sqlite"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY, customer TEXT, amount REAL)")
        conn.executemany(
            "INSERT INTO orders VALUES (?, ?, ?)",
            [(1, "alice", 10.0), (2, "bob", 25.0), (3, "alice", 15.0)],
        )
        conn.commit()

    results_dir = tmp_path / "results"
    results_dir.mkdir()

    def _write_report(filename: str, run_name: str, pred_sql: str, exact: bool) -> BenchmarkReport:
        rec = PerQueryEvalRecord(
            question_id=1,
            db_id="shop",
            difficulty="simple",
            question="Count total orders.",
            gold_sql="SELECT COUNT(*) FROM orders",
            pred_sql=pred_sql,
            exact_match=exact,
            pred_valid=True,
            error_category=ErrorCategory.NONE.value if exact else ErrorCategory.WRONG_RESULT.value,
            gen_latency_ms=120.0,
            exec_latency_ms=1.5,
        )
        report = BenchmarkReport(
            run_name=run_name,
            model_name=run_name,
            runner="hf",
            split_path="data/splits/test.jsonl",
            created_at_utc="2026-12-29T00:00:00+00:00",
            timeout_s=3.0,
            summary=BenchmarkSummary(
                total_queries=1,
                exact_matches=1 if exact else 0,
                valid_sql_count=1,
                generation_errors=0,
                execution_accuracy=1.0 if exact else 0.0,
                valid_sql_rate=1.0,
                p50_latency_ms=120.0,
                p95_latency_ms=120.0,
                mean_latency_ms=120.0,
                mean_exec_latency_ms=1.5,
                total_input_tokens=100,
                total_output_tokens=10,
                est_cost_per_1k_queries_usd=0.0,
                error_breakdown={rec.error_category: 1},
            ),
            records=[rec],
        )
        (results_dir / filename).write_text(report.model_dump_json(indent=2), encoding="utf-8")
        return report

    base_rep = _write_report("base.json", "base", "SELECT id FROM orders", exact=False)
    v2_rep = _write_report("v2.json", "qlora-v2", "SELECT COUNT(*) FROM orders", exact=True)
    ea_v2 = analyze_report(v2_rep, base_rep)
    (results_dir / "error-analysis-v2.json").write_text(
        ea_v2.model_dump_json(indent=2), encoding="utf-8"
    )
    return results_dir, tmp_path / "databases"


def _make_specs() -> dict[str, ModelSpec]:
    return {
        "base_3b": ModelSpec(
            key="base_3b",
            label="Base 3B",
            model_id="qwen-base",
            runner_kind="hf",
            report_filename="base.json",
        ),
        "qlora_v2": ModelSpec(
            key="qlora_v2",
            label="QLoRA v2",
            model_id="qwen-v2",
            runner_kind="hf",
            adapter_path="abhinavkhanna/v2",
            report_filename="v2.json",
        ),
        "frontier": DEFAULT_MODEL_SPECS["frontier"],
    }


def test_health_eval_summary_and_schemas_endpoints(tmp_path: Path) -> None:
    """GET /health, /eval-summary, and /schemas return structured data."""
    results_dir, dbs_dir = _seed_backend_fixtures(tmp_path)
    service = InferenceService(results_dir=results_dir, specs=_make_specs(), default_mode="replay")
    app = create_app(
        results_dir=results_dir,
        databases_dir=dbs_dir,
        inference_service=service,
    )
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["sqlite_databases"] == 1

    summary = client.get("/eval-summary")
    assert summary.status_code == 200
    payload = summary.json()
    assert [m["key"] for m in payload["models"]] == ["base_3b", "qlora_v2"]
    assert payload["models"][1]["execution_accuracy"] == 1.0
    assert payload["error_analyses"]["v2"]["regression_vs_baseline"]["net_gain"] == 1

    schemas = client.get("/schemas")
    assert schemas.status_code == 200
    schema_list = schemas.json()["schemas"]
    assert len(schema_list) == 1
    assert schema_list[0]["db_id"] == "shop"
    assert "CREATE TABLE orders" in schema_list[0]["ddl"]
    assert schema_list[0]["sample_questions"][0]["question"] == "Count total orders."


def test_generate_endpoint_replay_and_live_execution(tmp_path: Path) -> None:
    """POST /generate executes replayed and live SQL safely in the SQLite sandbox."""
    results_dir, dbs_dir = _seed_backend_fixtures(tmp_path)
    service = InferenceService(results_dir=results_dir, specs=_make_specs(), default_mode="auto")

    class _MockFrontierRunner:
        def generate(self, example) -> GenerationOutput:  # type: ignore[no-untyped-def]
            return GenerationOutput(
                raw_text="SELECT SUM(amount) FROM orders WHERE customer = 'alice'",
                latency_ms=42.0,
            )

    service._runners["frontier"] = _MockFrontierRunner()
    app = create_app(
        results_dir=results_dir,
        databases_dir=dbs_dir,
        inference_service=service,
    )
    client = TestClient(app)

    # 1. Replay preset question comparing base_3b vs qlora_v2 against gold_sql.
    replay_resp = client.post(
        "/generate",
        json={
            "db_id": "shop",
            "question": "Count total orders.",
            "models": ["qlora_v2", "base_3b"],
            "mode": "replay",
            "gold_sql": "SELECT COUNT(*) FROM orders",
        },
    )
    assert replay_resp.status_code == 200
    body = replay_resp.json()
    assert body["gold_execution"]["rows"] == [[3]]
    assert body["results"][0]["exact_match"] is True
    assert body["results"][0]["source"] == "replay"
    assert body["results"][1]["exact_match"] is False

    # 2. Custom live question routed to mocked frontier runner.
    live_resp = client.post(
        "/generate",
        json={
            "db_id": "shop",
            "question": "Total spend by alice?",
            "models": ["frontier"],
            "mode": "live",
        },
    )
    assert live_resp.status_code == 200
    live_body = live_resp.json()
    assert live_body["results"][0]["source"] == "live"
    assert live_body["results"][0]["execution"]["rows"] == [[25.0]]

    # 3. Unknown database returns 404.
    missing = client.post("/generate", json={"db_id": "nope", "question": "SELECT 1"})
    assert missing.status_code == 404


def test_export_static_demo_writes_snapshots(tmp_path: Path) -> None:
    """export_static_demo writes eval-summary, schemas, and per-DB replay JSONs."""
    results_dir, dbs_dir = _seed_backend_fixtures(tmp_path)
    specs = _make_specs()
    service = InferenceService(results_dir=results_dir, specs=specs, default_mode="replay")
    out_dir = tmp_path / "public_demo"

    counts = export_static_demo(
        out_dir,
        results_dir=results_dir,
        databases_dir=dbs_dir,
        inference_service=service,
    )
    assert counts == {"models": 2, "schemas": 1, "questions": 1}
    assert (out_dir / "eval-summary.json").exists()
    assert (out_dir / "schemas.json").exists()

    shop_replay = json.loads((out_dir / "replay" / "shop.json").read_text(encoding="utf-8"))
    key = normalize_question("Count total orders.")
    assert key in shop_replay
    assert shop_replay[key]["gold_execution"]["rows"] == [[3]]
