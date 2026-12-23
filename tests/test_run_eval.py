"""Unit tests for the QueryForge benchmark runner and summary metrics."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from eval.run_eval import (
    BenchmarkReport,
    EvalExample,
    GenerationOutput,
    GoldOracleRunner,
    PredictionsFileRunner,
    compute_percentile,
    evaluate_examples,
    format_summary_table,
    load_dotenv,
    load_test_split,
    main,
    summarize_records,
)
from eval.sandbox import ErrorCategory


def _setup_fixture_env(tmp_path: Path) -> tuple[Path, Path]:
    """Create a synthetic SQLite DB and matching test.jsonl split."""
    db_dir = tmp_path / "databases" / "shop"
    db_dir.mkdir(parents=True)
    db_path = db_dir / "shop.sqlite"

    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE orders (id INTEGER PRIMARY KEY, customer TEXT, amount REAL)")
        conn.executemany(
            "INSERT INTO orders VALUES (?, ?, ?)",
            [(1, "alice", 10.0), (2, "bob", 25.5), (3, "alice", 14.5)],
        )
        conn.commit()

    split_path = tmp_path / "test.jsonl"
    rows = [
        {
            "question_id": 101,
            "db_id": "shop",
            "difficulty": "simple",
            "question": "Count total orders.",
            "evidence": "",
            "sql": "SELECT COUNT(*) FROM orders",
            "messages": [
                {"role": "system", "content": "You are a SQL assistant."},
                {"role": "user", "content": "Count total orders."},
                {"role": "assistant", "content": "SELECT COUNT(*) FROM orders"},
            ],
        },
        {
            "question_id": 102,
            "db_id": "shop",
            "difficulty": "moderate",
            "question": "Total spend by alice.",
            "evidence": "",
            "sql": "SELECT SUM(amount) FROM orders WHERE customer = 'alice'",
            "messages": [
                {"role": "system", "content": "You are a SQL assistant."},
                {"role": "user", "content": "Total spend by alice."},
                {
                    "role": "assistant",
                    "content": "SELECT SUM(amount) FROM orders WHERE customer = 'alice'",
                },
            ],
        },
        {
            "question_id": 103,
            "db_id": "shop",
            "difficulty": "challenging",
            "question": "List distinct customers ordered alphabetically.",
            "evidence": "",
            "sql": "SELECT DISTINCT customer FROM orders ORDER BY customer ASC",
            "messages": [
                {"role": "system", "content": "You are a SQL assistant."},
                {"role": "user", "content": "List distinct customers ordered alphabetically."},
                {
                    "role": "assistant",
                    "content": "SELECT DISTINCT customer FROM orders ORDER BY customer ASC",
                },
            ],
        },
    ]
    split_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return split_path, tmp_path / "databases"


class _StubRunner:
    """Deterministic stub runner returning mapped outputs by question_id."""

    def __init__(self, responses: dict[int | str, GenerationOutput]) -> None:
        self._responses = responses

    def generate(self, example: EvalExample) -> GenerationOutput:
        return self._responses[example.question_id]


def test_compute_percentile_interpolates_accurately() -> None:
    """Percentile helper handles empty, single-element, and multi-element inputs."""
    assert compute_percentile([], 95.0) == 0.0
    assert compute_percentile([42.0], 95.0) == 42.0
    assert compute_percentile([10.0, 20.0, 30.0, 40.0], 50.0) == 25.0
    assert round(compute_percentile([100.0, 200.0, 300.0, 400.0], 95.0), 1) == 385.0


def test_evaluate_examples_scores_ex_validity_latency_cost_and_errors(tmp_path: Path) -> None:
    """Runner scores exact matches, valid-but-wrong SQL, schema errors, and API failures."""
    split_path, db_root = _setup_fixture_env(tmp_path)
    examples = load_test_split(split_path)
    assert len(examples) == 3

    runner = _StubRunner(
        {
            # Valid and exact match (fenced output should be cleaned).
            101: GenerationOutput(
                raw_text="```sql\nSELECT COUNT(*) FROM orders;\n```",
                latency_ms=100.0,
                input_tokens=500,
                output_tokens=20,
            ),
            # Valid SQL but wrong result (filters bob instead of alice).
            102: GenerationOutput(
                raw_text="SELECT SUM(amount) FROM orders WHERE customer = 'bob'",
                latency_ms=200.0,
                input_tokens=600,
                output_tokens=30,
            ),
            # Generation error (e.g. API timeout).
            103: GenerationOutput(
                raw_text="",
                latency_ms=400.0,
                input_tokens=700,
                output_tokens=0,
                error="upstream timeout",
            ),
        }
    )

    report = evaluate_examples(
        examples=examples,
        databases_dir=db_root,
        runner=runner,
        run_name="stub-baseline",
        model_name="gpt-4o-mini",
        runner_name="openai",
        split_path=split_path,
    )

    s = report.summary
    assert s.total_queries == 3
    assert s.exact_matches == 1
    assert s.valid_sql_count == 2
    assert s.generation_errors == 1
    assert s.execution_accuracy == round(1 / 3, 4)
    assert s.valid_sql_rate == round(2 / 3, 4)
    assert s.p50_latency_ms == 200.0
    assert s.p95_latency_ms == 380.0
    assert s.total_input_tokens == 1800
    assert s.total_output_tokens == 50
    # gpt-4o-mini pricing: (1800/1e6 * 0.15 + 50/1e6 * 0.60) / 3 * 1000 = 0.10
    assert s.est_cost_per_1k_queries_usd == 0.1
    assert s.error_breakdown == {
        "generation_error": 1,
        ErrorCategory.NONE.value: 1,
        ErrorCategory.WRONG_RESULT.value: 1,
    }
    assert s.by_difficulty["simple"].execution_accuracy == 1.0
    assert s.by_difficulty["moderate"].valid_sql_rate == 1.0
    assert s.by_difficulty["challenging"].valid_sql_rate == 0.0

    rendered = format_summary_table(report)
    assert "stub-baseline" in rendered
    assert "33.33%" in rendered


def test_gold_oracle_and_predictions_file_cli_end_to_end(tmp_path: Path) -> None:
    """CLI works end-to-end with --runner gold and --runner predictions."""
    split_path, db_root = _setup_fixture_env(tmp_path)
    results_dir = tmp_path / "results"

    # 1. Gold oracle sanity check -> 100% EX and 100% Valid SQL.
    oracle_report = evaluate_examples(
        examples=load_test_split(split_path),
        databases_dir=db_root,
        runner=GoldOracleRunner(),
        run_name="gold-oracle",
        model_name="gold",
        runner_name="gold",
        split_path=split_path,
    )
    assert oracle_report.summary.execution_accuracy == 1.0
    assert oracle_report.summary.valid_sql_rate == 1.0

    # 2. Replay predictions JSONL through CLI entrypoint.
    preds_path = tmp_path / "preds.jsonl"
    preds = [
        {"question_id": 101, "pred_sql": "SELECT COUNT(*) FROM orders", "latency_ms": 50.0},
        {"question_id": 102, "pred_sql": "SELECT nope FROM orders", "latency_ms": 60.0},
        {
            "question_id": 103,
            "pred_sql": "SELECT DISTINCT customer FROM orders ORDER BY customer ASC",
            "latency_ms": 70.0,
        },
    ]
    preds_path.write_text("\n".join(json.dumps(p) for p in preds) + "\n", encoding="utf-8")

    replay = PredictionsFileRunner(preds_path)
    assert replay.generate(load_test_split(split_path, limit=1)[0]).raw_text == (
        "SELECT COUNT(*) FROM orders"
    )

    main(
        [
            "--runner",
            "predictions",
            "--predictions-file",
            str(preds_path),
            "--model",
            "qwen2.5-coder-3b-base",
            "--run-name",
            "base-3b-test",
            "--split-path",
            str(split_path),
            "--databases-dir",
            str(db_root),
            "--output-dir",
            str(results_dir),
            "--quiet",
        ]
    )

    saved_path = results_dir / "base-3b-test.json"
    assert saved_path.exists()
    loaded = BenchmarkReport.model_validate_json(saved_path.read_text(encoding="utf-8"))
    assert loaded.summary.exact_matches == 2
    assert loaded.summary.error_breakdown[ErrorCategory.NO_SUCH_COLUMN.value] == 1


def test_summarize_records_empty_list() -> None:
    """Empty record sequences produce zeroed summary metrics without ZeroDivisionError."""
    summary = summarize_records([])
    assert summary.total_queries == 0
    assert summary.execution_accuracy == 0.0
    assert summary.p95_latency_ms == 0.0


def test_load_dotenv_sets_unset_vars_only(tmp_path: Path, monkeypatch) -> None:
    """load_dotenv parses KEY=VALUE lines without overwriting existing env vars."""
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\nGEMINI_API_KEY='AQ.test_key'\nEXISTING_VAR=from_file\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("EXISTING_VAR", "from_env")

    loaded = load_dotenv(env_file)
    assert loaded == {"GEMINI_API_KEY": "AQ.test_key"}
    assert loaded["GEMINI_API_KEY"] == "AQ.test_key"


def test_evaluate_examples_checkpoint_and_resume(tmp_path: Path) -> None:
    """Checkpoint skips previously completed queries and retries generation errors on resume."""
    split_path, db_root = _setup_fixture_env(tmp_path)
    examples = load_test_split(split_path)
    ckpt = tmp_path / "run.partial.jsonl"

    first_runner = _StubRunner(
        {
            101: GenerationOutput(raw_text="SELECT COUNT(*) FROM orders", latency_ms=10.0),
            102: GenerationOutput(raw_text="", latency_ms=20.0, error="429 rate limit"),
            103: GenerationOutput(
                raw_text="SELECT DISTINCT customer FROM orders ORDER BY customer ASC",
                latency_ms=30.0,
            ),
        }
    )
    first = evaluate_examples(
        examples=examples,
        databases_dir=db_root,
        runner=first_runner,
        run_name="ckpt-test",
        model_name="gemini-3.5-flash-lite",
        runner_name="gemini",
        split_path=split_path,
        checkpoint_path=ckpt,
        resume=False,
    )
    assert first.summary.exact_matches == 2
    assert first.summary.generation_errors == 1

    calls: list[int | str] = []

    class _CountingRetryRunner:
        def generate(self, example: EvalExample) -> GenerationOutput:
            calls.append(example.question_id)
            return GenerationOutput(
                raw_text="SELECT SUM(amount) FROM orders WHERE customer = 'alice'",
                latency_ms=15.0,
            )

    resumed = evaluate_examples(
        examples=examples,
        databases_dir=db_root,
        runner=_CountingRetryRunner(),
        run_name="ckpt-test",
        model_name="gemini-3.5-flash-lite",
        runner_name="gemini",
        split_path=split_path,
        checkpoint_path=ckpt,
        resume=True,
    )
    assert calls == [102]
    assert resumed.summary.exact_matches == 3
    assert resumed.summary.generation_errors == 0
