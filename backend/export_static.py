"""Export static JSON snapshots for zero-backend Vercel deployment.

Generates ``eval-summary.json``, ``schemas.json``, and per-database
``replay/<db_id>.json`` snapshots from the local FastAPI app so the React
dashboard works directly as a static site while preserving full side-by-side
SQL diffs and SQLite execution result tables for all locked test queries.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from fastapi.testclient import TestClient

from backend.inference import DEFAULT_MODEL_SPECS, InferenceService
from backend.main import create_app


def normalize_question(question: str) -> str:
    """Normalize a natural-language question for deterministic replay lookup."""
    return " ".join(question.strip().lower().split())


def export_static_demo(
    output_dir: Path,
    *,
    results_dir: Path | None = None,
    raw_dir: Path | None = None,
    databases_dir: Path | None = None,
    inference_service: InferenceService | None = None,
) -> dict[str, int]:
    """Write static demo JSON files into ``output_dir`` and return summary counts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    replay_dir = output_dir / "replay"
    replay_dir.mkdir(parents=True, exist_ok=True)

    app = create_app(
        results_dir=results_dir,
        raw_dir=raw_dir,
        databases_dir=databases_dir,
        inference_service=inference_service,
    )
    client = TestClient(app)

    eval_resp = client.get("/eval-summary")
    eval_resp.raise_for_status()
    eval_payload = eval_resp.json()
    (output_dir / "eval-summary.json").write_text(
        json.dumps(eval_payload, separators=(",", ":"), ensure_ascii=False),
        encoding="utf-8",
    )

    schemas_resp = client.get("/schemas")
    schemas_resp.raise_for_status()
    schemas_payload = schemas_resp.json()
    (output_dir / "schemas.json").write_text(
        json.dumps(schemas_payload, separators=(",", ":"), ensure_ascii=False),
        encoding="utf-8",
    )

    specs = inference_service.specs if inference_service else DEFAULT_MODEL_SPECS
    model_keys = list(specs.keys())
    total_questions = 0
    schemas = schemas_payload.get("schemas", [])

    for schema in schemas:
        db_id = schema["db_id"]
        db_replay: dict[str, object] = {}
        for q in schema.get("sample_questions", []):
            gen_resp = client.post(
                "/generate",
                json={
                    "db_id": db_id,
                    "question": q["question"],
                    "evidence": q.get("evidence", ""),
                    "models": model_keys,
                    "mode": "replay",
                    "gold_sql": q.get("gold_sql"),
                },
            )
            gen_resp.raise_for_status()
            db_replay[normalize_question(q["question"])] = gen_resp.json()
            total_questions += 1

        (replay_dir / f"{db_id}.json").write_text(
            json.dumps(db_replay, separators=(",", ":"), ensure_ascii=False),
            encoding="utf-8",
        )

    return {
        "models": len(eval_payload.get("models", [])),
        "schemas": len(schemas),
        "questions": total_questions,
    }


def main() -> None:
    """CLI entrypoint for generating ``frontend/public/demo``."""
    parser = argparse.ArgumentParser(description="Export static QueryForge demo snapshots.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("frontend/public/demo"),
        help="Target directory for static JSON snapshots.",
    )
    args = parser.parse_args()
    counts = export_static_demo(args.output_dir)
    print(
        f"Exported static demo to {args.output_dir}: "
        f"{counts['models']} models, {counts['schemas']} schemas, {counts['questions']} queries"
    )


if __name__ == "__main__":
    main()
