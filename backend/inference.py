"""Inference orchestration for QueryForge FastAPI serving.

Supports fast deterministic replay from tracked benchmark reports as well as
live local (Apple MPS / CUDA + PEFT LoRA) and Frontier API SQL generation.
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from data.prepare_dataset import SYSTEM_PROMPT, format_user_prompt
from eval.run_eval import (
    BenchmarkReport,
    EvalExample,
    GeminiRunner,
    HuggingFaceRunner,
    OpenAICompatibleRunner,
    load_dotenv,
)

InferenceMode = Literal["auto", "replay", "live"]


@dataclass(frozen=True)
class ModelSpec:
    """Descriptor for a selectable Text-to-SQL model in the playground."""

    key: str
    label: str
    model_id: str
    runner_kind: Literal["hf", "gemini", "openai"]
    adapter_path: str | None = None
    report_filename: str = ""


DEFAULT_MODEL_SPECS: dict[str, ModelSpec] = {
    "qlora_v2": ModelSpec(
        key="qlora_v2",
        label="QueryForge 3B (QLoRA v2)",
        model_id="Qwen/Qwen2.5-Coder-3B-Instruct",
        runner_kind="hf",
        adapter_path="abhinavkhanna/queryforge-qwen2.5-coder-3b-qlora-v2",
        report_filename="queryforge-qlora-v2.json",
    ),
    "qlora_v1": ModelSpec(
        key="qlora_v1",
        label="QueryForge 3B (QLoRA v1)",
        model_id="Qwen/Qwen2.5-Coder-3B-Instruct",
        runner_kind="hf",
        adapter_path="abhinavkhanna/queryforge-qwen2.5-coder-3b-qlora",
        report_filename="queryforge-qlora-v1.json",
    ),
    "base_3b": ModelSpec(
        key="base_3b",
        label="Qwen2.5-Coder-3B (Untuned Base)",
        model_id="Qwen/Qwen2.5-Coder-3B-Instruct",
        runner_kind="hf",
        adapter_path=None,
        report_filename="base-qwen2.5-coder-3b.json",
    ),
    "frontier": ModelSpec(
        key="frontier",
        label="Frontier API (gemini-3.5-flash-lite)",
        model_id="gemini-3.5-flash-lite",
        runner_kind="gemini",
        adapter_path=None,
        report_filename="frontier-gemini-3.5-flash-lite.json",
    ),
}


class ModelPrediction(BaseModel):
    """Single model generation response returned by ``InferenceService``."""

    model_key: str
    model_label: str
    sql: str = ""
    gen_latency_ms: float = Field(ge=0.0)
    source: Literal["replay", "live"]
    error: str | None = None


def _normalize_question_key(db_id: str, question: str) -> tuple[str, str]:
    """Normalize (db_id, question) for deterministic replay matching."""
    return db_id.strip().lower(), " ".join(question.strip().lower().split())


class ReplayIndex:
    """In-memory index of pre-computed predictions from ``eval/results/*.json``."""

    def __init__(self, results_dir: Path, specs: dict[str, ModelSpec]) -> None:
        self._by_model_and_question: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
        self._sample_questions_by_db: dict[str, list[dict[str, Any]]] = {}
        self._load(results_dir, specs)

    def _load(self, results_dir: Path, specs: dict[str, ModelSpec]) -> None:
        if not results_dir.exists():
            return

        seen_samples: set[tuple[str, str]] = set()
        for key, spec in specs.items():
            if not spec.report_filename:
                continue
            report_path = results_dir / spec.report_filename
            if not report_path.exists():
                continue
            report = BenchmarkReport.model_validate_json(report_path.read_text(encoding="utf-8"))
            lookup: dict[tuple[str, str], dict[str, Any]] = {}
            for rec in report.records:
                q_key = _normalize_question_key(rec.db_id, rec.question)
                lookup[q_key] = {
                    "sql": rec.pred_sql,
                    "gen_latency_ms": rec.gen_latency_ms,
                    "error": rec.error_reason if rec.error_category == "generation_error" else None,
                }
                if key == "qlora_v2" or q_key not in seen_samples:
                    seen_samples.add(q_key)
                    if key == "qlora_v2" or "qlora_v2" not in specs:
                        self._sample_questions_by_db.setdefault(rec.db_id, []).append(
                            {
                                "question_id": rec.question_id,
                                "difficulty": rec.difficulty,
                                "question": rec.question,
                                "evidence": rec.evidence,
                                "gold_sql": rec.gold_sql,
                            }
                        )
            self._by_model_and_question[key] = lookup

        # Fallback if qlora_v2 report wasn't present during isolated tests.
        if not self._sample_questions_by_db:
            for key in specs:
                report_path = results_dir / specs[key].report_filename
                if not report_path.exists():
                    continue
                data = json.loads(report_path.read_text(encoding="utf-8"))
                for rec in data.get("records", []):
                    self._sample_questions_by_db.setdefault(rec["db_id"], []).append(
                        {
                            "question_id": rec["question_id"],
                            "difficulty": rec["difficulty"],
                            "question": rec["question"],
                            "evidence": rec.get("evidence", ""),
                            "gold_sql": rec["gold_sql"],
                        }
                    )
                break

    def lookup(self, model_key: str, db_id: str, question: str) -> dict[str, Any] | None:
        """Return cached SQL and latency if ``(db_id, question)`` exists in the report."""
        table = self._by_model_and_question.get(model_key)
        if not table:
            return None
        return table.get(_normalize_question_key(db_id, question))

    def sample_questions(self, db_id: str) -> list[dict[str, Any]]:
        """Return locked test-set sample questions for ``db_id``."""
        return list(self._sample_questions_by_db.get(db_id, []))

    def known_db_ids(self) -> list[str]:
        """Return sorted database IDs discovered across tracked evaluation reports."""
        return sorted(self._sample_questions_by_db)


class InferenceService:
    """Lazy-cached Text-to-SQL inference service with replay and live backends."""

    def __init__(
        self,
        results_dir: Path = Path("eval/results"),
        specs: dict[str, ModelSpec] | None = None,
        default_mode: InferenceMode | None = None,
    ) -> None:
        load_dotenv()
        self.results_dir = results_dir
        self.specs = dict(specs or DEFAULT_MODEL_SPECS)
        adapter_override = os.environ.get("HF_ADAPTER_REPO", "").strip()
        if adapter_override and "qlora_v2" in self.specs:
            v2 = self.specs["qlora_v2"]
            self.specs["qlora_v2"] = ModelSpec(
                key=v2.key,
                label=v2.label,
                model_id=v2.model_id,
                runner_kind=v2.runner_kind,
                adapter_path=adapter_override,
                report_filename=v2.report_filename,
            )

        env_mode = os.environ.get("QUERYFORGE_INFERENCE_MODE", "auto").strip().lower()
        resolved_mode = default_mode or (
            env_mode if env_mode in {"auto", "replay", "live"} else "auto"
        )
        self.default_mode: InferenceMode = resolved_mode  # type: ignore[assignment]
        self.replay = ReplayIndex(results_dir=results_dir, specs=self.specs)
        self._runners: dict[str, Any] = {}
        self._lock = threading.Lock()

    def loaded_model_keys(self) -> list[str]:
        """Return keys of live inference runners currently loaded in memory."""
        with self._lock:
            return sorted(self._runners)

    def _get_live_runner(self, spec: ModelSpec) -> Any:
        """Lazily instantiate and cache a live runner for ``spec``."""
        with self._lock:
            if spec.key in self._runners:
                return self._runners[spec.key]

        if spec.runner_kind == "gemini":
            runner: Any = GeminiRunner(model=spec.model_id, max_tokens=1024, max_retries=2)
        elif spec.runner_kind == "openai":
            runner = OpenAICompatibleRunner(model=spec.model_id, max_tokens=512)
        elif spec.runner_kind == "hf":
            runner = HuggingFaceRunner(
                model=spec.model_id,
                adapter_path=spec.adapter_path,
                load_in_4bit=False,
                max_tokens=256,
            )
        else:
            raise ValueError(f"Unsupported runner_kind: {spec.runner_kind}")

        with self._lock:
            self._runners[spec.key] = runner
        return runner

    def generate(
        self,
        *,
        model_key: str,
        db_id: str,
        schema_text: str,
        question: str,
        evidence: str = "",
        mode: InferenceMode | None = None,
    ) -> ModelPrediction:
        """Generate SQL for ``question`` using replay cache and/or live model runner."""
        if model_key not in self.specs:
            raise KeyError(f"Unknown model key '{model_key}'.")

        spec = self.specs[model_key]
        effective_mode = mode or self.default_mode

        if effective_mode in {"auto", "replay"}:
            cached = self.replay.lookup(model_key, db_id, question)
            if cached is not None:
                return ModelPrediction(
                    model_key=spec.key,
                    model_label=spec.label,
                    sql=str(cached["sql"]),
                    gen_latency_ms=float(cached["gen_latency_ms"]),
                    source="replay",
                    error=cached["error"],
                )
            if effective_mode == "replay":
                return ModelPrediction(
                    model_key=spec.key,
                    model_label=spec.label,
                    sql="",
                    gen_latency_ms=0.0,
                    source="replay",
                    error=(
                        "No replay entry found for this question; switch mode to 'auto' or 'live'."
                    ),
                )

        user_prompt = format_user_prompt(
            db_id=db_id,
            schema_text=schema_text,
            question=question,
            evidence=evidence,
        )
        example = EvalExample(
            question_id="playground",
            db_id=db_id,
            difficulty="custom",
            question=question,
            evidence=evidence,
            sql="",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )

        try:
            runner = self._get_live_runner(spec)
            out = runner.generate(example)
            return ModelPrediction(
                model_key=spec.key,
                model_label=spec.label,
                sql=out.raw_text,
                gen_latency_ms=round(out.latency_ms, 2),
                source="live",
                error=out.error,
            )
        except Exception as exc:  # noqa: BLE001
            return ModelPrediction(
                model_key=spec.key,
                model_label=spec.label,
                sql="",
                gen_latency_ms=0.0,
                source="live",
                error=str(exc),
            )
