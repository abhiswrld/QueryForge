"""Benchmark runner for Base 3B, QueryForge QLoRA, and Frontier API models.

Loads a prepared ChatML JSONL split (default: ``data/splits/test.jsonl``),
generates SQL via a pluggable model runner, scores every query inside the
read-only SQLite sandbox (``eval/sandbox.py``), and writes structured JSON
benchmark reports (EX, Valid SQL rate, p95 latency, cost/1K, error breakdown)
to ``eval/results/``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import Counter
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

from data.download_bird import DEFAULT_RAW_DIR, discover_bird_layout
from eval.sandbox import (
    ComparisonResult,
    ErrorCategory,
    ExecutionResult,
    clean_sql,
    compare_results,
    execute_readonly,
)

DEFAULT_TEST_SPLIT = Path("data/splits/test.jsonl")
DEFAULT_RESULTS_DIR = Path("eval/results")

# Published per-1M-token USD pricing (input, output) for common baselines.
DEFAULT_MODEL_PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "claude-3-5-haiku-latest": (0.80, 4.00),
    "claude-sonnet-4-20250514": (3.00, 15.00),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.5-flash": (1.50, 9.00),
    "gemini-3-flash-preview": (0.50, 3.00),
}


class EvalExample(BaseModel):
    """Single evaluation item loaded from ``data/splits/test.jsonl``."""

    question_id: int | str
    db_id: str
    difficulty: str = "unknown"
    question: str
    evidence: str = ""
    sql: str
    messages: list[dict[str, str]]


class GenerationOutput(BaseModel):
    """Raw SQL generation output and telemetry from a model runner."""

    raw_text: str = ""
    latency_ms: float = Field(ge=0.0)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    error: str | None = None


class PerQueryEvalRecord(BaseModel):
    """Detailed per-query evaluation record stored for Phase 4 error analysis."""

    question_id: int | str
    db_id: str
    difficulty: str
    question: str
    evidence: str = ""
    gold_sql: str
    pred_sql: str
    exact_match: bool
    pred_valid: bool
    error_category: str
    error_reason: str | None = None
    gen_latency_ms: float = Field(ge=0.0)
    exec_latency_ms: float = Field(ge=0.0)
    input_tokens: int | None = None
    output_tokens: int | None = None


class DifficultyMetrics(BaseModel):
    """Aggregated accuracy and validity metrics for a single difficulty slice."""

    count: int = Field(ge=0)
    exact_matches: int = Field(ge=0)
    valid_sql_count: int = Field(ge=0)
    execution_accuracy: float = Field(ge=0.0, le=1.0)
    valid_sql_rate: float = Field(ge=0.0, le=1.0)


class BenchmarkSummary(BaseModel):
    """Top-level aggregate metrics for a benchmark run."""

    total_queries: int = Field(ge=0)
    exact_matches: int = Field(ge=0)
    valid_sql_count: int = Field(ge=0)
    generation_errors: int = Field(ge=0)
    execution_accuracy: float = Field(ge=0.0, le=1.0)
    valid_sql_rate: float = Field(ge=0.0, le=1.0)
    p50_latency_ms: float = Field(ge=0.0)
    p95_latency_ms: float = Field(ge=0.0)
    mean_latency_ms: float = Field(ge=0.0)
    mean_exec_latency_ms: float = Field(ge=0.0)
    total_input_tokens: int = Field(ge=0)
    total_output_tokens: int = Field(ge=0)
    est_cost_per_1k_queries_usd: float = Field(ge=0.0)
    by_difficulty: dict[str, DifficultyMetrics] = Field(default_factory=dict)
    error_breakdown: dict[str, int] = Field(default_factory=dict)


class BenchmarkReport(BaseModel):
    """Complete serializable benchmark output written to ``eval/results/``."""

    run_name: str
    model_name: str
    runner: str
    adapter_path: str | None = None
    split_path: str
    created_at_utc: str
    timeout_s: float = Field(gt=0.0)
    summary: BenchmarkSummary
    records: list[PerQueryEvalRecord] = Field(default_factory=list)


class ModelRunner(Protocol):
    """Interface for Text-to-SQL inference backends evaluated by ``run_eval``."""

    def generate(self, example: EvalExample) -> GenerationOutput:
        """Generate a SQL prediction given a ``EvalExample``."""
        ...


def load_dotenv(dotenv_path: Path = Path(".env")) -> dict[str, str]:
    """Load KEY=VALUE pairs from ``dotenv_path`` into ``os.environ`` if unset."""
    if not dotenv_path.exists():
        return {}
    loaded: dict[str, str] = {}
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value
            loaded[key] = value
    return loaded


def _prompt_messages(example: EvalExample) -> list[dict[str, str]]:
    """Return only system + user messages (stripping any gold assistant turn)."""
    return [m for m in example.messages if m.get("role") != "assistant"]


def load_test_split(split_path: Path, limit: int | None = None) -> list[EvalExample]:
    """Load ChatML JSONL test examples from ``split_path``."""
    if not split_path.exists():
        raise FileNotFoundError(
            f"Test split not found: {split_path}. Run data/prepare_dataset.py first."
        )
    examples: list[EvalExample] = []
    with split_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            payload = json.loads(stripped)
            if payload.get("question_id") is None:
                payload["question_id"] = line_no - 1
            examples.append(EvalExample.model_validate(payload))
            if limit is not None and len(examples) >= limit:
                break
    return examples


def resolve_db_path(databases_dir: Path, db_id: str) -> Path:
    """Resolve ``<databases_dir>/<db_id>/<db_id>.sqlite`` cleanly."""
    direct = databases_dir / db_id / f"{db_id}.sqlite"
    if direct.exists():
        return direct
    matches = list(databases_dir.rglob(f"{db_id}.sqlite"))
    if matches:
        return matches[0]
    raise FileNotFoundError(f"SQLite database '{db_id}.sqlite' not found under {databases_dir}")


def resolve_databases_dir(databases_dir: Path | None, raw_dir: Path) -> Path:
    """Determine the SQLite databases directory from explicit arg or BIRD layout."""
    if databases_dir is not None:
        if not databases_dir.exists():
            raise FileNotFoundError(f"Databases directory does not exist: {databases_dir}")
        return databases_dir
    layout = discover_bird_layout(raw_dir)
    if layout.dev_databases_dir is not None:
        return layout.dev_databases_dir
    if layout.train_databases_dir is not None:
        return layout.train_databases_dir
    raise FileNotFoundError(
        f"Could not locate BIRD dev_databases under {raw_dir}. Pass --databases-dir explicitly."
    )


def compute_percentile(values: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile ``pct`` in [0, 100] over ``values``."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return float(ordered[lo])
    frac = rank - lo
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


def resolve_token_pricing(
    model_name: str,
    input_cost_per_1m: float | None = None,
    output_cost_per_1m: float | None = None,
) -> tuple[float, float]:
    """Return (input_usd_per_1m, output_usd_per_1m) from overrides or model defaults."""
    default_in, default_out = DEFAULT_MODEL_PRICING_USD_PER_1M.get(model_name, (0.0, 0.0))
    return (
        default_in if input_cost_per_1m is None else input_cost_per_1m,
        default_out if output_cost_per_1m is None else output_cost_per_1m,
    )


def summarize_records(
    records: Sequence[PerQueryEvalRecord],
    input_cost_per_1m: float = 0.0,
    output_cost_per_1m: float = 0.0,
) -> BenchmarkSummary:
    """Aggregate execution accuracy, validity, latency percentiles, and error taxonomy."""
    total = len(records)
    if total == 0:
        return BenchmarkSummary(
            total_queries=0,
            exact_matches=0,
            valid_sql_count=0,
            generation_errors=0,
            execution_accuracy=0.0,
            valid_sql_rate=0.0,
            p50_latency_ms=0.0,
            p95_latency_ms=0.0,
            mean_latency_ms=0.0,
            mean_exec_latency_ms=0.0,
            total_input_tokens=0,
            total_output_tokens=0,
            est_cost_per_1k_queries_usd=0.0,
        )

    exact_matches = sum(1 for r in records if r.exact_match)
    valid_sql_count = sum(1 for r in records if r.pred_valid)
    generation_errors = sum(1 for r in records if r.error_category == "generation_error")

    gen_latencies = [r.gen_latency_ms for r in records]
    exec_latencies = [r.exec_latency_ms for r in records]
    total_in_tokens = sum(r.input_tokens or 0 for r in records)
    total_out_tokens = sum(r.output_tokens or 0 for r in records)

    total_cost_usd = (total_in_tokens / 1_000_000.0) * input_cost_per_1m + (
        total_out_tokens / 1_000_000.0
    ) * output_cost_per_1m
    cost_per_1k = (total_cost_usd / total) * 1000.0

    by_diff_buckets: dict[str, list[PerQueryEvalRecord]] = {}
    error_counts: Counter[str] = Counter()
    for rec in records:
        by_diff_buckets.setdefault(rec.difficulty, []).append(rec)
        error_counts[rec.error_category] += 1

    by_difficulty = {
        diff: DifficultyMetrics(
            count=len(items),
            exact_matches=sum(1 for i in items if i.exact_match),
            valid_sql_count=sum(1 for i in items if i.pred_valid),
            execution_accuracy=round(sum(1 for i in items if i.exact_match) / len(items), 4),
            valid_sql_rate=round(sum(1 for i in items if i.pred_valid) / len(items), 4),
        )
        for diff, items in sorted(by_diff_buckets.items())
    }

    return BenchmarkSummary(
        total_queries=total,
        exact_matches=exact_matches,
        valid_sql_count=valid_sql_count,
        generation_errors=generation_errors,
        execution_accuracy=round(exact_matches / total, 4),
        valid_sql_rate=round(valid_sql_count / total, 4),
        p50_latency_ms=round(compute_percentile(gen_latencies, 50.0), 2),
        p95_latency_ms=round(compute_percentile(gen_latencies, 95.0), 2),
        mean_latency_ms=round(sum(gen_latencies) / total, 2),
        mean_exec_latency_ms=round(sum(exec_latencies) / total, 2),
        total_input_tokens=total_in_tokens,
        total_output_tokens=total_out_tokens,
        est_cost_per_1k_queries_usd=round(cost_per_1k, 4),
        by_difficulty=by_difficulty,
        error_breakdown=dict(sorted(error_counts.items())),
    )


class OpenAICompatibleRunner:
    """Runner targeting OpenAI or any OpenAI-compatible HTTP endpoint (vLLM/Ollama/etc.)."""

    def __init__(
        self,
        model: str,
        base_url: str | None = None,
        api_key: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        max_tokens: int = 512,
        temperature: float = 0.0,
        request_timeout_s: float = 60.0,
    ) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(
                "openai package is required for OpenAICompatibleRunner. "
                "Install with: uv sync --extra eval"
            ) from exc

        resolved_key = api_key or os.environ.get(api_key_env)
        if not resolved_key and base_url is None:
            raise ValueError(
                f"Missing API key in environment variable '{api_key_env}' for model '{model}'."
            )
        # Local OpenAI-compatible servers (vLLM/Ollama) accept a placeholder token.
        client_kwargs: dict[str, Any] = {
            "api_key": resolved_key or "local-no-key-required",
            "timeout": request_timeout_s,
        }
        if base_url:
            client_kwargs["base_url"] = base_url

        self._client = OpenAI(**client_kwargs)
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature

    def generate(self, example: EvalExample) -> GenerationOutput:
        """Call chat.completions and return SQL text plus latency and token usage."""
        t0 = time.perf_counter()
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=_prompt_messages(example),  # type: ignore[arg-type]
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0
            choice = response.choices[0].message.content or ""
            usage = response.usage
            return GenerationOutput(
                raw_text=choice,
                latency_ms=latency_ms,
                input_tokens=getattr(usage, "prompt_tokens", None) if usage else None,
                output_tokens=getattr(usage, "completion_tokens", None) if usage else None,
            )
        except Exception as exc:  # noqa: BLE001
            return GenerationOutput(
                raw_text="",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                error=str(exc),
            )


def _post_json_with_retries(
    client: Any,
    url: str,
    payload: dict[str, Any],
    *,
    params: dict[str, Any] | None = None,
    max_retries: int = 4,
) -> dict[str, Any]:
    """POST JSON with bounded exponential backoff on 429/5xx rate-limit responses."""
    import httpx

    retryable_codes = {429, 502, 503, 504}
    for attempt in range(max_retries + 1):
        try:
            resp = client.post(url, params=params, json=payload)
            if resp.status_code in retryable_codes and attempt < max_retries:
                retry_after = resp.headers.get("Retry-After")
                try:
                    wait_s = float(retry_after) if retry_after else min(30.0, 2.0**attempt)
                except ValueError:
                    wait_s = min(30.0, 2.0**attempt)
                time.sleep(max(0.5, wait_s))
                continue
            resp.raise_for_status()
            return dict(resp.json())
        except (httpx.TimeoutException, httpx.TransportError):
            if attempt >= max_retries:
                raise
            time.sleep(min(30.0, 2.0**attempt))
    raise RuntimeError("Exhausted HTTP retries unexpectedly.")


class AnthropicRunner:
    """Runner targeting Anthropic's Messages API over HTTPX."""

    API_URL = "https://api.anthropic.com/v1/messages"

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        api_key_env: str = "ANTHROPIC_API_KEY",
        max_tokens: int = 512,
        temperature: float = 0.0,
        request_timeout_s: float = 60.0,
        max_retries: int = 4,
    ) -> None:
        try:
            import httpx
        except ImportError as exc:
            raise ImportError(
                "httpx is required for AnthropicRunner. Install with: uv sync --extra eval"
            ) from exc

        resolved_key = api_key or os.environ.get(api_key_env)
        if not resolved_key:
            raise ValueError(f"Missing Anthropic API key in '{api_key_env}'.")
        self._client = httpx.Client(
            timeout=request_timeout_s,
            headers={
                "x-api-key": resolved_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
        )
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.max_retries = max_retries

    def generate(self, example: EvalExample) -> GenerationOutput:
        """Send a single Anthropic Messages request and parse text + usage."""
        prompt_msgs = _prompt_messages(example)
        system_parts = [m["content"] for m in prompt_msgs if m["role"] == "system"]
        user_msgs = [m for m in prompt_msgs if m["role"] != "system"]
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "messages": user_msgs,
        }
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)

        t0 = time.perf_counter()
        try:
            data = _post_json_with_retries(
                self._client,
                self.API_URL,
                payload,
                max_retries=self.max_retries,
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0
            blocks = data.get("content", [])
            text = "\n".join(b.get("text", "") for b in blocks if b.get("type") == "text")
            usage = data.get("usage") or {}
            return GenerationOutput(
                raw_text=text,
                latency_ms=latency_ms,
                input_tokens=usage.get("input_tokens"),
                output_tokens=usage.get("output_tokens"),
            )
        except Exception as exc:  # noqa: BLE001
            return GenerationOutput(
                raw_text="",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                error=str(exc),
            )


class GeminiRunner:
    """Runner targeting Google Gemini REST generateContent API over HTTPX."""

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        api_key_env: str = "GEMINI_API_KEY",
        max_tokens: int = 1024,
        temperature: float = 0.0,
        request_timeout_s: float = 60.0,
        max_retries: int = 4,
        thinking_budget: int | None = None,
    ) -> None:
        try:
            import httpx
        except ImportError as exc:
            raise ImportError(
                "httpx is required for GeminiRunner. Install with: uv sync --extra eval"
            ) from exc

        resolved_key = api_key or os.environ.get(api_key_env)
        if not resolved_key:
            raise ValueError(f"Missing Gemini API key in '{api_key_env}'.")
        self._client = httpx.Client(timeout=request_timeout_s)
        self._api_key = resolved_key
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.max_retries = max_retries
        self.thinking_budget = thinking_budget

    def generate(self, example: EvalExample) -> GenerationOutput:
        """Send a Gemini generateContent request and return SQL + token telemetry."""
        prompt_msgs = _prompt_messages(example)
        system_parts = [m["content"] for m in prompt_msgs if m["role"] == "system"]
        contents = [
            {
                "role": "model" if m["role"] == "assistant" else "user",
                "parts": [{"text": m["content"]}],
            }
            for m in prompt_msgs
            if m["role"] != "system"
        ]
        gen_config: dict[str, Any] = {
            "temperature": self.temperature,
            "maxOutputTokens": self.max_tokens,
        }
        if self.thinking_budget is not None:
            gen_config["thinkingConfig"] = {"thinkingBudget": self.thinking_budget}

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": gen_config,
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}

        url = f"{self.BASE_URL}/{self.model}:generateContent"
        t0 = time.perf_counter()
        try:
            data = _post_json_with_retries(
                self._client,
                url,
                payload,
                params={"key": self._api_key},
                max_retries=self.max_retries,
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0
            candidates = data.get("candidates") or []
            parts = (candidates[0].get("content") or {}).get("parts") or [] if candidates else []
            text = "\n".join(p.get("text", "") for p in parts if not p.get("thought"))
            usage = data.get("usageMetadata") or {}
            cand_tokens = usage.get("candidatesTokenCount")
            thought_tokens = usage.get("thoughtsTokenCount") or 0
            out_tokens = (cand_tokens + thought_tokens) if cand_tokens is not None else None
            return GenerationOutput(
                raw_text=text,
                latency_ms=latency_ms,
                input_tokens=usage.get("promptTokenCount"),
                output_tokens=out_tokens,
            )
        except Exception as exc:  # noqa: BLE001
            return GenerationOutput(
                raw_text="",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                error=str(exc),
            )


class HuggingFaceRunner:
    """Local PyTorch + Transformers (+ optional PEFT LoRA) inference runner."""

    def __init__(
        self,
        model: str,
        adapter_path: str | None = None,
        load_in_4bit: bool = False,
        max_tokens: int = 512,
    ) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "torch and transformers are required for HuggingFaceRunner. "
                "Install with: pip install -e '.[train,eval]'"
            ) from exc

        self._torch = torch
        self.max_tokens = max_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model)

        use_mps = (
            not load_in_4bit and not torch.cuda.is_available() and torch.backends.mps.is_available()
        )
        model_kwargs: dict[str, Any] = {} if use_mps else {"device_map": "auto"}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
        elif torch.cuda.is_available() or use_mps:
            model_kwargs["torch_dtype"] = torch.float16

        base_model = AutoModelForCausalLM.from_pretrained(model, **model_kwargs)
        if use_mps:
            base_model = base_model.to("mps")
        if adapter_path:
            try:
                from peft import PeftModel
            except ImportError as exc:
                raise ImportError("peft is required when --adapter-path is provided.") from exc
            base_model = PeftModel.from_pretrained(base_model, adapter_path)
            if not load_in_4bit:
                base_model = base_model.merge_and_unload()

        base_model.eval()
        if hasattr(base_model, "generation_config"):
            base_model.generation_config.temperature = None
            base_model.generation_config.top_p = None
            base_model.generation_config.top_k = None
        self.model = base_model

    def generate(self, example: EvalExample) -> GenerationOutput:
        """Run greedy decoding for a single example and return SQL + token counts."""
        prompt_text = self.tokenizer.apply_chat_template(
            _prompt_messages(example),
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(prompt_text, return_tensors="pt").to(self.model.device)
        prompt_len = int(inputs["input_ids"].shape[1])

        t0 = time.perf_counter()
        try:
            with self._torch.no_grad():
                output_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            latency_ms = (time.perf_counter() - t0) * 1000.0
            gen_ids = output_ids[0][prompt_len:]
            decoded = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
            return GenerationOutput(
                raw_text=decoded,
                latency_ms=latency_ms,
                input_tokens=prompt_len,
                output_tokens=int(gen_ids.shape[0]),
            )
        except Exception as exc:  # noqa: BLE001
            return GenerationOutput(
                raw_text="",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                error=str(exc),
            )


class PredictionsFileRunner:
    """Replay pre-generated SQL predictions from a JSONL file (keyed by ``question_id``)."""

    def __init__(self, predictions_path: Path) -> None:
        if not predictions_path.exists():
            raise FileNotFoundError(f"Predictions file not found: {predictions_path}")
        self._by_id: dict[str, GenerationOutput] = {}
        self._by_index: list[GenerationOutput] = []
        with predictions_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                item = json.loads(stripped)
                out = GenerationOutput(
                    raw_text=str(item.get("pred_sql") or item.get("raw_text") or ""),
                    latency_ms=float(item.get("gen_latency_ms") or item.get("latency_ms") or 0.0),
                    input_tokens=item.get("input_tokens"),
                    output_tokens=item.get("output_tokens"),
                    error=item.get("error"),
                )
                if item.get("question_id") is not None:
                    self._by_id[str(item["question_id"])] = out
                self._by_index.append(out)
        self._cursor = 0

    def generate(self, example: EvalExample) -> GenerationOutput:
        """Look up pre-generated SQL by ``question_id`` or positional fallback."""
        qid = str(example.question_id)
        if qid in self._by_id:
            return self._by_id[qid]
        if self._cursor < len(self._by_index):
            out = self._by_index[self._cursor]
            self._cursor += 1
            return out
        return GenerationOutput(
            raw_text="",
            latency_ms=0.0,
            error=f"No prediction found for question_id={qid}",
        )


class GoldOracleRunner:
    """Sanity-check runner that emits the ground-truth SQL query."""

    def generate(self, example: EvalExample) -> GenerationOutput:
        """Return ``example.sql`` directly with zero generation latency."""
        return GenerationOutput(raw_text=example.sql, latency_ms=0.0)


def evaluate_examples(
    examples: Sequence[EvalExample],
    databases_dir: Path,
    runner: ModelRunner,
    run_name: str,
    model_name: str,
    runner_name: str,
    split_path: Path,
    adapter_path: str | None = None,
    timeout_s: float = 3.0,
    max_rows: int = 100_000,
    input_cost_per_1m: float | None = None,
    output_cost_per_1m: float | None = None,
    request_delay_s: float = 0.0,
    checkpoint_path: Path | None = None,
    resume: bool = False,
    progress_callback: Callable[[int, int, PerQueryEvalRecord], None] | None = None,
) -> BenchmarkReport:
    """Run ``runner`` over ``examples``, execute against SQLite, and score EX."""
    gold_cache: dict[tuple[str, str], ExecutionResult] = {}
    records_by_id: dict[str, PerQueryEvalRecord] = {}
    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        if resume and checkpoint_path.exists():
            for raw_line in checkpoint_path.read_text(encoding="utf-8").splitlines():
                stripped = raw_line.strip()
                if not stripped:
                    continue
                rec = PerQueryEvalRecord.model_validate_json(stripped)
                if rec.error_category != "generation_error":
                    records_by_id[str(rec.question_id)] = rec
        elif not resume and checkpoint_path.exists():
            checkpoint_path.unlink()

    records: list[PerQueryEvalRecord] = []
    total = len(examples)

    for idx, ex in enumerate(examples, start=1):
        qid = str(ex.question_id)
        if qid in records_by_id:
            record = records_by_id[qid]
            records.append(record)
            if progress_callback is not None:
                progress_callback(idx, total, record)
            continue

        db_path = resolve_db_path(databases_dir, ex.db_id)
        cache_key = (ex.db_id, ex.sql)
        if cache_key not in gold_cache:
            gold_cache[cache_key] = execute_readonly(
                db_path=db_path,
                sql=ex.sql,
                timeout_s=timeout_s,
                max_rows=max_rows,
            )
        gold_res = gold_cache[cache_key]

        gen = runner.generate(ex)
        pred_sql = clean_sql(gen.raw_text) if gen.raw_text else ""

        if gen.error is not None:
            record = PerQueryEvalRecord(
                question_id=ex.question_id,
                db_id=ex.db_id,
                difficulty=ex.difficulty,
                question=ex.question,
                evidence=ex.evidence,
                gold_sql=ex.sql,
                pred_sql=pred_sql,
                exact_match=False,
                pred_valid=False,
                error_category="generation_error",
                error_reason=gen.error,
                gen_latency_ms=round(gen.latency_ms, 2),
                exec_latency_ms=0.0,
                input_tokens=gen.input_tokens,
                output_tokens=gen.output_tokens,
            )
        else:
            pred_res = execute_readonly(
                db_path=db_path,
                sql=pred_sql,
                timeout_s=timeout_s,
                max_rows=max_rows,
            )
            comparison: ComparisonResult = compare_results(
                gold_sql=ex.sql,
                gold_result=gold_res,
                pred_result=pred_res,
            )
            record = PerQueryEvalRecord(
                question_id=ex.question_id,
                db_id=ex.db_id,
                difficulty=ex.difficulty,
                question=ex.question,
                evidence=ex.evidence,
                gold_sql=ex.sql,
                pred_sql=pred_sql,
                exact_match=comparison.exact_match,
                pred_valid=pred_res.success,
                error_category=str(comparison.error_category),
                error_reason=comparison.reason,
                gen_latency_ms=round(gen.latency_ms, 2),
                exec_latency_ms=round(pred_res.latency_ms, 2),
                input_tokens=gen.input_tokens,
                output_tokens=gen.output_tokens,
            )

        records.append(record)
        if checkpoint_path is not None and record.error_category != "generation_error":
            with checkpoint_path.open("a", encoding="utf-8") as ckpt_fh:
                ckpt_fh.write(record.model_dump_json() + "\n")
        if progress_callback is not None:
            progress_callback(idx, total, record)
        if request_delay_s > 0 and idx < total:
            time.sleep(request_delay_s)

    cost_in, cost_out = resolve_token_pricing(
        model_name=model_name,
        input_cost_per_1m=input_cost_per_1m,
        output_cost_per_1m=output_cost_per_1m,
    )
    summary = summarize_records(
        records,
        input_cost_per_1m=cost_in,
        output_cost_per_1m=cost_out,
    )
    return BenchmarkReport(
        run_name=run_name,
        model_name=model_name,
        runner=runner_name,
        adapter_path=adapter_path,
        split_path=str(split_path),
        created_at_utc=datetime.now(UTC).isoformat(),
        timeout_s=timeout_s,
        summary=summary,
        records=records,
    )


def save_report(report: BenchmarkReport, output_path: Path) -> Path:
    """Persist ``BenchmarkReport`` as formatted UTF-8 JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return output_path


def format_summary_table(report: BenchmarkReport) -> str:
    """Render a compact human-readable benchmark summary for CLI output."""
    s = report.summary
    lines = [
        f"Run: {report.run_name} | Model: {report.model_name} ({report.runner})",
        (
            f"EX: {s.execution_accuracy * 100:.2f}% ({s.exact_matches}/{s.total_queries}) | "
            f"Valid SQL: {s.valid_sql_rate * 100:.2f}% ({s.valid_sql_count}/{s.total_queries}) | "
            f"p50/p95 Latency: {s.p50_latency_ms:.1f}/{s.p95_latency_ms:.1f} ms | "
            f"Est. $/1K: ${s.est_cost_per_1k_queries_usd:.4f}"
        ),
    ]
    if s.by_difficulty:
        diff_parts = [
            f"{k}: {v.execution_accuracy * 100:.1f}% ({v.exact_matches}/{v.count})"
            for k, v in s.by_difficulty.items()
        ]
        lines.append("By difficulty -> " + " | ".join(diff_parts))
    if s.error_breakdown:
        err_parts = [f"{k}={v}" for k, v in s.error_breakdown.items() if k != ErrorCategory.NONE]
        if err_parts:
            lines.append("Errors -> " + ", ".join(err_parts))
    return "\n".join(lines)


RunnerKind = Literal["openai", "anthropic", "gemini", "hf", "predictions", "gold"]


def build_runner(args: argparse.Namespace) -> ModelRunner:
    """Instantiate the requested ``ModelRunner`` from parsed CLI arguments."""
    kind: RunnerKind = args.runner
    if kind == "openai":
        return OpenAICompatibleRunner(
            model=args.model,
            base_url=args.base_url,
            api_key_env=args.api_key_env or "OPENAI_API_KEY",
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            request_timeout_s=args.request_timeout_s,
        )
    if kind == "anthropic":
        return AnthropicRunner(
            model=args.model,
            api_key_env=args.api_key_env or "ANTHROPIC_API_KEY",
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            request_timeout_s=args.request_timeout_s,
            max_retries=args.max_retries,
        )
    if kind == "gemini":
        return GeminiRunner(
            model=args.model,
            api_key_env=args.api_key_env or "GEMINI_API_KEY",
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            request_timeout_s=args.request_timeout_s,
            max_retries=args.max_retries,
            thinking_budget=args.gemini_thinking_budget,
        )
    if kind == "hf":
        return HuggingFaceRunner(
            model=args.model,
            adapter_path=args.adapter_path,
            load_in_4bit=args.load_in_4bit,
            max_tokens=args.max_tokens,
        )
    if kind == "predictions":
        if args.predictions_file is None:
            raise ValueError("--predictions-file is required when --runner=predictions.")
        return PredictionsFileRunner(args.predictions_file)
    if kind == "gold":
        return GoldOracleRunner()
    raise ValueError(f"Unsupported runner: {kind}")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the QueryForge benchmark runner."""
    parser = argparse.ArgumentParser(
        description="Benchmark Text-to-SQL models on the locked BIRD-SQL test split."
    )
    parser.add_argument(
        "--runner",
        choices=["openai", "anthropic", "gemini", "hf", "predictions", "gold"],
        required=True,
        help="Inference backend to evaluate.",
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen2.5-Coder-3B-Instruct",
        help="Model identifier (e.g., Qwen/Qwen2.5-Coder-3B-Instruct, gpt-4o-mini).",
    )
    parser.add_argument("--run-name", required=True, help="Output stem under eval/results/.")
    parser.add_argument("--split-path", type=Path, default=DEFAULT_TEST_SPLIT)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--databases-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--adapter-path", default=None, help="Optional LoRA adapter path/repo.")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--base-url", default=None, help="Custom OpenAI-compatible base URL.")
    parser.add_argument("--api-key-env", default=None, help="Override API key env var name.")
    parser.add_argument("--predictions-file", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only first N queries.")
    parser.add_argument("--timeout-s", type=float, default=3.0)
    parser.add_argument("--max-rows", type=int, default=100_000)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--request-timeout-s", type=float, default=60.0)
    parser.add_argument("--request-delay-s", type=float, default=0.0)
    parser.add_argument("--max-retries", type=int, default=4)
    parser.add_argument("--gemini-thinking-budget", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--input-cost-per-1m", type=float, default=None)
    parser.add_argument("--output-cost-per-1m", type=float, default=None)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Entrypoint for running the locked test-set evaluation."""
    load_dotenv()
    args = parse_args(argv)
    examples = load_test_split(args.split_path, limit=args.limit)
    databases_dir = resolve_databases_dir(args.databases_dir, args.raw_dir)
    runner = build_runner(args)
    checkpoint_path = args.output_dir / f"{args.run_name}.partial.jsonl"

    def _on_progress(idx: int, total: int, rec: PerQueryEvalRecord) -> None:
        if not args.quiet and (idx % 25 == 0 or idx == total):
            status = "EX" if rec.exact_match else rec.error_category
            print(f"[{idx}/{total}] qid={rec.question_id} db={rec.db_id} -> {status}")

    report = evaluate_examples(
        examples=examples,
        databases_dir=databases_dir,
        runner=runner,
        run_name=args.run_name,
        model_name=args.model,
        runner_name=args.runner,
        split_path=args.split_path,
        adapter_path=args.adapter_path,
        timeout_s=args.timeout_s,
        max_rows=args.max_rows,
        input_cost_per_1m=args.input_cost_per_1m,
        output_cost_per_1m=args.output_cost_per_1m,
        request_delay_s=args.request_delay_s,
        checkpoint_path=checkpoint_path,
        resume=args.resume,
        progress_callback=_on_progress,
    )
    out_path = save_report(report, args.output_dir / f"{args.run_name}.json")
    if checkpoint_path.exists() and report.summary.generation_errors == 0:
        checkpoint_path.unlink()
    print(format_summary_table(report))
    print(f"Saved report -> {out_path}")


if __name__ == "__main__":
    main()
