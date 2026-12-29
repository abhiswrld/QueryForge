"""Smoke tests validating project layout, training config, and core contracts."""

from __future__ import annotations

from pathlib import Path

from eval.sandbox import ErrorCategory, ExecutionResult
from training.train_qlora import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_training_config_loads_and_matches_qlora_spec() -> None:
    """Verify training/config.yaml validates against the schema."""
    cfg = load_config(REPO_ROOT / "training" / "config.yaml")

    assert cfg.model.base_model_id == "Qwen/Qwen2.5-Coder-3B-Instruct"
    assert cfg.quantization.load_in_4bit is True
    assert cfg.quantization.bnb_4bit_quant_type == "nf4"
    assert cfg.lora.r == 16
    assert cfg.lora.lora_alpha == 32
    assert cfg.data.test_samples == 300
    assert len({cfg.data.train_file, cfg.data.val_file, cfg.data.test_file}) == 3
    assert cfg.training.save_steps % cfg.training.eval_steps == 0


def test_execution_result_contract() -> None:
    """Verify ExecutionResult defaults and validation behavior."""
    result = ExecutionResult(
        success=True,
        columns=["count"],
        rows=[(42,)],
        latency_ms=12.5,
    )

    assert result.error_category == ErrorCategory.NONE
    assert result.error_message is None
    assert result.rows == [(42,)]
