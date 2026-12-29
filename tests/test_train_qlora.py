"""Unit tests for the QueryForge QLoRA training pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from training.train_qlora import (
    apply_cli_overrides,
    build_dry_run_summary,
    count_trainable_parameters,
    load_config,
    load_sft_records,
    main,
    parse_args,
    to_prompt_completion_example,
)


def _write_split(path: Path, count: int) -> None:
    """Write ``count`` synthetic ChatML JSONL training examples."""
    rows = [
        {
            "question_id": i,
            "db_id": "shop",
            "difficulty": "simple",
            "question": f"Count items {i}",
            "sql": "SELECT COUNT(*) FROM items",
            "messages": [
                {"role": "system", "content": "You are a SQL assistant."},
                {"role": "user", "content": f"Question {i}"},
                {"role": "assistant", "content": "SELECT COUNT(*) FROM items  "},
            ],
        }
        for i in range(count)
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_to_prompt_completion_example_formats_and_validates() -> None:
    """ChatML records convert cleanly into prompt/completion pairs."""
    converted = to_prompt_completion_example(
        {
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "usr"},
                {"role": "assistant", "content": "  SELECT 1;  "},
            ]
        }
    )
    assert converted == {
        "prompt": [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}],
        "completion": [{"role": "assistant", "content": "SELECT 1;"}],
    }

    with pytest.raises(ValueError, match="at least 2"):
        to_prompt_completion_example({"messages": [{"role": "user", "content": "only one"}]})

    with pytest.raises(ValueError, match="assistant"):
        to_prompt_completion_example(
            {
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "usr"},
                ]
            }
        )


def test_load_sft_records_reads_limit_and_errors_on_empty(tmp_path: Path) -> None:
    """load_sft_records enforces limit and rejects missing or empty splits."""
    split_path = tmp_path / "train.jsonl"
    _write_split(split_path, count=5)

    limited = load_sft_records(split_path, limit=3)
    assert len(limited) == 3
    assert limited[0]["completion"][0]["content"] == "SELECT COUNT(*) FROM items"

    empty_path = tmp_path / "empty.jsonl"
    empty_path.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        load_sft_records(empty_path)

    with pytest.raises(FileNotFoundError):
        load_sft_records(tmp_path / "missing.jsonl")


def test_dry_run_summary_and_cli_work_without_gpu(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Dry-run validates config, splits, and step counts without loading PyTorch."""
    cfg_raw = yaml.safe_load(Path("training/config.yaml").read_text(encoding="utf-8"))
    train_file = tmp_path / "train.jsonl"
    val_file = tmp_path / "val.jsonl"
    _write_split(train_file, count=34)
    _write_split(val_file, count=6)

    cfg_raw["data"]["train_file"] = str(train_file)
    cfg_raw["data"]["val_file"] = str(val_file)
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg_raw), encoding="utf-8")

    cfg = load_config(cfg_path)
    summary = build_dry_run_summary(cfg, max_train_samples=32, max_val_samples=4)
    assert summary["train_samples"] == 32
    assert summary["val_samples"] == 4
    assert summary["effective_batch_size"] == 16
    assert summary["estimated_optimizer_steps"] == 4

    main(["--config", str(cfg_path), "--dry-run", "--max-train-samples", "16"])
    printed = json.loads(capsys.readouterr().out)
    assert printed["train_samples"] == 16
    assert printed["estimated_optimizer_steps"] == 2

    main(["--config", str(cfg_path), "--dry-run", "--max-train-samples", "16", "--epochs", "1"])
    printed_one = json.loads(capsys.readouterr().out)
    assert printed_one["estimated_optimizer_steps"] == 1

    parsed = parse_args(
        [
            "--learning-rate",
            "1e-4",
            "--init-adapter-path",
            "abhinavkhanna/queryforge-qwen2.5-coder-3b-qlora",
        ]
    )
    overridden = apply_cli_overrides(cfg, parsed)
    assert overridden.training.learning_rate == 1e-4
    assert parsed.init_adapter_path == "abhinavkhanna/queryforge-qwen2.5-coder-3b-qlora"


def test_count_trainable_parameters_counts_grad_weights() -> None:
    """Parameter counter reports exact trainable vs total parameter counts."""

    class _FakeParam:
        def __init__(self, n: int, requires_grad: bool) -> None:
            self._n = n
            self.requires_grad = requires_grad

        def numel(self) -> int:
            return self._n

    class _FakeModel:
        def parameters(self) -> list[_FakeParam]:
            return [_FakeParam(900, False), _FakeParam(100, True)]

    stats = count_trainable_parameters(_FakeModel())
    assert stats == {"trainable_params": 100, "total_params": 1000, "trainable_pct": 10.0}
