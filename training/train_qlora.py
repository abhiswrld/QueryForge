"""QLoRA fine-tuning pipeline for QueryForge (Qwen2.5-Coder-3B-Instruct on BIRD-SQL).

Validates ``training/config.yaml``, formats DB-disjoint ChatML splits into
TRL prompt-completion pairs for assistant-only loss, configures 4-bit NF4
quantization + LoRA (``r=16, alpha=32``), runs ``SFTTrainer``, saves adapter
weights and training metrics, and optionally pushes the adapter to Hugging Face Hub.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from eval.run_eval import load_dotenv


class ModelConfig(BaseModel):
    """Base model and sequence length settings."""

    base_model_id: str
    max_seq_length: int = Field(gt=0)
    attn_implementation: str = "sdpa"


class QuantizationConfig(BaseModel):
    """4-bit NF4 bitsandbytes quantization settings."""

    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_compute_dtype: str = "float16"
    bnb_4bit_use_double_quant: bool = True


class LoraConfig(BaseModel):
    """LoRA adapter hyperparameters."""

    r: int = Field(gt=0)
    lora_alpha: int = Field(gt=0)
    lora_dropout: float = Field(ge=0.0, lt=1.0)
    bias: str = "none"
    task_type: str = "CAUSAL_LM"
    target_modules: list[str]


class DataConfig(BaseModel):
    """Split file paths and deterministic split sizes."""

    train_file: str
    val_file: str
    test_file: str
    seed: int = 42
    max_train_samples: int = Field(gt=0)
    val_samples: int = Field(gt=0)
    test_samples: int = Field(gt=0)


class TrainingHyperparams(BaseModel):
    """SFTTrainer optimization and checkpointing parameters."""

    output_dir: str
    num_train_epochs: int = Field(gt=0)
    per_device_train_batch_size: int = Field(gt=0)
    per_device_eval_batch_size: int = Field(gt=0)
    gradient_accumulation_steps: int = Field(gt=0)
    learning_rate: float = Field(gt=0.0)
    lr_scheduler_type: str
    warmup_ratio: float = Field(ge=0.0, le=1.0)
    weight_decay: float = Field(ge=0.0)
    max_grad_norm: float = Field(gt=0.0)
    logging_steps: int = Field(gt=0)
    eval_steps: int = Field(gt=0)
    save_steps: int = Field(gt=0)
    gradient_checkpointing: bool = True
    optim: str
    fp16: bool = True
    bf16: bool = False
    assistant_only_loss: bool = True


class QueryForgeTrainConfig(BaseModel):
    """Top-level validated QLoRA training configuration."""

    model: ModelConfig
    quantization: QuantizationConfig
    lora: LoraConfig
    data: DataConfig
    training: TrainingHyperparams


def load_config(config_path: str | Path = "training/config.yaml") -> QueryForgeTrainConfig:
    """Load and validate QLoRA training settings from YAML."""
    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    return QueryForgeTrainConfig.model_validate(raw)


def to_prompt_completion_example(record: dict[str, Any]) -> dict[str, list[dict[str, str]]]:
    """Convert a ChatML JSONL record into TRL conversational prompt/completion format.

    Using ``prompt`` + ``completion`` lets TRL ``completion_only_loss=True`` mask
    system/schema/user prompt tokens without requiring ``{% generation %}`` Jinja tags.
    """
    messages = record.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        raise ValueError("Each training record must contain at least 2 chat messages.")
    if messages[-1].get("role") != "assistant":
        raise ValueError("Final message in each training record must have role='assistant'.")

    prompt = [{"role": str(m["role"]), "content": str(m["content"])} for m in messages[:-1]]
    completion = [{"role": "assistant", "content": str(messages[-1]["content"]).strip()}]
    return {"prompt": prompt, "completion": completion}


def load_sft_records(
    split_path: str | Path,
    limit: int | None = None,
) -> list[dict[str, list[dict[str, str]]]]:
    """Read ChatML JSONL from ``split_path`` and format examples for SFT."""
    path = Path(split_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Training split not found: {path}. Run data/prepare_dataset.py first."
        )

    formatted: list[dict[str, list[dict[str, str]]]] = []
    with path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            stripped = raw_line.strip()
            if not stripped:
                continue
            record = json.loads(stripped)
            formatted.append(to_prompt_completion_example(record))
            if limit is not None and len(formatted) >= limit:
                break

    if not formatted:
        raise ValueError(f"Split file is empty: {path}")
    return formatted


def resolve_torch_dtype(dtype_name: str) -> Any:
    """Resolve a YAML dtype string (e.g. ``'float16'``) to a ``torch.dtype``."""
    import torch

    mapping = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    key = dtype_name.strip().lower()
    if key not in mapping:
        raise ValueError(f"Unsupported compute dtype '{dtype_name}'.")
    return mapping[key]


def build_bnb_config(cfg: QueryForgeTrainConfig, *, use_4bit: bool = True) -> Any | None:
    """Build a ``BitsAndBytesConfig`` when 4-bit NF4 quantization is enabled."""
    if not use_4bit or not cfg.quantization.load_in_4bit:
        return None
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=cfg.quantization.bnb_4bit_quant_type,
        bnb_4bit_compute_dtype=resolve_torch_dtype(cfg.quantization.bnb_4bit_compute_dtype),
        bnb_4bit_use_double_quant=cfg.quantization.bnb_4bit_use_double_quant,
    )


def build_peft_config(cfg: QueryForgeTrainConfig) -> Any:
    """Build a ``peft.LoraConfig`` matching ``training/config.yaml``."""
    from peft import LoraConfig as PeftLoraConfig

    return PeftLoraConfig(
        r=cfg.lora.r,
        lora_alpha=cfg.lora.lora_alpha,
        lora_dropout=cfg.lora.lora_dropout,
        bias=cfg.lora.bias,  # type: ignore[arg-type]
        task_type=cfg.lora.task_type,
        target_modules=list(cfg.lora.target_modules),
    )


def build_sft_config(
    cfg: QueryForgeTrainConfig,
    *,
    has_eval: bool,
    output_dir_override: Path | None = None,
) -> Any:
    """Construct a TRL ``SFTConfig`` compatible across TRL 0.12–0.29+ releases."""
    from trl import SFTConfig

    sig_params = set(inspect.signature(SFTConfig.__init__).parameters)
    t = cfg.training
    out_dir = str(output_dir_override or t.output_dir)

    kwargs: dict[str, Any] = {
        "output_dir": out_dir,
        "num_train_epochs": t.num_train_epochs,
        "per_device_train_batch_size": t.per_device_train_batch_size,
        "per_device_eval_batch_size": t.per_device_eval_batch_size,
        "gradient_accumulation_steps": t.gradient_accumulation_steps,
        "learning_rate": t.learning_rate,
        "lr_scheduler_type": t.lr_scheduler_type,
        "warmup_ratio": t.warmup_ratio,
        "weight_decay": t.weight_decay,
        "max_grad_norm": t.max_grad_norm,
        "logging_steps": t.logging_steps,
        "save_steps": t.save_steps,
        "save_total_limit": 2,
        "gradient_checkpointing": t.gradient_checkpointing,
        "optim": t.optim,
        "fp16": t.fp16,
        "bf16": t.bf16,
        "seed": cfg.data.seed,
        "report_to": "none",
    }

    if t.gradient_checkpointing and "gradient_checkpointing_kwargs" in sig_params:
        kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}

    if "max_length" in sig_params:
        kwargs["max_length"] = cfg.model.max_seq_length
    elif "max_seq_length" in sig_params:
        kwargs["max_seq_length"] = cfg.model.max_seq_length

    if "completion_only_loss" in sig_params:
        kwargs["completion_only_loss"] = t.assistant_only_loss

    eval_mode = "steps" if has_eval else "no"
    if "eval_strategy" in sig_params:
        kwargs["eval_strategy"] = eval_mode
    elif "evaluation_strategy" in sig_params:
        kwargs["evaluation_strategy"] = eval_mode

    if has_eval:
        kwargs["eval_steps"] = t.eval_steps
        kwargs["load_best_model_at_end"] = True
        kwargs["metric_for_best_model"] = "eval_loss"
        kwargs["greater_is_better"] = False

    return SFTConfig(**{k: v for k, v in kwargs.items() if k in sig_params})


def count_trainable_parameters(model: Any) -> dict[str, int | float]:
    """Return total, trainable, and trainable-percentage parameter counts."""
    total_params = 0
    trainable_params = 0
    for param in model.parameters():
        n = int(param.numel())
        total_params += n
        if param.requires_grad:
            trainable_params += n
    pct = round((trainable_params / total_params) * 100.0, 4) if total_params > 0 else 0.0
    return {
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": pct,
    }


def build_dry_run_summary(
    cfg: QueryForgeTrainConfig,
    *,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    skip_val: bool = False,
) -> dict[str, Any]:
    """Validate config and splits without loading model weights or requiring a GPU."""
    train_limit = max_train_samples or cfg.data.max_train_samples
    train_records = load_sft_records(cfg.data.train_file, limit=train_limit)

    val_count = 0
    if not skip_val and Path(cfg.data.val_file).exists():
        val_limit = max_val_samples or cfg.data.val_samples
        val_records = load_sft_records(cfg.data.val_file, limit=val_limit)
        val_count = len(val_records)

    eff_batch = cfg.training.per_device_train_batch_size * cfg.training.gradient_accumulation_steps
    steps_per_epoch = max(1, (len(train_records) + eff_batch - 1) // eff_batch)
    return {
        "base_model_id": cfg.model.base_model_id,
        "max_seq_length": cfg.model.max_seq_length,
        "lora": {"r": cfg.lora.r, "alpha": cfg.lora.lora_alpha, "dropout": cfg.lora.lora_dropout},
        "train_samples": len(train_records),
        "val_samples": val_count,
        "effective_batch_size": eff_batch,
        "estimated_optimizer_steps": steps_per_epoch * cfg.training.num_train_epochs,
        "output_dir": cfg.training.output_dir,
    }


def _create_sft_trainer(
    *,
    use_fp16_autocast: bool,
    **trainer_kwargs: Any,
) -> Any:
    """Create ``SFTTrainer``, optionally enabling CUDA float16 autocast without GradScaler."""
    import torch
    from trl import SFTTrainer

    if not use_fp16_autocast:
        return SFTTrainer(**trainer_kwargs)

    class _AmpAutocastSFTTrainer(SFTTrainer):
        """Run forward/loss under CUDA float16 autocast so T4 Tensor Cores stay active."""

        def compute_loss(
            self,
            model: Any,
            inputs: Any,
            return_outputs: bool = False,
            num_items_in_batch: Any = None,
        ) -> Any:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                return super().compute_loss(
                    model,
                    inputs,
                    return_outputs=return_outputs,
                    num_items_in_batch=num_items_in_batch,
                )

    return _AmpAutocastSFTTrainer(**trainer_kwargs)


def train_qlora(
    cfg: QueryForgeTrainConfig,
    *,
    output_dir_override: Path | None = None,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    skip_val: bool = False,
    use_4bit: bool = True,
    init_adapter_path: str | None = None,
    resume_from_checkpoint: str | None = None,
    push_to_hub: bool = False,
    hub_repo_id: str | None = None,
) -> dict[str, Any]:
    """Execute 4-bit QLoRA fine-tuning, save adapter artifacts, and optionally push to HF Hub."""
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    import torch
    from datasets import Dataset
    from peft import PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
    from trl import SFTTrainer

    random.seed(cfg.data.seed)
    set_seed(cfg.data.seed)

    train_limit = max_train_samples or cfg.data.max_train_samples
    train_records = load_sft_records(cfg.data.train_file, limit=train_limit)
    train_dataset = Dataset.from_list(train_records)

    val_dataset = None
    if not skip_val and Path(cfg.data.val_file).exists():
        val_limit = max_val_samples or cfg.data.val_samples
        val_records = load_sft_records(cfg.data.val_file, limit=val_limit)
        val_dataset = Dataset.from_list(val_records)

    tokenizer = AutoTokenizer.from_pretrained(cfg.model.base_model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    if use_4bit and not torch.cuda.is_available():
        raise RuntimeError(
            "4-bit QLoRA training requires a CUDA GPU (e.g., Google Colab T4). "
            "Pass --no-4bit for non-CUDA smoke checks."
        )

    bnb_config = build_bnb_config(cfg, use_4bit=use_4bit)
    compute_dtype = resolve_torch_dtype(cfg.quantization.bnb_4bit_compute_dtype)
    model_kwargs: dict[str, Any] = {
        "attn_implementation": cfg.model.attn_implementation,
    }
    if bnb_config is not None:
        model_kwargs["quantization_config"] = bnb_config
        model_kwargs["torch_dtype"] = compute_dtype
        model_kwargs["device_map"] = "auto"
    elif torch.cuda.is_available():
        model_kwargs["torch_dtype"] = compute_dtype
        model_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(cfg.model.base_model_id, **model_kwargs)
    if cfg.training.gradient_checkpointing:
        model.config.use_cache = False

    if bnb_config is not None:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=cfg.training.gradient_checkpointing,
        )

    if init_adapter_path:
        model = PeftModel.from_pretrained(model, init_adapter_path, is_trainable=True)
    else:
        peft_config = build_peft_config(cfg)
        model = get_peft_model(model, peft_config)
    if not cfg.training.bf16:
        # Qwen2.5 defaults to bfloat16; cast non-4bit params/buffers away from bf16 on T4.
        for param in model.parameters():
            if param.dtype == torch.bfloat16 and param.__class__.__name__ != "Params4bit":
                param.data = param.data.to(torch.float32)
        for buf in model.buffers():
            if buf.dtype == torch.bfloat16:
                buf.data = buf.data.to(torch.float32)
    param_stats = count_trainable_parameters(model)

    sft_config = build_sft_config(
        cfg,
        has_eval=val_dataset is not None,
        output_dir_override=output_dir_override,
    )
    trainer_sig = set(inspect.signature(SFTTrainer.__init__).parameters)
    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": sft_config,
        "train_dataset": train_dataset,
        "eval_dataset": val_dataset,
    }
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_sig:
        trainer_kwargs["tokenizer"] = tokenizer

    use_fp16_autocast = (
        torch.cuda.is_available()
        and not cfg.training.fp16
        and not cfg.training.bf16
        and compute_dtype == torch.float16
    )
    trainer = _create_sft_trainer(use_fp16_autocast=use_fp16_autocast, **trainer_kwargs)
    train_result = trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    eval_metrics: dict[str, Any] = {}
    if val_dataset is not None:
        eval_metrics = trainer.evaluate()

    out_root = Path(sft_config.output_dir)
    adapter_dir = out_root / "final_adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    metrics_payload: dict[str, Any] = {
        "base_model_id": cfg.model.base_model_id,
        "adapter_dir": str(adapter_dir),
        "train_samples": len(train_records),
        "val_samples": len(val_dataset) if val_dataset is not None else 0,
        "parameters": param_stats,
        "train_metrics": dict(train_result.metrics),
        "eval_metrics": dict(eval_metrics),
        "log_history": list(trainer.state.log_history),
    }

    if init_adapter_path:
        metrics_payload["init_adapter_path"] = init_adapter_path
    if push_to_hub:
        repo_id = hub_repo_id or os.environ.get("HF_ADAPTER_REPO")
        if not repo_id:
            raise ValueError(
                "Missing Hugging Face repo ID. Pass --hub-repo-id or set HF_ADAPTER_REPO."
            )
        token = os.environ.get("HF_TOKEN")
        trainer.model.push_to_hub(repo_id, token=token)
        tokenizer.push_to_hub(repo_id, token=token)
        metrics_payload["hub_repo_id"] = repo_id

    metrics_path = out_root / "training_metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2) + "\n", encoding="utf-8")
    return metrics_payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for QLoRA fine-tuning."""
    parser = argparse.ArgumentParser(description="Fine-tune Qwen2.5-Coder-3B with 4-bit QLoRA.")
    parser.add_argument("--config", type=Path, default=Path("training/config.yaml"))
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--save-steps", type=int, default=None)
    parser.add_argument("--eval-steps", type=int, default=None)
    parser.add_argument("--skip-val", action="store_true")
    parser.add_argument("--no-4bit", action="store_true", help="Disable 4-bit NF4 quantization.")
    parser.add_argument(
        "--init-adapter-path",
        default=None,
        help="Optional existing LoRA adapter (local or HF repo) to warm-start v2 training.",
    )
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument("--push-to-hub", action="store_true")
    parser.add_argument("--hub-repo-id", default=None)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config and training splits without loading model weights.",
    )
    return parser.parse_args(argv)


def apply_cli_overrides(
    cfg: QueryForgeTrainConfig,
    args: argparse.Namespace,
) -> QueryForgeTrainConfig:
    """Apply optional CLI hyperparameter overrides to a validated config."""
    training_updates: dict[str, Any] = {}
    if getattr(args, "epochs", None) is not None:
        training_updates["num_train_epochs"] = args.epochs
    if getattr(args, "learning_rate", None) is not None:
        training_updates["learning_rate"] = args.learning_rate
    if getattr(args, "save_steps", None) is not None:
        training_updates["save_steps"] = args.save_steps
    if getattr(args, "eval_steps", None) is not None:
        training_updates["eval_steps"] = args.eval_steps
    if not training_updates:
        return cfg
    return cfg.model_copy(update={"training": cfg.training.model_copy(update=training_updates)})


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint for QLoRA fine-tuning."""
    load_dotenv()
    args = parse_args(argv)
    cfg = apply_cli_overrides(load_config(args.config), args)

    if args.dry_run:
        summary = build_dry_run_summary(
            cfg,
            max_train_samples=args.max_train_samples,
            max_val_samples=args.max_val_samples,
            skip_val=args.skip_val,
        )
        print(json.dumps(summary, indent=2))
        return

    metrics = train_qlora(
        cfg,
        output_dir_override=args.output_dir,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        skip_val=args.skip_val,
        use_4bit=not args.no_4bit,
        init_adapter_path=args.init_adapter_path,
        resume_from_checkpoint=args.resume_from_checkpoint,
        push_to_hub=args.push_to_hub,
        hub_repo_id=args.hub_repo_id,
    )
    print(json.dumps({k: v for k, v in metrics.items() if k != "log_history"}, indent=2))


if __name__ == "__main__":
    main()
