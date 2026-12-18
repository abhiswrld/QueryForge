"""QLoRA fine-tuning configuration loader and training entrypoint.

The full PyTorch + PEFT + TRL training loop will be added in Phase 3; this
module validates ``training/config.yaml`` from Phase 0 onward.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field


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


def main() -> None:
    """CLI entrypoint for QLoRA fine-tuning."""
    _ = load_config()
    raise NotImplementedError("QLoRA training loop will be implemented in Phase 3.")


if __name__ == "__main__":
    main()
