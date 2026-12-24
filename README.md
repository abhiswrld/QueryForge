# QueryForge

QLoRA fine-tuned Text-to-SQL engine (`Qwen2.5-Coder-3B-Instruct`) paired with an automated read-only execution-evaluation harness on BIRD-SQL and a live benchmarking dashboard.

## Architecture

```mermaid
flowchart LR
    BIRD["BIRD-SQL Databases & Queries"] --> Prep["data/prepare_dataset.py<br/>DB-disjoint splits + DDL/FK/sample prompts"]
    Prep --> Train["training/train_qlora.py<br/>4-bit NF4 QLoRA on Colab T4"]
    Train --> Hub["Hugging Face LoRA Adapter"]
    Prep --> Eval["eval/run_eval.py"]
    Hub --> Eval
    Eval --> Sandbox["eval/sandbox.py<br/>Read-only SQLite + 3s timeout + EX comparator"]
    Sandbox --> Results["eval/results/*.json"]
    Hub --> API["backend/main.py (FastAPI)"]
    Sandbox --> API
    Results --> API
    API --> UI["frontend/ (React + Vite + Tailwind)"]
```

## Repository Layout

```text
QueryForge/
├── .github/workflows/ci.yml   # Ruff + Pytest + frontend build checks
├── data/
│   ├── prepare_dataset.py     # BIRD-SQL -> DB-disjoint ChatML JSONL splits
│   └── splits/                # Generated train/val/test JSONL & split manifests
├── training/
│   ├── config.yaml            # QLoRA, quantization, and SFT hyperparameters
│   └── train_qlora.py         # PyTorch + PEFT + TRL QLoRA fine-tuning script
├── eval/
│   ├── sandbox.py             # Read-only DB executor + order-aware EX scorer
│   ├── run_eval.py            # Evaluates Base 3B vs. QueryForge vs. Frontier API
│   └── results/               # Tracked benchmark JSONs & error breakdowns
├── backend/
│   ├── main.py                # FastAPI endpoints (/health, /schemas, /eval-summary, /generate)
│   └── inference.py           # Swappable local / remote / replay inference backends
├── frontend/                  # React + Vite + Tailwind dashboard & SQL playground
└── tests/                     # Unit tests for sandbox, dataset prep, and API
```

## Benchmark Results

> *Results will be populated as Phase 2–4 evaluations complete on the locked 300-query BIRD-SQL test set.*

| Model | Execution Accuracy (EX) | Valid SQL Rate | p95 Latency | Est. Cost / 1K Queries |
| :--- | :---: | :---: | :---: | :---: |
| `Qwen2.5-Coder-3B-Instruct` (Untuned Base) | 39.00% | 71.33% | 7,806 ms *(MPS)* | $0.00 *(local)* |
| **QueryForge 3B (QLoRA v1)** | TBD | TBD | TBD | TBD |
| **QueryForge 3B (QLoRA v2)** | TBD | TBD | TBD | TBD |
| Frontier API Baseline (`gemini-3.5-flash-lite`) | 60.33% | 99.00% | 1,674 ms | $0.70 |

## Development Setup

```bash
# 1. Create virtual environment & install core + dev dependencies
uv sync

# 2. Run linter & unit tests
uv run ruff check .
uv run pytest
```

Optional extras for evaluation, API serving, or Colab GPU training:

```bash
uv sync --extra eval --extra backend
# On GPU (e.g., Google Colab T4):
pip install -e ".[train,eval]"
```
