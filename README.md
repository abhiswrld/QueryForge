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

| Model | Execution Accuracy (EX) | Valid SQL Rate | p95 Latency | Est. Cost / 1K Queries |
| :--- | :---: | :---: | :---: | :---: |
| `Qwen2.5-Coder-3B-Instruct` (Untuned Base) | 39.00% | 71.33% | 7,806 ms *(MPS)* | $0.00 *(local)* |
| **QueryForge 3B ([QLoRA v1](https://huggingface.co/abhinavkhanna/queryforge-qwen2.5-coder-3b-qlora))** | 40.67% | 83.67% | 7,356 ms *(MPS)* | $0.00 *(local)* |
| **QueryForge 3B ([QLoRA v2](https://huggingface.co/abhinavkhanna/queryforge-qwen2.5-coder-3b-qlora-v2))** | 41.67% | 83.33% | 8,712 ms *(MPS)* | $0.00 *(local)* |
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

## Dashboard & API Serving

Run the FastAPI backend and the React benchmarking dashboard locally:

```bash
# 1. Install backend + evaluation dependencies
uv sync --extra eval --extra backend

# 2. Start the FastAPI server (http://127.0.0.1:8000)
uv run uvicorn backend.main:app --reload --port 8000

# 3. In a second terminal, start the Vite frontend (http://127.0.0.1:5173)
cd frontend && npm install && npm run dev
```

### Deployment (Vercel + Optional Render Backend)

- **Vercel (standalone static demo):** Deploy with Root Directory `frontend`. Pre-generated benchmark metrics, schema DDLs, and all 300 replay SQLite execution previews are bundled in `frontend/public/demo/`, so the site works without a backend server.
- **Optional live backend (`render.yaml` / `Dockerfile`):** Deploy the root repo to Render/Railway (set `GEMINI_API_KEY` for live frontier queries) and point Vercel's `VITE_API_BASE` env var at your backend URL.

## QLoRA Fine-Tuning (Colab T4)

```bash
# 1. Download BIRD dev + train archives and prepare DB-disjoint splits
python -m data.download_bird --splits dev train --cleanup-zips
python -m data.prepare_dataset

# 2. Validate config & splits before GPU training
python -m training.train_qlora --dry-run

# 3. Train 4-bit NF4 QLoRA (r=16, alpha=32) and push adapter to Hugging Face Hub
python -m training.train_qlora --push-to-hub --hub-repo-id <your-hf-username>/queryforge-qwen2.5-coder-3b-qlora

# 4. Evaluate fine-tuned adapter on the locked 300-query test set
python -m eval.run_eval \
  --runner hf \
  --model Qwen/Qwen2.5-Coder-3B-Instruct \
  --adapter-path checkpoints/queryforge-qwen2.5-coder-3b-qlora/final_adapter \
  --load-in-4bit \
  --max-tokens 256 \
  --run-name queryforge-qlora-v1
```
