# Giga Cloud Little Demo

Demo project for BERT (sequence classification) and Mistral (LoRA fine-tuning) with a FastAPI inference service. Supports W&B and MLflow for experiment tracking, and CLI overrides for quick experimentation.

🔹 **Technologies:** Python, PyTorch, Hugging Face Transformers 5.x, TRL 0.29, PEFT, LoRA, QLoRA, bitsandbytes (NF4), Accelerate, Unsloth, FastAPI, Uvicorn, DVC, MLflow, Weights & Biases, Docker, CUDA, RunPod, YAML-based configuration, Makefile orchestration.

### Mistral LoRA Comparison (UltraChat 200k, test_sft[:50])


| Model        | eval_loss | perplexity | Δ vs baseline   |
| ------------ | --------- | ---------- | --------------- |
| baseline     | 1.314084  | 3.7213     | —               |
| hf_lora      | 1.038234  | 2.8242     | −0.2759 / −0.8971 |
| unsloth_lora | 1.033069  | 2.8097     | −0.2810 / −0.9117 |

---

## Table of Contents

- [Requirements](#requirements)
- [Installation](#installation)
- [How to Run](#how-to-run)
- [Project Structure](#project-structure)
- [Configuration](#configuration)
- [Usage](#usage)
- [API Reference](#api-reference)
- [Docker](#docker)
- [RunPod](#runpod)
- [Experiment Tracking](#experiment-tracking)
- [Environment Variables](#environment-variables)
- [Make Commands](#make-commands)
- [Testing](#testing)
- [Scope & Extensions](#scope--extensions)

---

## Requirements

- **Python** 3.11+
- **uv** (package manager) — [install](https://docs.astral.sh/uv/)
- **GPU with CUDA** — required for Mistral training (BERT can run on CPU, but training is faster on GPU)

### Platform support


| Component                      | Linux    | Windows                                              |
| ------------------------------ | -------- | ---------------------------------------------------- |
| **BERT** (train + inference)   | ✅        | ✅                                                    |
| **Mistral** (train HF/Unsloth) | ✅        | ⚠️ bitsandbytes is Linux-only; use WSL2 or Docker    |
| **Mistral** (inference)        | ✅        | ✅ (with CUDA)                                        |
| **Docker**                     | ✅ native | ✅ via Docker Desktop (runs Linux containers in WSL2) |


Docker images are Linux-based. For Mistral training on Windows, use **WSL2** or a **Linux VM**; alternatively run the Docker image for inference only.

---

## Installation

Two separate environments: **HF** (Hugging Face stack) and **Unsloth** (faster Mistral training). Install once:

```bash
cd giga-cloud-little-demo

# HF env: Transformers, PEFT, TRL, bitsandbytes (default)
make install-hf

# Unsloth env: for faster Mistral LoRA (CUDA 12.1)
make install-unsloth
```

- `.venv-hf` — HF environment
- `.venv-unsloth` — Unsloth environment

---

## How to Run

**Train Mistral (HF backend):**

```bash
make mistral-train BACKEND=hf
```

**Train Mistral (Unsloth backend, faster):**

```bash
make mistral-train BACKEND=unsloth
```

**Train BERT** (uses HF env):

```bash
make bert-train
```

**Full run** (BERT + Mistral + service + warmup + bench + smoke):

```bash
make all-hf      # Mistral with HF backend
# or
make all-unsloth # Mistral with Unsloth backend
```

---

## Project Structure

```
giga-cloud-little-demo/
├── .github/workflows/
│   └── ci.yml             # CI: lint, pytest
├── configs/
│   ├── bert.yaml          # BERT training config (GLUE/SST-2)
│   ├── mistral.yaml       # Mistral LoRA config (UltraChat)
│   └── service.yaml       # FastAPI server settings
├── src/giga_cloud_little_demo/
│   ├── __init__.py
│   ├── common/
│   │   ├── config.py      # load_yaml, ensure_dir
│   │   ├── seed.py        # Reproducibility (torch, numpy, random)
│   │   ├── tracking.py    # W&B + MLflow dual logging
│   │   ├── helper.py      # Device, dtype utilities
│   │   └── metrics.py     # Perplexity, token count
│   ├── bert/
│   │   ├── train.py       # BERT fine-tuning (HF Trainer)
│   │   └── infer.py       # CLI inference
│   ├── mistral/
│   │   ├── train.py       # Wrapper: dispatches to hf/unsloth backend
│   │   ├── train_lora_hf.py   # LoRA via Transformers+PEFT+TRL (4-bit QLoRA)
│   │   ├── train_lora_unsloth.py  # LoRA via Unsloth (faster QLoRA)
│   │   └── infer.py       # CLI inference
│   └── service/
│       ├── app.py         # FastAPI: /health, /bert/predict, /mistral/generate
│       └── schemas.py     # Pydantic request/response models
├── scripts/
│   ├── download_data.py   # Data download stub
│   ├── smoke_test.sh      # Service health check
│   ├── warmup.sh          # Warm up models (KV-cache, lazy load)
│   ├── warmup.py          # HTTP benchmark (samples, latency stats)
│   └── compare_mistral.py # Compare base vs LoRA model (perplexity)
├── docker/
│   └── Dockerfile         # Production image
├── tests/
│   ├── test_configs.py    # Config YAML loading
│   ├── test_api_health.py # /health endpoint
│   ├── test_api_bert_mocked.py   # /bert/predict (mocked model)
│   └── test_api_mistral_mocked.py # /mistral/generate (mocked model)
├── artifacts/             # Model outputs (gitignored, DVC)
├── data/                  # Raw & processed data (gitignored, DVC)
├── pyproject.toml
├── uv.lock
├── Makefile
├── .python-version
├── .gitignore
├── .dvcignore
├── artifacts.dvc          # DVC pointer
├── data.dvc               # DVC pointer
├── .env.example
└── README.md
```

---

## Configuration

All training parameters live in YAML. CLI flags override config values.

### Datasets and Base Models


| Model / Task                       | Base Model                           | Dataset                        | Description                                                                                                                                                                                                                                                                                                        |
| ---------------------------------- | ------------------------------------ | ------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **BERT** (sequence classification) | `distilbert-base-uncased`            | GLUE **SST-2**                 | [DistilBERT](https://huggingface.co/distilbert-base-uncased) is a distilled BERT model (~66M params) for fast inference. [SST-2](https://huggingface.co/datasets/glue/viewer/sst2) (Stanford Sentiment Treebank 2) is a binary sentiment classification benchmark: sentences labeled positive (1) or negative (0). |
| **Mistral** (LoRA fine-tuning)     | `mistralai/Mistral-7B-Instruct-v0.2` | `HuggingFaceH4/ultrachat_200k` | [Mistral-7B-Instruct-v0.2](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.2) is a 7B instruction-tuned LLM. [UltraChat 200k](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) is a large-scale multi-turn conversation dataset used for supervised fine-tuning (SFT).                        |


### BERT (`configs/bert.yaml`)


| Key          | Default                 | Description           |
| ------------ | ----------------------- | --------------------- |
| `model_name` | distilbert-base-uncased | Base model            |
| `dataset`    | glue                    | HuggingFace dataset   |
| `subset`     | sst2                    | Dataset subset        |
| `output_dir` | artifacts/bert_sst2     | Checkpoint directory  |
| `epochs`     | 1                       | Training epochs       |
| `lr`         | 2e-5                    | Learning rate         |
| `batch_size` | 16                      | Per-device batch size |
| `max_length` | 256                     | Max token length      |
| `log_wandb`  | true                    | Enable W&B            |
| `log_mlflow` | true                    | Enable MLflow         |


### Mistral (`configs/mistral.yaml`)


| Key             | Default                            | Description                            |
| --------------- | ---------------------------------- | -------------------------------------- |
| `model_name`    | mistralai/Mistral-7B-Instruct-v0.2 | Base model                             |
| `dataset_name`  | HuggingFaceH4/ultrachat_200k       | Chat dataset                           |
| `dataset_split` | train_sft[:1000]                   | Train split (HuggingFace slice syntax) |
| `output_dir`    | artifacts/mistral_lora             | LoRA adapter output                    |
| `max_seq_len`   | 1024                               | Max sequence length                    |
| `load_in_4bit`  | true                               | 4-bit quantization (QLoRA)             |
| `lora_r`        | 16                                 | LoRA rank                              |
| `lora_alpha`    | 16                                 | LoRA alpha                             |
| `lora_dropout`  | 0.05                               | LoRA dropout                           |
| `epochs`        | 1                                  | Training epochs                        |
| `lr`            | 2e-4                               | Learning rate                          |
| `grad_accum`    | 8                                  | Gradient accumulation steps            |
| `log_wandb`     | true                               | Enable W&B                             |
| `log_mlflow`    | true                               | Enable MLflow                          |


---

## Usage

### BERT

**Train** (uses `configs/bert.yaml` by default):

```bash
make bert-train
# or
uv run python -m giga_cloud_little_demo.bert.train --config configs/bert.yaml
```

**CLI overrides** — model, dataset split, max length:

```bash
uv run python -m giga_cloud_little_demo.bert.train \
  --config configs/bert.yaml \
  --model_name bert-base-uncased \
  --dataset_split "train[:500]" \
  --eval_split "validation[:200]" \
  --max_length 256
```

**Infer** (CLI):

```bash
uv run python -m giga_cloud_little_demo.bert.infer --model_dir artifacts/bert_sst2 --text "I like these job requirements!"
```

---

### Mistral

**Train** with HF backend:

```bash
make mistral-train BACKEND=hf
```

**Train** with Unsloth (faster):

```bash
make mistral-train BACKEND=unsloth
```

**CLI overrides** — model, dataset split, max seq length:

```bash
uv run python -m giga_cloud_little_demo.mistral.train \
  --config configs/mistral.yaml \
  --backend hf \
  --model_name mistralai/Mistral-7B-v0.1 \
  --dataset_split "train_sft[:500]" \
  --max_seq_len 768
```

**Infer** (CLI):

```bash
uv run python -m giga_cloud_little_demo.mistral.infer \
  --base_model mistralai/Mistral-7B-Instruct-v0.2 \
  --adapter_dir artifacts/mistral_lora \
  --prompt "User: What cloud provider company do?\nAssistant:" \
  --max_new_tokens 128
```

---

### FastAPI Service

If you don't want to wait each time models loads from disk for each request you need to run the service and call it over HTTP, rather than running `infer.py` each time:

**Run:**

```bash
make start    # background
make serve    # foreground (or: uv run uvicorn giga_cloud_little_demo.service.app:app --host 0.0.0.0 --port 8000)
```

After the service is up, run `make warmup` to load models and warm the KV-cache (first real request will be faster).

Models are loaded lazily on first request. Set paths via env:

- `BERT_DIR` — BERT checkpoint (default: `artifacts/bert_sst2`)

**Async:** Endpoints are async. Inference runs in a thread pool (`asyncio.to_thread`) so the event loop stays responsive and concurrent requests can be handled without blocking.

- `MISTRAL_BASE` — Mistral base model (default: `mistralai/Mistral-7B-Instruct-v0.2`)
- `MISTRAL_ADAPTER` — LoRA adapter dir (default: `artifacts/mistral_lora`)

**Test with curl:**

```bash
# Health
curl http://localhost:8000/health

# BERT
curl -X POST http://localhost:8000/bert/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"I like these job requirements!"}'

# Mistral
curl -X POST http://localhost:8000/mistral/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt":"User: How to find normal job?\nAssistant:","max_new_tokens":100,"temperature":0.7}'
```

---

## API Reference

### `GET /health`

Health check.

**Response:** `{"ok": true}`

---

### `POST /bert/predict`

Sequence classification with BERT.

**Request:**

```json
{
  "text": "I like these job requirements!"
}
```

**Response:**

```json
{
  "label": 1,
  "probs": [0.02, 0.98]
}
```

---

### `POST /mistral/generate`

Text generation with Mistral + LoRA.

**Request:**

```json
{
  "prompt": "User: How to find normal job?\nAssistant:",
  "max_new_tokens": 128,
  "temperature": 0.7
}
```

**Response:**

```json
{
  "text": "To find a normal job, start by updating your resume and checking job boards like LinkedIn or Indeed. Network with people in your field, apply to roles that match your skills, and prepare for interviews."
}
```

---

## Docker

**Build** (from project root — context must include `pyproject.toml`, `src/`, etc.):

```bash
docker build -f docker/Dockerfile -t giga-cloud-little-demo .
```

**Run** (CPU — BERT works; Mistral will be slow without GPU):

```bash
docker run -p 8000:8000 \
  -v "$(pwd)/artifacts:/app/artifacts" \
  -e BERT_DIR=/app/artifacts/bert_sst2 \
  -e MISTRAL_ADAPTER=/app/artifacts/mistral_lora \
  giga-cloud-little-demo
```

**Run with GPU** (for Mistral inference):

```bash
docker run -p 8000:8000 --gpus all \
  -v "$(pwd)/artifacts:/app/artifacts" \
  -e BERT_DIR=/app/artifacts/bert_sst2 \
  -e MISTRAL_ADAPTER=/app/artifacts/mistral_lora \
  giga-cloud-little-demo:gpu
```

Build the GPU image:

```bash
docker build -f docker/Dockerfile.gpu -t giga-cloud-little-demo:gpu .
```

Ensure `artifacts/` contains trained models (BERT: `bert_sst2/`, Mistral: `mistral_lora/` or `mistral_lora_unsloth/`).

---

## RunPod

Deploy the API on RunPod with GPU for Mistral inference.

### 1. Build and push the GPU image

```bash
docker build -f docker/Dockerfile.gpu -t giga-cloud-little-demo:gpu .
docker tag giga-cloud-little-demo:gpu YOUR_DOCKERHUB_USER/giga-cloud-little-demo:gpu
docker push YOUR_DOCKERHUB_USER/giga-cloud-little-demo:gpu
```

(Or use GitHub Container Registry instead of Docker Hub.)

### 2. Create a Pod on RunPod

1. **Deploy** → **Pods** → **Deploy**
2. **Image:** `YOUR_DOCKERHUB_USER/giga-cloud-little-demo:gpu` (Custom Image)
3. **GPU:** RTX A4000 (16GB) or A5000 (24GB) for Mistral 7B
4. **Container Disk:** 20GB+
5. **Expose HTTP Ports:** `8000`
6. **Volume (optional):** mount a volume at `/app/artifacts` if you have pre-trained models there

### 3. Environment variables

If using a volume with models:


| Variable          | Example                                                                |
| ----------------- | ---------------------------------------------------------------------- |
| `BERT_DIR`        | `/app/artifacts/bert_sst2`                                             |
| `MISTRAL_ADAPTER` | `/app/artifacts/mistral_lora` or `/app/artifacts/mistral_lora_unsloth` |


### 4. Access the API

After the pod starts, use the proxy URL:

```
https://<pod-id>-8000.proxy.runpod.net
```

```bash
curl https://<pod-id>-8000.proxy.runpod.net/health
curl -X POST https://<pod-id>-8000.proxy.runpod.net/mistral/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt":"User: What cloud provider company do?\nAssistant:","max_new_tokens":100}'
```

### Training on RunPod

SSH into a GPU pod, clone the repo, and run:

```bash
make install-hf && make mistral-train BACKEND=hf
# or
make install-unsloth && make mistral-train BACKEND=unsloth
```

---

## Experiment Tracking

Both BERT and Mistral training support **W&B** and **MLflow** when enabled in config. If login isn't done or tracking fails, the code skips it gracefully (no crash).

---

### W&B (Weights & Biases)

If `log_wandb: true` in `configs/bert.yaml` (or `configs/mistral.yaml`), you'll see `"W&B run…"` and a link in the console when training starts.

**One-time setup:**

```bash
wandb login
```

**Optional — set project:**

```bash
export WANDB_PROJECT=giga-cloud-little-demo
```

**Where to view:** [wandb.ai](https://wandb.ai) → Runs → metrics/logs.

---

### MLflow

If `log_mlflow: true` in config, runs are logged to a local folder (default: `./mlruns`, i.e. `MLFLOW_TRACKING_URI=file:./mlruns`).

**View the UI:**

```bash
uv run mlflow ui --backend-store-uri ./mlruns --host 0.0.0.0 --port 5000
```

Open in browser: [http://localhost:5000](http://localhost:5000) (or the RunPod port if remote).

---

**Disable in YAML:** `log_wandb: false`, `log_mlflow: false`.

---

## Environment Variables

Copy `.env.example` to `.env` and adjust:


| Variable              | Description                          |
| --------------------- | ------------------------------------ |
| `HF_TOKEN`            | HuggingFace token (for gated models) |
| `PORT`                | Service port (default: 8000)         |
| `HOST`                | Service host (default: 0.0.0.0)      |
| `DATA_DIR`            | Data directory                       |
| `ARTIFACTS_DIR`       | Model outputs directory              |
| `BERT_DIR`            | BERT model path (service)            |
| `MISTRAL_BASE`        | Mistral base model (service)         |
| `MISTRAL_ADAPTER`     | Mistral LoRA adapter path (service)  |
| `WANDB_PROJECT`       | Weights & Biases project             |
| `MLFLOW_TRACKING_URI` | MLflow tracking URI                  |
| `LLM_BACKEND`         | Mistral backend: `hf` or `unsloth`   |


---

## Make Commands


| Command                              | Description                                                                           |
| ------------------------------------ | ------------------------------------------------------------------------------------- |
| `make install-hf`                    | Create HF env (`.venv`) — Transformers, PEFT, TRL                                     |
| `make install-unsloth`               | Create Unsloth env (`.venv-unsloth`) — faster Mistral                                 |
| `make fmt`                           | Format code (ruff + black)                                                            |
| `make lint`                          | Run ruff check                                                                        |
| `make test`                          | Run pytest                                                                            |
| `make check`                         | Lint + test                                                                           |
| `make bert-train`                    | Train BERT                                                                            |
| `make mistral-train BACKEND=hf`      | Train Mistral LoRA (HF backend)                                                       |
| `make mistral-train BACKEND=unsloth` | Train Mistral LoRA (Unsloth backend)                                                  |
| `make all-hf`                        | Full run: BERT + Mistral (HF) + start + warmup + bench + smoke                        |
| `make all-unsloth`                   | Full run: BERT + Mistral (Unsloth) + start + warmup + bench + smoke                   |
| `make start`                         | Start service in background (writes PID to `.uvicorn.pid`)                            |
| `make serve`                         | Start service in foreground                                                           |
| `make warmup`                        | Call `/health`, `/bert/predict`, `/mistral/generate` to load models and warm KV-cache |
| `make stop`                          | Stop background service                                                               |
| `make status`                        | Show service PID and status                                                           |
| `make all`                           | BERT + Mistral (if CUDA) + start + warmup                                             |
| `make bench`                         | Benchmark (warmup.py)                                                                 |
| `make smoke`                         | Smoke test                                                                            |


**Environments:** `mistral-train` uses `.venv` for HF or `.venv-unsloth` for Unsloth. Service, lint, test always use HF env.

---

## Testing

Tests live in `tests/` and run with pytest. CI (`.github/workflows/ci.yml`) runs lint and tests on push/PR.

```bash
make test
# or
uv run pytest -q
```


| Test                         | Description                                                 |
| ---------------------------- | ----------------------------------------------------------- |
| `test_configs.py`            | Loads `bert.yaml` and `mistral.yaml`, asserts required keys |
| `test_api_health.py`         | FastAPI `/health` returns 200 and `{"ok": true}`            |
| `test_api_bert_mocked.py`    | `/bert/predict` with mocked tokenizer/model (no GPU)        |
| `test_api_mistral_mocked.py` | `/mistral/generate` with mocked tokenizer/model (no GPU)    |


---

BERT and Mistral API tests use dummy models so they run without downloading weights or GPU.
Tests validate API contracts, configuration integrity, and service behavior.

## Data Versioning

The structure supports DVC-based artifact tracking, though external datasets are primarily sourced from Hugging Face.

---

## Smoke Test

```bash
make smoke
```

```bash
BASE_URL=http://localhost:8000 bash scripts/smoke_test.sh
```

---

## Scope & Extensions

This demo focuses on fine-tuning and serving Transformer models (BERT and Mistral with LoRA).

Beyond this demo, I have experience building:
- Retrieval-Augmented Generation (RAG) systems using vector databases such as Qdrant and Chroma
- Multi-agent LLM systems using frameworks like LangChain, LangGraph, and LlamaIndex
- Tool-augmented agents and structured LLM pipelines

These components are not implemented in this repository but can be integrated on top of the existing architecture.
