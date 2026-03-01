HOST ?= http://localhost:8000
BACKEND ?= hf

PID_FILE := .uvicorn.pid
MISTRAL_ADAPTER ?= artifacts/mistral_lora
MISTRAL_ADAPTER_UNSLOTH ?= artifacts/mistral_lora_unsloth

VENV_HF := .venv-hf
VENV_UNSLOTH := .venv-unsloth

MLFLOW_URI ?= file:./mlruns
MLFLOW_PORT ?= 5000

# Helpers: run command inside a chosen venv
define UV_IN_ENV
	UV_PROJECT_ENVIRONMENT=$(1) uv $(2)
endef

.PHONY: install-hf install-unsloth env-hf env-unsloth \
        bert-train mistral-train start serve warmup stop status \
        all all-hf all-unsloth maybe-mistral \
        lint fmt test check bench smoke mistral-infer mistral-compare

# --------------------
# Environments
# --------------------

env-hf:
	uv venv -p 3.11 --allow-existing $(VENV_HF)
	$(call UV_IN_ENV,$(VENV_HF),sync --extra hf)

env-unsloth:
	uv venv -p 3.11 --allow-existing $(VENV_UNSLOTH)
	$(call UV_IN_ENV,$(VENV_UNSLOTH),sync --extra unsloth)

install-hf:
	rm -rf $(VENV_HF)
	uv venv $(VENV_HF)
	$(call UV_IN_ENV,$(VENV_HF),sync --extra hf)

install-unsloth:
	rm -rf $(VENV_UNSLOTH)
	uv venv $(VENV_UNSLOTH)
	$(call UV_IN_ENV,$(VENV_UNSLOTH),sync --extra unsloth)

# Which venv to use for Mistral training
.PHONY: env-hf env-unsloth bert-train mistral-train


# --------------------
# Train
# --------------------
mistral-train:
ifeq ($(BACKEND),unsloth)
	$(MAKE) env-unsloth
	$(call UV_IN_ENV,$(VENV_UNSLOTH),run python -m giga_cloud_little_demo.mistral.train --config configs/mistral.yaml --backend unsloth)
else
	$(MAKE) env-hf
	$(call UV_IN_ENV,$(VENV_HF),run python -m giga_cloud_little_demo.mistral.train --config configs/mistral.yaml --backend hf)
endif

bert-train:
	$(MAKE) env-hf
	$(call UV_IN_ENV,$(VENV_HF),run python -m giga_cloud_little_demo.bert.train --config configs/bert.yaml)

# --------------------
# Service control (HF env only, always)
# --------------------
start:
	$(MAKE) env-hf
	@echo "[service] starting on 0.0.0.0:8000 ..."
	@$(call UV_IN_ENV,$(VENV_HF),run uvicorn giga_cloud_little_demo.service.app:app --host 0.0.0.0 --port 8000) & echo $$! > $(PID_FILE)
	@sleep 1
	@echo "[service] pid=$$(cat $(PID_FILE))"

serve:
	$(MAKE) env-hf
	$(call UV_IN_ENV,$(VENV_HF),run uvicorn giga_cloud_little_demo.service.app:app --host 0.0.0.0 --port 8000)

warmup:
	$(MAKE) env-hf
	@HOST=$(HOST) ./scripts/warmup.sh

stop:
	@if [ -f "$(PID_FILE)" ]; then \
	  PID=$$(cat $(PID_FILE)); \
	  echo "[service] stopping pid=$$PID"; \
	  kill $$PID || true; \
	  rm -f $(PID_FILE); \
	else \
	  echo "[service] no pid file ($(PID_FILE))"; \
	fi

status:
	@if [ -f "$(PID_FILE)" ]; then \
	  PID=$$(cat $(PID_FILE)); \
	  echo "[service] pid=$$PID"; \
	  ps -p $$PID || true; \
	else \
	  echo "[service] not running (no pid file)"; \
	fi

# --------------------
# Flows
# --------------------
maybe-mistral:
	$(MAKE) env-hf
	@$(call UV_IN_ENV,$(VENV_HF),run python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)") \
	  && (echo "[all] CUDA detected -> training Mistral LoRA (backend=$(BACKEND))"; $(MAKE) mistral-train BACKEND=$(BACKEND)) \
	  || echo "[all] CUDA not detected -> skipping Mistral training"

all: bert-train maybe-mistral start warmup
	@echo "[all] done. Service should be running at $(HOST)"

all-hf:
	$(MAKE) bert-train
	$(MAKE) mistral-train BACKEND=hf
	$(MAKE) start
	$(MAKE) warmup
	$(MAKE) bench
	$(MAKE) smoke

all-unsloth:
	$(MAKE) bert-train
	$(MAKE) mistral-train BACKEND=unsloth
	$(MAKE) start
	$(MAKE) warmup
	$(MAKE) bench
	$(MAKE) smoke

# --------------------
# Quality (HF env)
# --------------------
lint:
	$(MAKE) env-hf
	$(call UV_IN_ENV,$(VENV_HF),run ruff check .)

fmt:
	$(MAKE) env-hf
	$(call UV_IN_ENV,$(VENV_HF),run ruff check --fix .)
	$(call UV_IN_ENV,$(VENV_HF),run black .)

test:
	$(MAKE) env-hf
	$(call UV_IN_ENV,$(VENV_HF),run pytest -q)

check: lint test

mlflow:
	$(MAKE) env-hf
	@echo "MLflow UI: http://localhost:$(MLFLOW_PORT)"
	@MLFLOW_TRACKING_URI=$(MLFLOW_URI) \
	$(call UV_IN_ENV,$(VENV_HF),run python -m mlflow ui --backend-store-uri $(MLFLOW_URI) --host 0.0.0.0 --port $(MLFLOW_PORT))

# --------------------
# Benchmark / Smoke (HF env only)
# --------------------
bench:
	$(MAKE) env-hf
	@HOST=$(HOST) $(call UV_IN_ENV,$(VENV_HF),run python scripts/warmup.py --host $(HOST) --samples 15)

smoke:
	$(MAKE) env-hf
	$(call UV_IN_ENV,$(VENV_HF),run bash scripts/smoke_test.sh)

# --------------------
# Utility
# --------------------
mistral-infer:
	$(MAKE) env-hf
	$(call UV_IN_ENV,$(VENV_HF),run python -m giga_cloud_little_demo.mistral.infer --adapter $(MISTRAL_ADAPTER))

mistral-compare:
	$(MAKE) env-hf
	$(call UV_IN_ENV,$(VENV_HF),run python scripts/compare_mistral.py --config configs/mistral.yaml --adapter-hf $(MISTRAL_ADAPTER) --adapter-unsloth $(MISTRAL_ADAPTER_UNSLOTH))
