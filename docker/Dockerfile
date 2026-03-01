FROM python:3.11-slim

WORKDIR /app

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# environment variables
ENV UV_PROJECT_ENVIRONMENT=/app/.venv
ENV PATH="/app/.venv/bin:$PATH"
ENV PYTHONPATH=/app/src
ENV PYTHONUNBUFFERED=1

# HF caches 
ENV HF_HOME=/app/.cache/huggingface
ENV TRANSFORMERS_CACHE=/app/.cache/huggingface
ENV HF_DATASETS_CACHE=/app/.cache/huggingface/datasets

COPY pyproject.toml uv.lock ./
COPY src ./src
COPY configs ./configs


# Copy project files
COPY pyproject.toml uv.lock ./
COPY src ./src
COPY configs ./configs

# Install dependencies — HF backend only (no Unsloth)
RUN uv sync --frozen --no-dev --extra hf
ENV PATH="/app/.venv/bin:$PATH"

ENV PYTHONPATH=/app/src
ENV PYTHONUNBUFFERED=1

RUN uv sync --frozen --no-dev --extra hf \
 && python -c "import sys; print(sys.executable)" \
 && python -c "import transformers, torch; print('ok', transformers.__version__, torch.__version__)"


EXPOSE 8000

CMD ["uvicorn", "giga_cloud_little_demo.service.app:app", "--host", "0.0.0.0", "--port", "8000"]
