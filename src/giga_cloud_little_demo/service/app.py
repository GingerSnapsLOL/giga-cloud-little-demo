from __future__ import annotations

import asyncio
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException

from giga_cloud_little_demo.service.schemas import (
    BertPredictRequest,
    BertPredictResponse,
    MistralGenerateRequest,
    MistralGenerateResponse,
)

# --- Concurrency controls ---
_BERT_INIT_LOCK = threading.Lock()
_MISTRAL_INIT_LOCK = threading.Lock()

_BERT_CONCURRENCY = int(os.environ.get("BERT_CONCURRENCY", "4"))
_MISTRAL_CONCURRENCY = int(os.environ.get("MISTRAL_CONCURRENCY", "1"))

_BERT_SEM = asyncio.Semaphore(_BERT_CONCURRENCY)
_MISTRAL_SEM = asyncio.Semaphore(_MISTRAL_CONCURRENCY)

# --- Lazy-loaded globals ---
_bert_tok = None
_bert_model = None

_mistral_tok = None
_mistral_model = None


def _load_bert() -> None:
    """Thread-safe lazy init for BERT."""
    global _bert_tok, _bert_model
    if _bert_tok is not None and _bert_model is not None:
        return
    with _BERT_INIT_LOCK:
        if _bert_tok is not None and _bert_model is not None:
            return

        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        model_dir = Path(os.environ.get("BERT_DIR", "artifacts/bert_sst2"))
        _bert_tok = AutoTokenizer.from_pretrained(model_dir)
        _bert_model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        _bert_model.eval()


def _load_mistral() -> None:
    """Thread-safe lazy init for Mistral + LoRA adapter."""
    global _mistral_tok, _mistral_model
    if _mistral_tok is not None and _mistral_model is not None:
        return
    with _MISTRAL_INIT_LOCK:
        if _mistral_tok is not None and _mistral_model is not None:
            return

        adapter_dir = os.environ.get("MISTRAL_ADAPTER", "artifacts/mistral_lora")
        if not Path(adapter_dir).exists():
            raise RuntimeError(f"Mistral adapter not found: {adapter_dir}. Train it first.")

        base_model = os.environ.get("MISTRAL_BASE", "mistralai/Mistral-7B-Instruct-v0.2")

        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        _mistral_tok = AutoTokenizer.from_pretrained(base_model, use_fast=True)
        if _mistral_tok.pad_token is None:
            _mistral_tok.pad_token = _mistral_tok.eos_token

        # dtype: prefer bf16 on CUDA, else fp16 on CUDA, else fp32 on CPU
        if torch.cuda.is_available():
            dtype = torch.bfloat16
        else:
            dtype = torch.float32

        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            device_map="auto",
            torch_dtype=dtype,
        )
        model = PeftModel.from_pretrained(model, adapter_dir)
        model.eval()
        _mistral_model = model


def _bert_predict_sync(req: BertPredictRequest) -> BertPredictResponse:
    _load_bert()
    t0 = time.time()
    inputs = _bert_tok(req.text, return_tensors="pt", truncation=True, max_length=256)
    with torch.no_grad():
        logits = _bert_model(**inputs).logits
        probs = torch.softmax(logits, dim=-1).squeeze(0).tolist()
        label = int(torch.argmax(logits, dim=-1).item())
    ms = int((time.time() - t0) * 1000)
    print(f"BERT prediction took {ms}ms")
    return BertPredictResponse(label=label, probs=probs)


def _mistral_generate_sync(req: MistralGenerateRequest) -> MistralGenerateResponse:
    _load_mistral()
    t0 = time.time()
    inputs = _mistral_tok(req.prompt, return_tensors="pt").to(_mistral_model.device)
    with torch.no_grad():
        out = _mistral_model.generate(
            **inputs,
            max_new_tokens=req.max_new_tokens,
            do_sample=True,
            temperature=req.temperature,
        )
    text = _mistral_tok.decode(out[0], skip_special_tokens=True)
    ms = int((time.time() - t0) * 1000)
    print(f"Mistral generation took {ms}ms")
    return MistralGenerateResponse(text=text)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Optional preload for demos: PRELOAD=1
    if os.environ.get("PRELOAD", "0") == "1":
        # do heavy loads in background threads so event loop won't block startup
        await asyncio.to_thread(_load_bert)
        # Mistral may be absent on CPU demo, so don't crash the app on startup
        try:
            await asyncio.to_thread(_load_mistral)
        except Exception as e:
            print(f"[lifespan] skipping mistral preload: {e}")
    yield


app = FastAPI(title="giga-cloud-little-demo", version="0.1.0", lifespan=lifespan)


@app.get("/health")
async def health():
    return {"ok": True}


@app.post("/bert/predict", response_model=BertPredictResponse)
async def bert_predict(req: BertPredictRequest):
    try:
        async with _BERT_SEM:
            return await asyncio.to_thread(_bert_predict_sync, req)
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"BERT model not available: {e}")


@app.post("/mistral/generate", response_model=MistralGenerateResponse)
async def mistral_generate(req: MistralGenerateRequest):
    try:
        async with _MISTRAL_SEM:
            return await asyncio.to_thread(_mistral_generate_sync, req)
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Mistral model not available: {e}")