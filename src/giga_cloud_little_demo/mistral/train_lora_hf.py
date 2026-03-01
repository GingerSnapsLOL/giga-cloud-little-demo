from __future__ import annotations

from typing import Any, Dict
import json
import time
import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTTrainer, SFTConfig
from giga_cloud_little_demo.common.config import ensure_dir
from giga_cloud_little_demo.common.seed import set_seed
from giga_cloud_little_demo.common.tracking import tracking_run

from giga_cloud_little_demo.common.metrics import count_tokens_texts, cuda_mem_mb, perplexity_from_loss
from giga_cloud_little_demo.common.tracking import log_metrics

def _format_ultrachat(example: dict) -> dict:
    # ultrachat_200k: messages [{role, content}, ...]
    msgs = example.get("messages", [])
    user = ""
    assistant = ""
    for m in msgs:
        if m.get("role") == "user" and not user:
            user = m.get("content", "")
        if m.get("role") == "assistant" and not assistant:
            assistant = m.get("content", "")
    text = f"User: {user}\nAssistant: {assistant}".strip()
    return {"text": text}


def train_hf(cfg: Dict[str, Any]) -> None:
    set_seed(int(cfg.get("seed", 1488)))

    model_name = cfg.get("model_name", "mistralai/Mistral-7B-Instruct-v0.2")
    output_dir = ensure_dir(cfg.get("output_dir", "artifacts/mistral_lora"))
    max_seq_len = int(cfg.get("max_seq_len", 1024))
    load_in_4bit = bool(cfg.get("load_in_4bit", True))

    # Dataset (demo)
    dataset_name = cfg.get("dataset_name", "HuggingFaceH4/ultrachat_200k")
    train_split = cfg.get("train_split", "train_sft[:1000]")
    eval_split = cfg.get("eval_split", "test_sft[:200]")

    train_ds = load_dataset(dataset_name, split=train_split)
    train_ds = train_ds.map(_format_ultrachat, remove_columns=train_ds.column_names)

    eval_ds = load_dataset(dataset_name, split=eval_split) if eval_split else None
    if eval_ds is not None:
        eval_ds = eval_ds.map(_format_ultrachat, remove_columns=eval_ds.column_names)

    assert "text" in train_ds.column_names, train_ds.column_names
    if eval_ds is not None:
        assert "text" in eval_ds.column_names, eval_ds.column_names

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Approx tokens in training set for throughput estimation
    sample_texts = train_ds["text"] if "text" in train_ds.column_names else [r["text"] for r in train_ds]
    approx_tokens = count_tokens_texts(tokenizer, sample_texts, max_samples=min(len(train_ds), 512), max_length=max_seq_len)
    tokens_per_sample = approx_tokens / max(1, min(len(train_ds), 512))
    approx_total_tokens = int(tokens_per_sample * len(train_ds))

    # Model (4-bit)
    bnb_cfg = None
    if load_in_4bit:
        from transformers import BitsAndBytesConfig

        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float16,
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_cfg,
        device_map="auto",
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float16,
    )

    model = prepare_model_for_kbit_training(model)

    lora_r = int(cfg.get("lora_r", 16))
    lora_alpha = int(cfg.get("lora_alpha", 16))
    lora_dropout = float(cfg.get("lora_dropout", 0.05))

    lora = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)

    # Train args (24GB safe-ish defaults)
    per_device_bs = int(cfg.get("batch_size", 1))
    grad_accum = int(cfg.get("grad_accum", 8))
    lr = float(cfg.get("lr", 2e-4))
    epochs = float(cfg.get("epochs", 1))

    sft_args = SFTConfig(
        output_dir=str(output_dir / "checkpoints"),
        per_device_train_batch_size=per_device_bs,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        num_train_epochs=epochs,
        logging_steps=10,
        save_steps=200,
        save_total_limit=2,
        report_to=[],
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        eval_strategy="steps",
        eval_steps=50,
        fp16=False,
        bf16=True,
        dataset_text_field="text",
        max_length=max_seq_len,
        packing=False,
    )

    run_name = cfg.get("run_name", "mistral_lora_hf")
    with tracking_run(cfg, run_name):

        trainer = SFTTrainer(
            model=model,
            args=sft_args,
            train_dataset=train_ds,
            eval_dataset=eval_ds,
            processing_class=tokenizer,  # TRL 0.29 + transformers 5.2
        )

        t0 = time.time()           
        trainer.train()
        train_sec = time.time() - t0

        # Optional evaluation (small)
        metrics = {"train_runtime_sec": float(train_sec),
                "approx_train_tokens": float(approx_total_tokens),
                "train_tokens_per_sec": float(approx_total_tokens / train_sec) if train_sec > 0 else 0.0,
                "cuda_max_mem_mb": float(cuda_mem_mb())}

        try:
            ev = trainer.evaluate()
            if "eval_loss" in ev:
                metrics["eval_loss"] = float(ev["eval_loss"])
                metrics["perplexity"] = float(perplexity_from_loss(float(ev["eval_loss"])))
        except Exception as e:
            print(f"[metrics] evaluate failed: {e}")

        log_metrics(cfg, metrics)
        with open(str(output_dir / "metrics.json"), "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        print("[metrics]", metrics)


    # Save adapter + tokenizer
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    print(f"Saved LoRA adapter to: {output_dir}")