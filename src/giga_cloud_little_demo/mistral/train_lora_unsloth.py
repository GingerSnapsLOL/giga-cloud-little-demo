from __future__ import annotations

from unsloth import FastLanguageModel
import inspect
from typing import Any, Dict

from datasets import load_dataset
from transformers import TrainingArguments
from trl import SFTTrainer

from giga_cloud_little_demo.common.config import ensure_dir
from giga_cloud_little_demo.common.seed import set_seed
from giga_cloud_little_demo.common.tracking import tracking_run


def _format_ultrachat(example: dict) -> dict:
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


def train_unsloth(cfg: Dict[str, Any]) -> None:
    set_seed(int(cfg.get("seed", 1488)))


    model_name = cfg.get("model_name", "mistralai/Mistral-7B-Instruct-v0.2")
    output_dir = ensure_dir(cfg.get("output_dir_unsloth", cfg.get("output_dir", "artifacts/mistral_lora_unsloth")))
    max_seq_len = int(cfg.get("max_seq_len", 1024))

    dataset_name = cfg.get("dataset_name", "HuggingFaceH4/ultrachat_200k")
    dataset_split = cfg.get("dataset_split", "train_sft[:1000]")
    ds = load_dataset(dataset_name, split=dataset_split).map(_format_ultrachat)
    # ds has "text"

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_len,
        dtype=None,
        load_in_4bit=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=int(cfg.get("lora_r", 16)),
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha=int(cfg.get("lora_alpha", 16)),
        lora_dropout=float(cfg.get("lora_dropout", 0.05)),
        bias="none",
        use_gradient_checkpointing=True,
        random_state=int(cfg.get("seed", 1488)),
    )

    per_device_bs = int(cfg.get("batch_size", 1))
    grad_accum = int(cfg.get("grad_accum", 8))
    lr = float(cfg.get("lr", 2e-4))
    epochs = float(cfg.get("epochs", 1))

    args = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        per_device_train_batch_size=per_device_bs,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        num_train_epochs=epochs,
        bf16=True,
        logging_steps=10,
        save_steps=200,
        save_total_limit=2,
        report_to=[],

    )

    run_name = cfg.get("run_name", "mistral_lora_unsloth")
    with tracking_run(cfg, run_name):
        kwargs = dict(
            model=model,
            train_dataset=ds,
            args=args,
            dataset_text_field="text",
            max_seq_length=max_seq_len,
        )

        sig = inspect.signature(SFTTrainer.__init__)
        if "processing_class" in sig.parameters:
            kwargs["processing_class"] = tokenizer
        else:
            kwargs["tokenizer"] = tokenizer

        trainer = SFTTrainer(**kwargs)
        trainer.train()

    trainer.model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    print(f"Saved Unsloth LoRA adapter to: {output_dir}")