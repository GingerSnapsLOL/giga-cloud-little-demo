import argparse
import gc
import json
import math
from pathlib import Path
from typing import Any, Dict
import time
import torch
from torch.utils.data import DataLoader
import yaml
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)



@torch.inference_mode()
def evaluate_model_loop(model, tokenizer, eval_ds, batch_size=2, log_every=10):
    model.eval()
    device = next(model.parameters()).device

    eval_ds.set_format(type="torch", columns=["input_ids", "attention_mask"])
    dl = DataLoader(eval_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    t0 = time.time()
    total_loss = 0.0
    total_tokens = 0
    seen = 0

    print(f"[eval] start: bs={batch_size}, batches={len(dl)} on device={device}", flush=True)

    for step, batch in enumerate(dl, start=1):
        input_ids = batch["input_ids"].to(device)
        attn = batch["attention_mask"].to(device)

        labels = input_ids.clone()
        labels[attn == 0] = -100

        out = model(input_ids=input_ids, attention_mask=attn, labels=labels)
        loss = out.loss

        tokens = (labels != -100).sum().item()
        total_loss += loss.item() * tokens
        total_tokens += tokens
        seen += input_ids.size(0)

        if step % log_every == 0 or step == 1 or step == len(dl):
            elapsed = time.time() - t0
            tok_per_s = total_tokens / max(1e-9, elapsed)
            avg_loss = total_loss / max(1, total_tokens)
            print(
                f"[eval] step {step}/{len(dl)} samples={seen} "
                f"avg_loss={avg_loss:.4f} tok/s={tok_per_s:.1f} elapsed={elapsed:.1f}s",
                flush=True,
            )

    eval_loss = total_loss / max(1, total_tokens)
    ppl = float(math.exp(min(20.0, eval_loss)))

    elapsed = time.time() - t0
    print(f"[eval] done: loss={eval_loss:.6f} ppl={ppl:.4f} time={elapsed:.1f}s", flush=True)
    return {"eval_loss": float(eval_loss), "perplexity": float(ppl)}

def _format_ultrachat(example: Dict[str, Any]) -> Dict[str, str]:
    #  "messages": [{"role":"user"/"assistant", "content":"..."}]
    msgs = example.get("messages", [])
    parts = []
    for m in msgs:
        role = (m.get("role") or "").strip().lower()
        content = (m.get("content") or "").strip()
        if not content:
            continue
        if role == "user":
            parts.append(f"User: {content}")
        elif role == "assistant":
            parts.append(f"Assistant: {content}")
    text = "\n".join(parts).strip()
    if text and not text.endswith("\n"):
        text += "\n"
    return {"text": text}


def build_eval_dataset(dataset_name: str, eval_split: str):
    ds = load_dataset(dataset_name, split=eval_split)
    cols_to_remove = [c for c in ds.column_names if c != "messages"]
    ds = ds.map(_format_ultrachat, remove_columns=cols_to_remove)
    return ds



def tokenize(ds, tokenizer, max_len: int):
    def _tok(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_len,
            padding="max_length",   
        )
    cols_to_remove = [c for c in ds.column_names if c not in ("input_ids", "attention_mask")]
    ds = ds.map(_tok, batched=True, remove_columns=cols_to_remove)
    ds.set_format(type="torch", columns=["input_ids","attention_mask"])
    return ds

@torch.inference_mode()
def evaluate_model(model, tokenizer, eval_ds, use_trainer=True) -> Dict[str, float]:

    if use_trainer:
        pass

    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    args = TrainingArguments(
        output_dir="artifacts/_tmp_eval",
        per_device_eval_batch_size=1,
        dataloader_num_workers=0,
        report_to=[],

        fp16=False,
        bf16=torch.cuda.is_available(),
    )

    trainer = Trainer(
        model=model,
        args=args,
        eval_dataset=eval_ds,
        data_collator=collator,
        processing_class=tokenizer, 
    )

    out = trainer.evaluate()
    eval_loss = float(out["eval_loss"])
    ppl = float(math.exp(eval_loss)) if eval_loss < 50 else float("inf")
    return {"eval_loss": eval_loss, "perplexity": ppl}


def main():


    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/mistral.yaml")
    ap.add_argument("--adapter-hf", default="artifacts/mistral_lora", help="HF LoRA adapter path")
    ap.add_argument("--adapter-unsloth", default="artifacts/mistral_lora_unsloth", help="Unsloth LoRA adapter path")
    ap.add_argument("--max_seq_len", type=int, default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))

    model_name = cfg.get("model_name", "mistralai/Mistral-7B-Instruct-v0.2")
    dataset_name = cfg.get("dataset_name", "HuggingFaceH4/ultrachat_200k")
    eval_split = cfg.get("eval_split", cfg.get("eval_split_name", "test_sft[:200]"))
    max_len = int(args.max_seq_len or cfg.get("max_seq_len", 1024))

    print(f"[compare] model={model_name}")
    print(f"[compare] dataset={dataset_name} split={eval_split} max_len={max_len}")
    print(f"[compare] adapter-hf={args.adapter_hf} adapter-unsloth={args.adapter_unsloth}")

    if True:
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token



    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        eval_ds = build_eval_dataset(dataset_name, eval_split)
        eval_ds = tokenize(eval_ds, tokenizer, max_len)
        eval_ds.set_format(type="torch", columns=["input_ids", "attention_mask"])
    except Exception as e:
        print(f"[compare] failed to load/tokenize dataset: {e}")
        raise SystemExit(1) from e

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float16
    device_map = "cuda:0" if torch.cuda.is_available() else "auto"
    results = {}

    # 1. Baseline
    try:
        base = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map=device_map,
        )
    except Exception as e:
        print(f"[compare] failed to load base model: {e}")
        raise SystemExit(1) from e
    base.eval()
    results["baseline"] = evaluate_model_loop(base, tokenizer, eval_ds, batch_size=2)
    del base
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. HF LoRA
    adapter_hf = Path(args.adapter_hf)
    if adapter_hf.exists():
        ft_hf = None
        try:
            from peft import PeftModel
            ft_hf = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=dtype,
                device_map=device_map,
            )
            # Workaround for "unhashable type: set" when loading adapters saved with PEFT:
            # LoraConfig converts target_modules to set in __post_init__, which can break.
            # Load JSON and pass tuples so __post_init__ skips set conversion.
            adapter_config_path = adapter_hf / "adapter_config.json"
            peft_config = None
            if adapter_config_path.exists():
                cfg_dict = json.loads(adapter_config_path.read_text(encoding="utf-8"))
                for key in ("target_modules", "exclude_modules"):
                    if key in cfg_dict and isinstance(cfg_dict[key], list):
                        cfg_dict[key] = tuple(cfg_dict[key])
                # Drop keys not used by LoraConfig/PeftConfig constructor
                skip_keys = {"auto_mapping"}
                cfg_dict = {k: v for k, v in cfg_dict.items() if k not in skip_keys}
                from peft import LoraConfig
                peft_config = LoraConfig(**cfg_dict)
            ft_hf = PeftModel.from_pretrained(
                ft_hf, str(adapter_hf),
                config=peft_config if peft_config is not None else None,
            )
            ft_hf.eval()
            results["hf_lora"] = evaluate_model_loop(ft_hf, tokenizer, eval_ds, batch_size=2)
        except Exception as e:
            print(f"[compare] skip HF LoRA: {e}")
        finally:
            if ft_hf is not None:
                del ft_hf
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    else:
        print(f"[compare] skip HF LoRA: {adapter_hf} not found")

    # 3. Unsloth LoRA
    adapter_unsloth = Path(args.adapter_unsloth)
    if adapter_unsloth.exists():
        ft_unsloth = None
        try:
            from peft import PeftModel
            ft_unsloth = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=dtype,
                device_map=device_map,
            )
            # Same workaround as HF: avoid "unhashable type: set" via tuple config
            adapter_config_path = adapter_unsloth / "adapter_config.json"
            peft_config = None
            if adapter_config_path.exists():
                cfg_dict = json.loads(adapter_config_path.read_text(encoding="utf-8"))
                for key in ("target_modules", "exclude_modules"):
                    if key in cfg_dict and isinstance(cfg_dict[key], list):
                        cfg_dict[key] = tuple(cfg_dict[key])
                skip_keys = {"auto_mapping"}
                cfg_dict = {k: v for k, v in cfg_dict.items() if k not in skip_keys}
                from peft import LoraConfig
                peft_config = LoraConfig(**cfg_dict)
            ft_unsloth = PeftModel.from_pretrained(
                ft_unsloth, str(adapter_unsloth),
                config=peft_config if peft_config is not None else None,
            )
            ft_unsloth.eval()
            results["unsloth_lora"] = evaluate_model_loop(ft_unsloth, tokenizer, eval_ds, batch_size=2)
        except Exception as e:
            print(f"[compare] skip Unsloth LoRA: {e}")
        finally:
            if ft_unsloth is not None:
                del ft_unsloth
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    else:
        print(f"[compare] skip Unsloth LoRA: {adapter_unsloth} not found")

    # Summary
    base_metrics = results["baseline"]
    print("\n=== MISTRAL COMPARISON ===")
    print(f"{'model':<16} {'eval_loss':>12} {'perplexity':>12}")
    print("-" * 42)
    print(f"{'baseline':<16} {base_metrics['eval_loss']:>12.6f} {base_metrics['perplexity']:>12.4f}")
    for name, m in results.items():
        if name != "baseline":
            delta_loss = m["eval_loss"] - base_metrics["eval_loss"]
            delta_ppl = m["perplexity"] - base_metrics["perplexity"]
            print(f"{name:<16} {m['eval_loss']:>12.6f} {m['perplexity']:>12.4f}  (Δ {delta_loss:+.4f} / {delta_ppl:+.4f})")

    Path("artifacts").mkdir(exist_ok=True)
    out = {
        "results": results,
        "model_name": model_name,
        "dataset_name": dataset_name,
        "eval_split": eval_split,
        "max_seq_len": max_len,
    }
    Path("artifacts/mistral_compare.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\nSaved: artifacts/mistral_compare.json")


if __name__ == "__main__":
    main()