from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mistralai/Mistral-7B-Instruct-v0.2")
    ap.add_argument("--adapter", default="artifacts/mistral_lora")
    ap.add_argument("--prompt", default="User: Say hi in one sentence.\nAssistant:")
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.2)
    args = ap.parse_args()

    adapter_dir = Path(args.adapter)
    if not adapter_dir.exists():
        raise SystemExit(f"Adapter not found: {adapter_dir}")

    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        device_map="auto",
        dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float16,
    )
    model = PeftModel.from_pretrained(model, str(adapter_dir))
    model.eval()

    inputs = tok(args.prompt, return_tensors="pt").to(model.device)

    t0 = time.time()
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            do_sample=args.temperature > 0,
        )
    dt = time.time() - t0

    text = tok.decode(out[0], skip_special_tokens=True)
    new_tokens = int(out.shape[-1] - inputs["input_ids"].shape[-1])
    tps = new_tokens / dt if dt > 0 else 0.0

    print(text)
    print(f"\n[infer] new_tokens={new_tokens}  time={dt:.2f}s  tokens/sec={tps:.2f}")


if __name__ == "__main__":
    main()