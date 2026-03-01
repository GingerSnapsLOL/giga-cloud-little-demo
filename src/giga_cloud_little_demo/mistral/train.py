import argparse
import os
import sys
from pathlib import Path

import yaml


def _load_cfg(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="Path to YAML config")
    p.add_argument(
        "--backend",
        choices=["hf", "unsloth"],
        default=os.environ.get("LLM_BACKEND", "hf"),
        help="Training backend: hf (Transformers+PEFT+TRL) or unsloth (fast QLoRA)",
    )
    p.add_argument("--model_name", default=None, help="Override model name (e.g. mistralai/Mistral-7B-v0.1)")
    p.add_argument("--dataset_split", default=None, help="Override dataset split (e.g. train_sft[:500])")
    p.add_argument("--max_seq_len", type=int, default=None, help="Override max sequence length")
    args = p.parse_args()

    cfg = _load_cfg(args.config)
    if args.model_name:
        cfg["model_name"] = args.model_name
    if args.dataset_split:
        cfg["dataset_split"] = args.dataset_split
    if args.max_seq_len is not None:
        cfg["max_seq_len"] = args.max_seq_len
    out_dir = Path(cfg.get("output_dir", "artifacts/mistral_lora"))
    out_dir.mkdir(parents=True, exist_ok=True)

    # Basic check: Mistral fine-tune typically requires GPU
    try:
        import torch  # noqa
        import torch.cuda  # noqa

        if not torch.cuda.is_available():
            print("ERROR: CUDA GPU not found. Run Mistral training on RunPod or a CUDA machine.")
            sys.exit(2)
    except Exception as e:
        print(f"ERROR importing torch: {e}")
        sys.exit(2)

    if args.backend == "hf":
        from .train_lora_hf import train_hf

        train_hf(cfg)
    else:
        from .train_lora_unsloth import train_unsloth

        train_unsloth(cfg)


if __name__ == "__main__":
    main()