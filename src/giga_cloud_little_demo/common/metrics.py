from __future__ import annotations

import math
from typing import Iterable, Optional

import torch


def perplexity_from_loss(loss: float) -> float:
    try:
        return float(math.exp(loss))
    except OverflowError:
        return float("inf")


def count_tokens_texts(tokenizer, texts: Iterable[str], max_samples: Optional[int] = None, max_length: int = 2048) -> int:
    """
    Approx token count for throughput. Uses tokenizer, truncates to max_length.
    """
    total = 0
    n = 0
    for t in texts:
        if max_samples is not None and n >= max_samples:
            break
        ids = tokenizer(t, truncation=True, max_length=max_length, add_special_tokens=True).get("input_ids", [])
        total += len(ids)
        n += 1
    return int(total)


def cuda_mem_mb() -> float:
    if torch.cuda.is_available():
        return float(torch.cuda.max_memory_allocated() / (1024**2))
    return 0.