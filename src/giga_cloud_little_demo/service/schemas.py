from __future__ import annotations

from pydantic import BaseModel, Field


class BertPredictRequest(BaseModel):
    text: str = Field(..., min_length=1)


class BertPredictResponse(BaseModel):
    label: int
    probs: list[float]


class MistralGenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    max_new_tokens: int = 128
    temperature: float = 0.7


class MistralGenerateResponse(BaseModel):
    text: str