import types
import torch
from fastapi.testclient import TestClient

import giga_cloud_little_demo.service.app as service


class DummyTok:
    def __call__(self, text, return_tensors="pt", truncation=True, max_length=256):
        return {"input_ids": torch.tensor([[1, 2, 3]]), "attention_mask": torch.tensor([[1, 1, 1]])}


class DummyBert:
    def __init__(self):
        self.device = torch.device("cpu")

    def eval(self):
        return self

    def __call__(self, **inputs):
        # logits for 2 classes
        logits = torch.tensor([[0.1, 0.9]])
        return types.SimpleNamespace(logits=logits)


def test_bert_predict_mock(monkeypatch):
    # Inject dummy tokenizer/model and bypass load_bert
    service._bert_tok = DummyTok()
    service._bert_model = DummyBert()

    client = TestClient(service.app)
    r = client.post("/bert/predict", json={"text": "hello"})
    assert r.status_code == 200
    data = r.json()
    assert data["label"] in (0, 1)
    assert len(data["probs"]) == 2