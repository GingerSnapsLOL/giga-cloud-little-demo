import torch
from fastapi.testclient import TestClient

import giga_cloud_little_demo.service.app as service


class DummyTok:
    pad_token = "<pad>"
    eos_token = "</s>"

    def __call__(self, prompt, return_tensors="pt"):
        class X(dict):
            def to(self, device):
                return self
        return X({"input_ids": torch.tensor([[1, 2, 3]])})

    def decode(self, ids, skip_special_tokens=True):
        return "User: ... Assistant: hi (dummy)"


class DummyLLM:
    def __init__(self):
        self.device = torch.device("cpu")

    def eval(self):
        return self

    def generate(self, **kwargs):
        return torch.tensor([[1, 2, 3, 4]])


def test_mistral_generate_mock(monkeypatch):
    service._mistral_tok = DummyTok()
    service._mistral_model = DummyLLM()

    client = TestClient(service.app)
    r = client.post("/mistral/generate", json={"prompt": "hi", "max_new_tokens": 10, "temperature": 0.2})
    assert r.status_code == 200
    assert "text" in r.json()