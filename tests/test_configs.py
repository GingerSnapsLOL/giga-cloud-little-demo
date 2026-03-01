from pathlib import Path

from giga_cloud_little_demo.common.config import load_yaml


def test_configs_load():
    root = Path(__file__).resolve().parents[1]
    bert = load_yaml(root / "configs" / "bert.yaml")
    mistral = load_yaml(root / "configs" / "mistral.yaml")

    assert "model_name" in bert
    assert "output_dir" in bert

    assert "model_name" in mistral
    assert "output_dir" in mistral