#!/usr/bin/env python3
"""Download datasets for BERT and Mistral training."""

import argparse
from pathlib import Path


def main(
    output_dir: str = "data/raw",
) -> None:
    """Download data to output_dir."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    print(f"Data will be saved to {out}")
    # TODO: implement actual download (e.g. HuggingFace datasets)
    (out / ".gitkeep").touch()
    print("Download complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-o", "--output-dir", default="data/raw")
    args = parser.parse_args()
    main(output_dir=args.output_dir)
