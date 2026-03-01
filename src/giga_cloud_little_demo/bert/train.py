from __future__ import annotations

import argparse
from typing import Any, Dict
import inspect

import numpy as np
from datasets import load_dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)
import json
import time
from giga_cloud_little_demo.common.tracking import log_metrics
from giga_cloud_little_demo.common.config import ensure_dir, load_yaml
from giga_cloud_little_demo.common.seed import set_seed
from giga_cloud_little_demo.common.tracking import tracking_run


def compute_metrics(eval_pred):
    from sklearn.metrics import accuracy_score, f1_score

    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average="binary")
    return {"accuracy": float(acc), "f1": float(f1)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--model_name", default=None, help="Override model (e.g. bert-base-uncased)")
    p.add_argument("--dataset_split", default=None, help="Override train split (e.g. train[:2000])")
    p.add_argument("--eval_split", default=None, help="Override eval split (e.g. validation[:500])")
    p.add_argument("--max_length", type=int, default=None, help="Override max sequence length")
    args = p.parse_args()

    cfg: Dict[str, Any] = load_yaml(args.config)
    if args.model_name:
        cfg["model_name"] = args.model_name
    if args.dataset_split:
        cfg["dataset_split"] = args.dataset_split
    if args.eval_split:
        cfg["eval_split"] = args.eval_split
    if args.max_length is not None:
        cfg["max_length"] = args.max_length

    set_seed(int(cfg.get("seed", 1488)))

    model_name = cfg.get("model_name", "distilbert-base-uncased")
    dataset_name = cfg.get("dataset", "glue")
    subset = cfg.get("subset", "sst2")
    train_split = cfg.get("dataset_split", "train")
    eval_split = cfg.get("eval_split", "validation")

    output_dir = ensure_dir(cfg.get("output_dir", "artifacts/bert_sst2"))
    max_length = int(cfg.get("max_length", 256))
    batch_size = int(cfg.get("batch_size", 16))
    lr = float(cfg.get("lr", 2e-5))
    epochs = float(cfg.get("epochs", 1))

    train_ds = load_dataset(dataset_name, subset, split=train_split)
    eval_ds = load_dataset(dataset_name, subset, split=eval_split)
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

    def tok(ex):
        return tokenizer(ex["sentence"], truncation=True, max_length=max_length)

    tokenized_train = train_ds.map(tok, batched=True, remove_columns=[c for c in train_ds.column_names if c != "label"])
    tokenized_eval = eval_ds.map(tok, batched=True, remove_columns=[c for c in eval_ds.column_names if c != "label"])
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)



    ta_kwargs = dict(
        output_dir=str(output_dir / "checkpoints"),
        learning_rate=lr,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=epochs,
        save_strategy="epoch",
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        report_to=[],
    )

    sig = inspect.signature(TrainingArguments.__init__)
    if "eval_strategy" in sig.parameters:
        ta_kwargs["eval_strategy"] = "epoch"
    else:
        ta_kwargs["evaluation_strategy"] = "epoch"

    train_args = TrainingArguments(**ta_kwargs)

    run_name = cfg.get("run_name", "bert_sst2")
    with tracking_run(cfg, run_name):
        trainer_kwargs = dict(
            model=model,
            args=train_args,
            train_dataset=tokenized_train,
            eval_dataset=tokenized_eval,
            data_collator=data_collator,
            compute_metrics=compute_metrics,
        )

        sigT = inspect.signature(Trainer.__init__)
        if "processing_class" in sigT.parameters:
            trainer_kwargs["processing_class"] = tokenizer

        trainer = Trainer(**trainer_kwargs)
        t0 = time.time()
        trainer.train()
        train_sec = time.time() - t0

        metrics = trainer.evaluate()
        out = {
            "train_runtime_sec": float(train_sec),
            "eval_accuracy": float(metrics.get("eval_accuracy", 0.0)),
            "eval_f1": float(metrics.get("eval_f1", 0.0)),
        }
        log_metrics(cfg, out)

        with open(str(output_dir / "metrics.json"), "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print("[metrics]", out)
        metrics = trainer.evaluate()
        out_metrics = {
            "eval_accuracy": float(metrics.get("eval_accuracy", 0.0)),
            "eval_f1": float(metrics.get("eval_f1", 0.0)),
        }
        log_metrics(cfg, out_metrics)

        # Save final
        model.save_pretrained(str(output_dir))
        tokenizer.save_pretrained(str(output_dir))

    print(f"Saved BERT model to: {output_dir}")


if __name__ == "__main__":
    main()