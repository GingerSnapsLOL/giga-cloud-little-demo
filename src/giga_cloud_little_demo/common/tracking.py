from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Any, Dict, Optional


def _truthy(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    if v is None:
        return False
    return str(v).strip().lower() in {"1", "true", "yes", "y", "on"}


@contextmanager
def tracking_run(cfg: Dict[str, Any], run_name: str) -> Any:
    """
    Lightweight dual logging:
      - W&B: charts + comparing runs
      - MLflow: local file backend by default (MLFLOW_TRACKING_URI=file:./mlruns)
    """
    log_wandb = _truthy(cfg.get("log_wandb", False))
    log_mlflow = _truthy(cfg.get("log_mlflow", False))

    wandb_run = None
    mlflow_run = None

    # W&B
    if log_wandb:
        try:
            import wandb

            project = os.environ.get("WANDB_PROJECT", cfg.get("wandb_project", "giga-cloud-little-demo"))
            entity = os.environ.get("WANDB_ENTITY", cfg.get("wandb_entity"))
            wandb_run = wandb.init(project=project, entity=entity, name=run_name, config=cfg)
        except Exception as e:
            print(f"[tracking] W&B init failed: {e}")

    # MLflow
    if log_mlflow:
        try:
            import mlflow

            tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", cfg.get("mlflow_tracking_uri", "file:./mlruns"))
            mlflow.set_tracking_uri(tracking_uri)
            mlflow.set_experiment(cfg.get("mlflow_experiment", "giga-cloud-little-demo"))
            mlflow_run = mlflow.start_run(run_name=run_name)
            mlflow.log_params({k: str(v) for k, v in cfg.items()})
        except Exception as e:
            print(f"[tracking] MLflow init failed: {e}")

    try:
        yield {"wandb": wandb_run, "mlflow": mlflow_run}
    finally:
        # finish MLflow
        if log_mlflow:
            try:
                import mlflow

                mlflow.end_run()
            except Exception:
                pass
        # finish W&B
        if log_wandb and wandb_run is not None:
            try:
                import wandb

                wandb.finish()
            except Exception:
                pass


def log_metrics(cfg: Dict[str, Any], metrics: Dict[str, float], step: Optional[int] = None) -> None:
    if _truthy(cfg.get("log_wandb", False)):
        try:
            import wandb

            wandb.log(metrics, step=step)
        except Exception:
            pass
    if _truthy(cfg.get("log_mlflow", False)):
        try:
            import mlflow

            for k, v in metrics.items():
                mlflow.log_metric(k, float(v), step=step if step is not None else 0)
        except Exception:
            pass