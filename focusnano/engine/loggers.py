"""Scalar logging: TensorBoard always, W&B and MLflow on request."""
from __future__ import annotations

from pathlib import Path


class MetricLogger:
    """Fan scalars out to the enabled backends."""

    def __init__(self, out: Path, config: dict, wandb: bool = False, mlflow: bool = False):
        from torch.utils.tensorboard import SummaryWriter
        self.tb, self.wandb, self.mlflow = SummaryWriter(str(out / "tb")), None, None
        if wandb:
            import wandb as w
            self.wandb = w.init(project="focusnano", name=out.name, dir=str(out), config=config)
        if mlflow:
            import mlflow as m
            m.set_experiment("focusnano")
            m.start_run(run_name=out.name)
            m.log_params({f"{s}.{k}": v for s, kv in config.items() for k, v in kv.items()})
            self.mlflow = m

    def log(self, scalars: dict[str, float], step: int) -> None:
        """Log ``{tag: value}`` at ``step``."""
        for k, v in scalars.items():
            self.tb.add_scalar(k, v, step)
        if self.wandb:
            self.wandb.log(scalars, step=step)
        if self.mlflow:
            self.mlflow.log_metrics(scalars, step=step)

    def close(self) -> None:
        """Flush and close every backend."""
        self.tb.close()
        if self.wandb:
            self.wandb.finish()
        if self.mlflow:
            self.mlflow.end_run()
