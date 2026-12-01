"""Optimizer groups, learning-rate schedule and EMA."""
from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn

from .config import TrainCfg


def build_optimizer(model: nn.Module, cfg: TrainCfg) -> torch.optim.Optimizer:
    """SGD+nesterov or AdamW; no weight decay on BN, biases, FiLM and fusion weights."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (no_decay if p.ndim < 2 or name.startswith("film.") else decay).append(p)
    groups = [{"params": decay, "weight_decay": cfg.weight_decay},
              {"params": no_decay, "weight_decay": 0.0}]
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(groups, lr=cfg.lr, betas=(0.9, 0.999))
    return torch.optim.SGD(groups, lr=cfg.lr, momentum=cfg.momentum, nesterov=True)


def lr_at(epoch: float, cfg: TrainCfg) -> float:
    """LR at a fractional epoch: linear warm-up, then cosine to final_lr * lr."""
    warm = min(cfg.warmup_epochs, cfg.epochs / 2)
    if epoch < warm:
        return cfg.lr * max(epoch / warm, 1e-3)
    t = min((epoch - warm) / max(cfg.epochs - warm, 1e-9), 1.0)
    return cfg.lr * (cfg.final_lr + (1 - cfg.final_lr) * 0.5 * (1 + math.cos(math.pi * t)))


def teacher_prob(epoch: float, cfg: TrainCfg) -> float:
    """P(teacher-force the FiLM focus map): 1 -> 0 linearly over the first teacher_frac of training."""
    span = cfg.teacher_frac * cfg.epochs
    return max(0.0, 1.0 - epoch / span) if span > 0 else 0.0


class ModelEMA:
    """Exponential moving average of parameters and buffers, with the YOLO ramp."""

    def __init__(self, model: nn.Module, decay: float = 0.9999, tau: float = 2000.0):
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.decay, self.tau, self.updates = decay, tau, 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Blend in the current weights after an optimizer step."""
        self.updates += 1
        d = self.decay * (1 - math.exp(-self.updates / self.tau))
        for e, p in zip(self.model.state_dict().values(), model.state_dict().values()):
            if e.dtype.is_floating_point:
                e.mul_(d).add_(p.detach(), alpha=1 - d)
            else:
                e.copy_(p)
