"""Build models from a config, and load trained checkpoints."""
from __future__ import annotations

import copy
from pathlib import Path

import torch

from ..models import FocusNanoConfig, FocusNanoDet
from .config import Config, apply_dict


def _pool_condition(_module, args):
    """FiLM pre-hook: replace the per-location (|d|, d) map by the image mean of d (ablation only)."""
    x, cond = args
    d = cond[:, 1:2].mean((2, 3), keepdim=True).expand(-1, -1, *cond.shape[-2:])
    return x, torch.cat([d.abs(), d], 1)


def build_model(cfg: Config) -> FocusNanoDet:
    """FocusNanoDet for this config. `pooled_focus` is a hook, so no architecture file changes."""
    m = cfg.model
    model = FocusNanoDet(FocusNanoConfig.preset(
        m.size, use_focus=m.use_focus, signed_focus=m.signed_focus, use_attn=m.use_attn,
        dual_head=m.dual_head, max_det=m.max_det))
    if m.pooled_focus:
        for film in model.film:
            film.register_forward_pre_hook(_pool_condition)
    return model


def load_checkpoint_model(path: str | Path) -> tuple[FocusNanoDet, Config, dict]:
    """(EMA model in eval mode on CPU, config, raw checkpoint) from a file written by train.py."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    cfg = apply_dict(Config(), ck["config"])
    model = build_model(cfg)
    model.load_state_dict(ck["model"])
    return model.eval(), cfg, ck


def deployed_copy(model: FocusNanoDet, device: torch.device | str) -> FocusNanoDet:
    """Deployed copy of a model. Fused on CPU: ConvBNAct.reparameterize() creates its conv there."""
    return copy.deepcopy(model).cpu().eval().deploy().to(device)


def pick_device(name: str = "auto") -> torch.device:
    """cuda > mps > cpu unless a device is named."""
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
