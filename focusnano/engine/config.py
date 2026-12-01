"""Training config: dataclasses + YAML (with `base:` inheritance) + `section.key=value` overrides."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelCfg:
    size: str = "s"                  # n | s
    use_focus: bool = True
    signed_focus: bool = True
    pooled_focus: bool = False       # ablation: FiLM sees one image-level focus value
    use_attn: bool = True
    dual_head: bool = True
    max_det: int = 500


@dataclass
class DataCfg:
    train: str = "data/bbbc041/train.json"
    val: str = "data/bbbc041/val.json"
    test: str = "data/bbbc041/test.json"
    cache_dir: str = ""              # e.g. data/bbbc041/cache: decoded images on disk (~9 GB), faster loading
    crop: int = 640
    workers: int = 8
    mosaic_p: float = 0.5
    close_mosaic: int = 15           # mosaic off for the last N epochs
    rare_p: float = 0.6              # P(crop forced to contain a non-RBC object)
    repeat_t: float = 0.1
    hsv_h: float = 0.015
    hsv_s: float = 0.2
    hsv_v: float = 0.15


@dataclass
class AugCfg:
    defocus_mode: str = "physics"    # none | gaussian | physics
    p: float = 0.7
    z_max_um: float = 3.0
    dx_um: float = 0.07              # estimated from RBC size, NOT documented for BBBC041 -- see README
    chunk: int = 8                   # images per simulator call (caps GPU memory); 0 = whole batch


@dataclass
class LossCfg:
    box: float = 7.5
    cls: float = 0.5
    dfl: float = 1.5
    focus: float = 0.5
    alpha: float = 0.5
    beta: float = 6.0
    o2m_topk: int = 10
    scale_by_batch: bool = False     # Ultralytics multiplies the loss by batch size; the spec does not


@dataclass
class TrainCfg:
    epochs: int = 300
    batch: int = 32
    accum: int = 1                   # gradient accumulation steps (effective batch = batch * accum)
    optimizer: str = "sgd"           # sgd | adamw
    lr: float = 0.01
    momentum: float = 0.937
    weight_decay: float = 5e-4
    warmup_epochs: float = 3.0
    final_lr: float = 0.01           # cosine end, as a fraction of lr
    ema_decay: float = 0.9999
    ema_tau: float = 2000.0
    grad_clip: float = 10.0
    teacher_frac: float = 0.3        # focus teacher forcing decays 1 -> 0 over this fraction of training
    amp: bool = True
    seed: int = 0
    eval_interval: int = 1
    eval_batch: int = 4
    eval_conf: float = 0.001
    count_conf: float = 0.25
    log_interval: int = 10
    device: str = "auto"
    out: str = "runs/bbbc041_s"
    wandb: bool = False
    mlflow: bool = False


@dataclass
class Config:
    model: ModelCfg = field(default_factory=ModelCfg)
    data: DataCfg = field(default_factory=DataCfg)
    aug: AugCfg = field(default_factory=AugCfg)
    loss: LossCfg = field(default_factory=LossCfg)
    train: TrainCfg = field(default_factory=TrainCfg)

    def to_dict(self) -> dict:
        """Plain nested dict (safe to store in a checkpoint)."""
        return dataclasses.asdict(self)


def _coerce(value: Any, current: Any, key: str) -> Any:
    """Convert to the type of the default (YAML reads `5e-4` as a string)."""
    if isinstance(current, bool):
        if isinstance(value, bool):
            return value
        if str(value).lower() in ("true", "1", "yes"):
            return True
        if str(value).lower() in ("false", "0", "no"):
            return False
        raise ValueError(f"{key}: expected a bool, got {value!r}")
    if isinstance(current, int) and float(value) != int(float(value)):
        raise ValueError(f"{key}: expected an int, got {value!r}")
    return int(float(value)) if isinstance(current, int) else type(current)(value)


def apply_dict(cfg: Config, values: dict) -> Config:
    """Set fields in place; unknown sections or keys are errors."""
    for section, kv in values.items():
        if not hasattr(cfg, section):
            raise KeyError(f"unknown config section '{section}'")
        obj = getattr(cfg, section)
        for k, v in (kv or {}).items():
            if not hasattr(obj, k):
                raise KeyError(f"unknown config key '{section}.{k}'")
            setattr(obj, k, _coerce(v, getattr(obj, k), f"{section}.{k}"))
    return cfg


def validate(cfg: Config) -> Config:
    """Reject values that would only fail later, or silently do the wrong thing."""
    for value, allowed, key in ((cfg.model.size, ("n", "s"), "model.size"),
                                (cfg.aug.defocus_mode, ("none", "gaussian", "physics"), "aug.defocus_mode"),
                                (cfg.train.optimizer, ("sgd", "adamw"), "train.optimizer")):
        if value not in allowed:
            raise ValueError(f"{key}={value!r}, expected one of {allowed}")
    if cfg.model.pooled_focus and not (cfg.model.use_focus and cfg.model.signed_focus):
        raise ValueError("model.pooled_focus needs use_focus and signed_focus")
    if cfg.data.crop % 32 or cfg.train.accum < 1:
        raise ValueError("data.crop must be divisible by 32 and train.accum >= 1")
    return cfg


def _load_yaml(path: Path) -> list[dict]:
    d = yaml.safe_load(path.read_text()) or {}
    base = d.pop("base", None)
    return (_load_yaml(path.parent / base) if base else []) + [d]


def load_config(path: str | Path | None, overrides: list[str] = ()) -> Config:
    """YAML file (its `base` first), then `section.key=value` overrides."""
    cfg = Config()
    for d in _load_yaml(Path(path)) if path else []:
        apply_dict(cfg, d)
    for o in overrides:
        key, sep, val = o.partition("=")
        section, dot, name = key.partition(".")
        if not sep or not dot:
            raise ValueError(f"override '{o}' is not section.key=value")
        apply_dict(cfg, {section: {name: val}})
    return validate(cfg)
