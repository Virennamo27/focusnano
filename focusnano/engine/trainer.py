"""Training engine."""
from __future__ import annotations

import contextlib
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..data.dataset import EvalDataset, RepeatFactorSampler, TrainDataset, collate, load_records
from ..data.defocus import DefocusAugment, OpticsConfig
from ..evaluation.metrics import evaluate_detections
from ..evaluation.predict import run_inference
from ..losses import DetectionLoss
from .build import build_model, pick_device
from .config import Config
from .loggers import MetricLogger
from .optim import ModelEMA, build_optimizer, lr_at, teacher_prob

ROOT = Path(__file__).resolve().parents[2]


def resolve(path: str) -> Path:
    """Config paths are relative to the repository root."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def to_device(targets: list[dict], device: torch.device) -> list[dict]:
    """Move every tensor of every target dict."""
    return [{k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in t.items()}
            for t in targets]


def amp_setup(device: torch.device, enabled: bool):
    """(autocast factory, GradScaler). CUDA only: bf16 if native, else fp16 with loss scaling."""
    if device.type != "cuda" or not enabled:
        return contextlib.nullcontext, torch.amp.GradScaler("cuda", enabled=False)
    # a GPU that only emulates bf16 (e.g. T4) is faster in fp16
    bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    dtype = torch.bfloat16 if bf16 else torch.float16
    return (lambda: torch.autocast("cuda", dtype=dtype)), torch.amp.GradScaler("cuda", enabled=not bf16)


def apply_defocus(aug: DefocusAugment | None, images: torch.Tensor, chunk: int
                  ) -> tuple[torch.Tensor, torch.Tensor]:
    """(images, signed target), simulated ``chunk`` images at a time."""
    if aug is None:
        return images, images.new_zeros(len(images), 1, *images.shape[-2:])
    parts = [aug(x) for x in images.split(chunk or len(images))]
    return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])


class Trainer:
    """Owns model, EMA, optimizer, data and checkpoints for one run."""

    def __init__(self, cfg: Config, limit_images: int = 0, max_iters: int = 0):
        self.cfg, self.max_iters = cfg, max_iters
        t, d = cfg.train, cfg.data
        self.device = pick_device(t.device)
        self.out = resolve(t.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.seed(0)
        self.model = build_model(cfg).to(self.device)
        self.ema = ModelEMA(self.model, t.ema_decay, t.ema_tau)
        self.opt = build_optimizer(self.model, t)
        l = cfg.loss
        self.criterion = DetectionLoss(self.model.cfg, l.box, l.cls, l.dfl, l.focus, l.o2m_topk,
                                       l.alpha, l.beta)
        self.autocast, self.scaler = amp_setup(self.device, t.amp)
        self.aug = None if cfg.aug.defocus_mode == "none" else DefocusAugment(
            OpticsConfig(dx_um=cfg.aug.dx_um), cfg.aug.defocus_mode, cfg.aug.p, cfg.aug.z_max_um)

        cache = resolve(d.cache_dir) if d.cache_dir else None
        train, self.val_records = load_records(resolve(d.train)), load_records(resolve(d.val))
        if limit_images:
            train, self.val_records = train[:limit_images], self.val_records[:limit_images]
        self.train_set = TrainDataset(train, d.crop, d.mosaic_p, d.rare_p, hsv=(d.hsv_h, d.hsv_s, d.hsv_v),
                                      seed=t.seed, cache_dir=cache)
        self.sampler = RepeatFactorSampler(train, d.repeat_t, t.seed)
        kw = dict(num_workers=d.workers, collate_fn=collate, pin_memory=self.device.type == "cuda",
                  persistent_workers=d.workers > 0)
        self.train_loader = DataLoader(self.train_set, t.batch, sampler=self.sampler,
                                       drop_last=len(train) > t.batch, **kw)
        self.val_loader = DataLoader(EvalDataset(self.val_records, cache), t.eval_batch,
                                     **{**kw, "num_workers": min(d.workers, 2),
                                        "persistent_workers": min(d.workers, 2) > 0})
        self.epoch, self.step, self.best = 0, 0, -1.0
        self.logger: MetricLogger | None = None

    def seed(self, epoch: int) -> None:
        """Seed every RNG from (seed, epoch) so a resumed run repeats the same epoch."""
        s = self.cfg.train.seed * 10007 + epoch
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)

    # ------------------------------------------------------------- checkpoints
    def save(self, name: str, metrics: dict | None = None) -> Path:
        """Write a checkpoint. `model` holds the EMA weights, so tools/export_onnx.py loads it directly."""
        path = self.out / name
        tmp = path.with_suffix(".tmp")
        torch.save({"model": self.ema.model.state_dict(), "train_model": self.model.state_dict(),
                    "ema_updates": self.ema.updates, "optimizer": self.opt.state_dict(),
                    "scaler": self.scaler.state_dict(), "epoch": self.epoch, "step": self.step,
                    "best": self.best, "config": self.cfg.to_dict(), "metrics": metrics or {}}, tmp)
        tmp.replace(path)
        return path

    def load(self, path: str | Path) -> None:
        """Resume from a checkpoint written by ``save``."""
        ck = torch.load(path, map_location="cpu", weights_only=True)
        for section in ("model", "loss"):
            if ck["config"][section] != self.cfg.to_dict()[section]:
                raise ValueError(f"checkpoint was trained with a different '{section}' config")
        self.ema.model.load_state_dict(ck["model"])
        self.model.load_state_dict(ck["train_model"])
        self.ema.updates = ck["ema_updates"]
        self.opt.load_state_dict(ck["optimizer"])
        self.scaler.load_state_dict(ck["scaler"])
        self.epoch, self.step, self.best = ck["epoch"], ck["step"], ck["best"]

    # ------------------------------------------------------------------- train
    def train_step(self, images: torch.Tensor, targets: list[dict], epoch: float, update: bool
                   ) -> dict[str, torch.Tensor]:
        """Forward/backward one batch; step the optimizer when ``update``."""
        t, c = self.cfg.train, self.cfg
        images = images.to(self.device, non_blocking=True).float() / 255
        targets = to_device(targets, self.device)
        images, focus_t = apply_defocus(self.aug, images, c.aug.chunk)
        focus_map = None
        if c.model.use_focus and random.random() < teacher_prob(epoch, t):
            focus_map = focus_t if c.model.signed_focus else focus_t.abs()
        with self.autocast():
            out = self.model(images, focus_map=focus_map)
        loss, logs = self.criterion(out, targets, focus_t)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {self.step}: "
                                     f"{ {k: v.item() for k, v in logs.items()} }")
        if c.loss.scale_by_batch:
            loss = loss * len(images)
        self.scaler.scale(loss / t.accum).backward()
        if update:
            self.scaler.unscale_(self.opt)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), t.grad_clip)
            self.scaler.step(self.opt)
            self.scaler.update()
            self.opt.zero_grad(set_to_none=True)
            self.ema.update(self.model)
        return logs

    def train_epoch(self) -> None:
        """One pass over the repeat-factor sampled training set."""
        t, d = self.cfg.train, self.cfg.data
        self.seed(self.epoch)
        self.sampler.set_epoch(self.epoch)
        self.train_set.set_epoch(self.epoch, 0.0 if self.epoch >= t.epochs - d.close_mosaic else d.mosaic_p)
        self.model.train()
        self.opt.zero_grad(set_to_none=True)
        nb, t0, seen = len(self.train_loader), time.time(), 0
        if self.max_iters:
            nb = min(nb, self.max_iters)
        for it, (images, targets) in enumerate(self.train_loader):
            if it >= nb:
                break
            frac = self.epoch + it / nb
            lr = lr_at(frac, t)
            for g in self.opt.param_groups:
                g["lr"] = lr
            logs = self.train_step(images, targets, frac, (it + 1) % t.accum == 0 or it + 1 == nb)
            self.step += 1
            seen += len(images)
            if self.step % t.log_interval == 0 or it + 1 == nb:
                s = {f"train/{k}": v.item() for k, v in logs.items()}
                self.logger.log({**s, "train/lr": lr, "train/teacher_p": teacher_prob(frac, t)}, self.step)
                print(f"epoch {self.epoch + 1}/{t.epochs} it {it + 1}/{nb} lr {lr:.5f} "
                      + " ".join(f"{k} {v.item():.3f}" for k, v in logs.items())
                      + f" | {seen / (time.time() - t0):.1f} img/s", flush=True)

    def validate(self) -> dict[str, float]:
        """COCO metrics of the EMA model on val, through the deployed (NMS-free) path."""
        t = self.cfg.train
        dets = run_inference(self.ema.model, self.val_loader, self.device, "o2o", t.eval_conf,
                             self.cfg.model.max_det)
        return evaluate_detections(self.val_records, dets, self.model.cfg.class_names,
                                   self.cfg.model.max_det, t.count_conf)

    def fit(self) -> dict[str, float]:
        """Train to the configured number of epochs. Returns the last val metrics."""
        t, metrics = self.cfg.train, {}
        self.logger = MetricLogger(self.out, self.cfg.to_dict(), t.wandb, t.mlflow)
        print(f"device {self.device}, {len(self.train_set)} train / {len(self.val_records)} val images, "
              f"out {self.out}", flush=True)
        while self.epoch < t.epochs:
            self.train_epoch()
            self.epoch += 1
            if self.epoch % t.eval_interval == 0 or self.epoch == t.epochs:
                metrics = self.validate()
                self.logger.log({f"val/{k}": v for k, v in metrics.items() if math.isfinite(v)}, self.step)
                print(f"epoch {self.epoch} val mAP50-95 {metrics['mAP50-95']:.4f} mAP50 "
                      f"{metrics['mAP50']:.4f} count MAE {metrics['count_mae']:.2f}", flush=True)
                if metrics["mAP50-95"] > self.best:
                    self.best = metrics["mAP50-95"]
                    self.save("best.pt", metrics)
            self.save("last.pt", metrics)
        self.logger.close()
        return metrics
