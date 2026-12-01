"""Train FocusNano-Det.

    python train.py --config configs/bbbc041_s.yaml [section.key=value ...]
    python train.py --config configs/bbbc041_s.yaml --resume runs/bbbc041_s/last.pt
    python train.py --config configs/bbbc041_n.yaml --smoke        # 2 iterations, 4 images, CPU
"""
from __future__ import annotations

import argparse

import torch

from focusnano.engine.build import load_checkpoint_model
from focusnano.engine.config import load_config, validate
from focusnano.engine.trainer import Trainer


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/bbbc041_s.yaml")
    ap.add_argument("--resume", default=None, help="checkpoint to continue from")
    ap.add_argument("--smoke", action="store_true", help="2 iterations on 4 images on CPU, end to end")
    ap.add_argument("overrides", nargs="*", help="section.key=value")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    if a.smoke:
        t = cfg.train
        t.device, t.epochs, t.batch, t.accum, t.eval_batch, t.log_interval = "cpu", 1, 2, 1, 1, 1
        t.out, t.wandb, t.mlflow, cfg.data.workers = "runs/smoke", False, False, 0
        cfg.aug.p = 1.0
    trainer = Trainer(validate(cfg), *((4, 2) if a.smoke else (0, 0)))
    if a.resume:
        trainer.load(a.resume)
    metrics = trainer.fit()
    if a.smoke:
        model, _, ck = load_checkpoint_model(trainer.out / "last.pt")
        assert ck["step"] == 2 and "mAP50-95" in metrics
        for p, q in zip(model.state_dict().values(), trainer.ema.model.state_dict().values()):
            assert torch.equal(p, q.cpu())
        print("SMOKE OK: train -> eval -> save -> reload")


if __name__ == "__main__":
    main()
