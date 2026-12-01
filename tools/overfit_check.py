"""Sanity check: overfit 8 fixed training crops for 300 iterations, defocus aug off; mAP50 must exceed 0.9.

    python tools/overfit_check.py [--config configs/bbbc041_s.yaml] [section.key=value ...]

Crops are fixed (no flips, jitter or mosaic) and scored with the live weights in eval mode through the
NMS-free o2o path. The o2m + NMS path is printed too, to tell assignment bugs from o2o ones.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from focusnano.data.dataset import Record, TrainDataset, collate, load_records  # noqa: E402
from focusnano.engine.build import build_model, pick_device  # noqa: E402
from focusnano.engine.config import load_config  # noqa: E402
from focusnano.engine.optim import build_optimizer  # noqa: E402
from focusnano.engine.trainer import amp_setup, resolve, to_device  # noqa: E402
from focusnano.evaluation.metrics import coco_metrics  # noqa: E402
from focusnano.evaluation.predict import run_inference  # noqa: E402
from focusnano.losses import DetectionLoss  # noqa: E402


def pick_images(records: list[Record], n: int) -> list[Record]:
    """n images that together show as many classes as possible (rarest classes first)."""
    out: list[Record] = []
    for c in (1, 5, 4, 2, 3):
        out += [r for r in records if (r.labels == c).any() and r not in out][:2]
    return out[:n]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "configs/bbbc041_s.yaml"))
    ap.add_argument("--images", type=int, default=8)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--micro-batch", type=int, default=8, help="lower it if the GPU runs out of memory")
    ap.add_argument("--threshold", type=float, default=0.9)
    ap.add_argument("overrides", nargs="*", help="section.key=value")
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    torch.manual_seed(cfg.train.seed)
    device = pick_device(cfg.train.device)
    ds = TrainDataset(pick_images(load_records(resolve(cfg.data.train)), a.images), cfg.data.crop, mosaic_p=0,
                      rare_p=1.0, augment=False)
    items = [ds[i] for i in range(len(ds))]
    recs = [Record(i, Path(), cfg.data.crop, cfg.data.crop, t["boxes"].numpy(), t["labels"].numpy(),
                   t["ignore"].numpy()) for i, (_, t) in enumerate(items)]
    eval_items = [(im, {**t, "image_id": i, "size": im.shape[1:]}) for i, (im, t) in enumerate(items)]
    chunks = [collate(items[i:i + a.micro_batch]) for i in range(0, len(items), a.micro_batch)]
    batches = [(x.to(device).float() / 255, to_device(t, device)) for x, t in chunks]

    model = build_model(cfg).to(device).train()
    l, t = cfg.loss, cfg.train
    crit = DetectionLoss(model.cfg, l.box, l.cls, l.dfl, l.focus, l.o2m_topk, l.alpha, l.beta)
    opt = build_optimizer(model, t)
    autocast, scaler = amp_setup(device, t.amp)
    print(f"device {device}, {len(items)} crops, classes {sorted({int(c) for r in recs for c in r.labels})}, "
          f"{sum(len(r.labels) for r in recs)} boxes, {t.optimizer} lr {t.lr}")
    t0 = time.time()
    for it in range(a.iters):
        for g in opt.param_groups:
            g["lr"] = t.lr * min(1.0, (it + 1) / a.warmup)
        for x, tg in batches:
            z = x.new_zeros(len(x), 1, *x.shape[-2:])
            with autocast():
                out = model(x, focus_map=z if cfg.model.use_focus else None)
            loss, logs = crit(out, tg, z)
            scale = (len(x) if l.scale_by_batch else 1) / len(batches)
            scaler.scale(loss * scale).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), t.grad_clip)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        if it % 25 == 0 or it + 1 == a.iters:
            print(f"it {it + 1:4d} " + " ".join(f"{k} {v.item():.3f}" for k, v in logs.items())
                  + f" ({time.time() - t0:.0f}s)", flush=True)
    model.eval()
    res = {}
    for head in ("o2o", "o2m_nms"):
        m = coco_metrics(recs, run_inference(model, DataLoader(eval_items, 1, collate_fn=collate), device, head,
                                             0.001, cfg.model.max_det), model.cfg.class_names, cfg.model.max_det)
        res[head] = m["mAP50"]
        print(head, {k: round(v, 3) for k, v in m.items() if v == v})
    ok = res["o2o"] > a.threshold
    print(f"OVERFIT {'PASS' if ok else 'FAIL'}: train mAP50 {res['o2o']:.3f} (needs > {a.threshold})")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
