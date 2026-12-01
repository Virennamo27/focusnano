"""Evaluate a checkpoint (EMA weights, full padded images).

    python eval.py --weights runs/bbbc041_s/best.pt [--split test|val] [--count-conf 0.25|auto]

Reports the NMS-free o2o head, the o2m head + NMS (IoU 0.6), and the deployed model, and fails if
the deployed model differs from the training-mode model by more than 0.1 mAP (0.001 as a fraction).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from torch.utils.data import DataLoader

from focusnano.data.dataset import EvalDataset, collate, load_records
from focusnano.engine.build import deployed_copy, load_checkpoint_model, pick_device
from focusnano.engine.trainer import resolve
from focusnano.evaluation.metrics import calibrate_count_conf, evaluate_detections
from focusnano.evaluation.predict import run_inference
from focusnano.models import count_params

PARITY_TOL = 0.001   # 0.1 mAP points


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True, type=Path)
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--count-conf", default="0.25", help="threshold for count error; 'auto' tunes it on val")
    ap.add_argument("--limit", type=int, default=0, help="only the first N images (debugging)")
    ap.add_argument("--out", type=Path, default=None, help="JSON (default: next to the checkpoint)")
    a = ap.parse_args()
    model, cfg, ck = load_checkpoint_model(a.weights)
    device = pick_device(a.device)
    model.to(device)
    names, md, conf = model.cfg.class_names, cfg.model.max_det, cfg.train.eval_conf

    def data(split: str):
        recs = load_records(resolve(getattr(cfg.data, split)))[:a.limit or None]
        return recs, DataLoader(EvalDataset(recs), a.batch, num_workers=a.workers, collate_fn=collate)

    if a.count_conf == "auto":
        recs, loader = data("val")
        cc = calibrate_count_conf(recs, run_inference(model, loader, device, "o2o", conf, md), names)
    else:
        cc = float(a.count_conf)

    recs, loader = data(a.split)
    deployed = deployed_copy(model, device)
    variants = {"o2o (NMS-free)": (model, "o2o"), "deployed": (deployed, "o2o")}
    if model.head_o2o is not None:
        variants["o2m + NMS 0.6"] = (model, "o2m_nms")
    res = {k: evaluate_detections(recs, run_inference(m, loader, device, h, conf, md), names, md, cc)
           for k, (m, h) in variants.items()}

    print(f"\n{a.weights} (epoch {ck['epoch']}) on {a.split}: {len(recs)} images, max_det {md}, "
          f"count threshold {cc:.2f}, deployed params {count_params(deployed):,}")
    print(f"{'':24s}" + "".join(f"{k:>18s}" for k in res))
    for key in next(iter(res.values())):
        cells = []
        for r in res.values():
            v = r[key]
            cells.append("n/a" if math.isnan(v) else f"{v:.2f}" if "count" in key else f"{100 * v:.2f}")
        print(f"{key:24s}" + "".join(f"{c:>18s}" for c in cells))
    diff = abs(res["deployed"]["mAP50-95"] - res["o2o (NMS-free)"]["mAP50-95"])
    ok = diff <= PARITY_TOL
    out = a.out or a.weights.with_name(f"eval_{a.weights.stem}_{a.split}.json")
    clean = {k: {n: None if math.isnan(v) else v for n, v in r.items()} for k, r in res.items()}
    out.write_text(json.dumps({"weights": str(a.weights), "split": a.split, "images": len(recs),
                               "count_conf": cc, "parity_diff": diff, "results": clean}, indent=2))
    print(f"deploy parity: |dmAP| = {100 * diff:.3f} points ({'OK' if ok else 'FAIL, limit 0.1'}); saved {out}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
