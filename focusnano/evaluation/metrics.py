"""COCO metrics and count error from Records and detections."""
from __future__ import annotations

import contextlib
import io
from typing import Sequence

import numpy as np

from ..data.dataset import Record
from .predict import Detections


def _ground_truth(records: Sequence[Record], class_names: Sequence[str]) -> dict:
    anns = []

    def add(r: Record, b: np.ndarray, cat: int, crowd: int) -> None:
        w, h = float(b[2] - b[0]), float(b[3] - b[1])
        anns.append({"id": len(anns) + 1, "image_id": r.image_id, "category_id": cat, "iscrowd": crowd,
                     "bbox": [float(b[0]), float(b[1]), w, h], "area": w * h})
    for r in records:
        for b, l in zip(r.boxes, r.labels):
            add(r, b, int(l), 0)
        # COCO crowds only excuse detections of their own class; `difficult` must excuse every class
        for b in r.ignore:
            for c in range(len(class_names)):
                add(r, b, c, 1)
    return {"info": {}, "images": [{"id": r.image_id, "width": r.width, "height": r.height} for r in records],
            "annotations": anns, "categories": [{"id": i, "name": n} for i, n in enumerate(class_names)]}


def _mean(p: np.ndarray) -> float:
    p = p[p > -1]
    return float(p.mean()) if p.size else float("nan")


def coco_metrics(records: Sequence[Record], dets: Detections, class_names: Sequence[str],
                 max_det: int = 500) -> dict[str, float]:
    """mAP50-95, mAP50, AP_small and per-class AP at ``max_det`` (pycocotools' summary stops at 100,
    fewer than the cells in a crowded smear). NaN = no such ground truth in this split."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    missing = {r.image_id for r in records} - set(dets)
    if missing:
        raise ValueError(f"no predictions for images {sorted(missing)[:5]}...")
    rows = [{"image_id": i, "category_id": int(l), "score": float(c),
             "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])]}
            for i, (bs, cs, ls) in dets.items() for b, c, l in zip(bs, cs, ls)]
    present = {int(l) for r in records for l in r.labels}
    if not rows:
        z = {"mAP50-95": 0.0, "mAP50": 0.0, "AP_small": float("nan")}
        return {**z, **{f"AP/{n}": 0.0 if i in present else float("nan") for i, n in enumerate(class_names)},
                **{f"AP50/{n}": 0.0 if i in present else float("nan") for i, n in enumerate(class_names)}}
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = _ground_truth(records, class_names)
        gt.createIndex()
        ev = COCOeval(gt, gt.loadRes(rows), "bbox")
        ev.params.maxDets = [1, 10, max_det]
        ev.evaluate()
        ev.accumulate()
    p = ev.eval["precision"][..., -1]                                  # T,R,K,A at max_det
    out = {"mAP50-95": _mean(p[:, :, :, 0]), "mAP50": _mean(p[0, :, :, 0]), "AP_small": _mean(p[:, :, :, 1])}
    for k, n in enumerate(class_names):
        out[f"AP/{n}"], out[f"AP50/{n}"] = _mean(p[:, :, k, 0]), _mean(p[0, :, k, 0])
    return out


def count_errors(records: Sequence[Record], dets: Detections, class_names: Sequence[str],
                 conf: float = 0.25, rbc_id: int = 0) -> dict[str, float]:
    """Mean absolute count error per image (all cells, and all non-RBC cells). Detections lying mostly
    inside an ignore region are not counted."""
    err, err_rare = [], []
    for r in records:
        b, c, l = dets[r.image_id]
        keep = c >= conf
        if len(r.ignore) and len(b):
            lt = np.maximum(b[:, None, :2], r.ignore[None, :, :2])
            rb = np.minimum(b[:, None, 2:], r.ignore[None, :, 2:])
            inter = np.clip(rb - lt, 0, None).prod(-1)
            keep &= (inter / np.maximum((b[:, 2:] - b[:, :2]).prod(-1), 1e-6)[:, None]).max(1) < 0.5
        err.append(abs(int(keep.sum()) - len(r.labels)))
        err_rare.append(abs(int((l[keep] != rbc_id).sum()) - int((r.labels != rbc_id).sum())))
    return {"count_mae": float(np.mean(err)), "count_mae_nonrbc": float(np.mean(err_rare))}


def evaluate_detections(records: Sequence[Record], dets: Detections, class_names: Sequence[str],
                        max_det: int = 500, count_conf: float = 0.25) -> dict[str, float]:
    """COCO metrics plus count errors."""
    return {**coco_metrics(records, dets, class_names, max_det),
            **count_errors(records, dets, class_names, count_conf)}


def calibrate_count_conf(records: Sequence[Record], dets: Detections, class_names: Sequence[str]) -> float:
    """Confidence threshold with the lowest count MAE. Use on val, then apply to test."""
    grid = np.arange(0.05, 0.96, 0.05)
    return float(min(grid, key=lambda t: count_errors(records, dets, class_names, t)["count_mae"]))
