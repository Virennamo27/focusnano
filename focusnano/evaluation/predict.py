"""Inference paths: NMS-free o2o (deployed), and o2m / dense + NMS for comparison."""
from __future__ import annotations

from typing import Callable

import numpy as np
import torch
from torchvision.ops import batched_nms

from ..models import FocusNanoDet

Detections = dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]   # image_id -> boxes, conf, labels
ImageTransform = Callable[[torch.Tensor, int], torch.Tensor]         # (1,3,h,w in [0,1], image_id)
HEADS = ("o2o", "o2m_nms")


def _nms(boxes: torch.Tensor, scores: torch.Tensor, conf: float, iou: float, max_det: int):
    c, l = scores.max(-1)
    keep = c > conf
    b, c, l = boxes[keep].float(), c[keep].float(), l[keep]
    k = batched_nms(b, c, l, iou)[:max_det]
    return b[k], c[k], l[k]


def predict_batch(model: FocusNanoDet, images: torch.Tensor, head: str, conf: float, max_det: int,
                  nms_iou: float = 0.6) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Per-image (boxes, conf, labels). A single-head model always goes through NMS."""
    if head not in HEADS:
        raise ValueError(f"head must be one of {HEADS}")
    if head == "o2o" and model.head_o2o is not None:
        b, c, l = model(images)
        return [(b[i][c[i] > conf], c[i][c[i] > conf], l[i][c[i] > conf]) for i in range(len(b))]
    if model.head is None:
        raise ValueError("this model is deployed: its o2m head was dropped")
    outs, _ = model._features(images)
    boxes, scores = model.decode(*zip(*(model.head(o) for o in outs)))
    return [_nms(boxes[i], scores[i], conf, nms_iou, max_det) for i in range(len(boxes))]


@torch.no_grad()
def run_inference(model: FocusNanoDet, loader, device: torch.device, head: str = "o2o", conf: float = 0.001,
                  max_det: int = 500, transform: ImageTransform | None = None) -> Detections:
    """Run over an EvalDataset loader. ``transform`` sees each image without its padding."""
    if model.training:
        raise ValueError("model must be in eval mode")
    results: Detections = {}
    for images, targets in loader:
        images = images.to(device, non_blocking=True).float() / 255
        if transform is not None:
            for i, t in enumerate(targets):
                h, w = t["size"]
                images[i:i + 1, :, :h, :w] = transform(images[i:i + 1, :, :h, :w], t["image_id"])
        for t, (b, c, l) in zip(targets, predict_batch(model, images, head, conf, max_det)):
            h, w = t["size"]
            b = b.float().clone()
            b[:, 0::2] = b[:, 0::2].clamp(0, w)
            b[:, 1::2] = b[:, 1::2].clamp(0, h)
            ok = ((b[:, 2:] - b[:, :2]) > 1e-3).all(1)                # drop boxes that lie in the padding
            results[t["image_id"]] = (b[ok].cpu().numpy(), c[ok].float().cpu().numpy(), l[ok].cpu().numpy())
    return results
