"""Box geometry used by the assigner and the loss. All boxes are xyxy pixels."""
from __future__ import annotations

import math

import torch


def pairwise_iou(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-9) -> torch.Tensor:
    """IoU of every box in ``a`` (M,4) with every box in ``b`` (A,4) -> (M,A)."""
    lt = torch.maximum(a[:, None, :2], b[None, :, :2])
    rb = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp_min(0).prod(-1)
    area_a = (a[:, 2:] - a[:, :2]).clamp_min(0).prod(-1)
    area_b = (b[:, 2:] - b[:, :2]).clamp_min(0).prod(-1)
    return inter / (area_a[:, None] + area_b[None] - inter + eps)


def elementwise_ciou(p: torch.Tensor, t: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Complete IoU of matched boxes (N,4),(N,4) -> (N,)."""
    pw, ph = (p[:, 2:] - p[:, :2]).clamp_min(0).unbind(-1)
    tw, th = (t[:, 2:] - t[:, :2]).clamp_min(0).unbind(-1)
    inter = (torch.minimum(p[:, 2:], t[:, 2:]) - torch.maximum(p[:, :2], t[:, :2])).clamp_min(0).prod(-1)
    iou = inter / (pw * ph + tw * th - inter + eps)
    enclose = torch.maximum(p[:, 2:], t[:, 2:]) - torch.minimum(p[:, :2], t[:, :2])
    c2 = enclose.pow(2).sum(-1) + eps
    rho2 = (p[:, :2] + p[:, 2:] - t[:, :2] - t[:, 2:]).pow(2).sum(-1) / 4
    v = 4 / math.pi ** 2 * (torch.atan(tw / (th + eps)) - torch.atan(pw / (ph + eps))).pow(2)
    with torch.no_grad():
        alpha = v / (v - iou + 1 + eps)
    return iou - rho2 / c2 - alpha * v


def points_in_boxes(points: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
    """(A,2) points strictly inside (M,4) boxes -> bool (M,A)."""
    d = torch.cat([points[None] - boxes[:, None, :2], boxes[:, None, 2:] - points[None]], -1)
    return d.amin(-1) > 1e-6
