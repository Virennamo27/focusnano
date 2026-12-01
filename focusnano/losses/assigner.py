"""Task-aligned assigner (TOOD / YOLOv8 TAL), used with k=10 (o2m) and k=1 (o2o)."""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .boxes import pairwise_iou, points_in_boxes


@dataclass
class Assignment:
    """Result for one image with A anchors."""

    gt_index: torch.Tensor    # A, long; index of the assigned GT, -1 = background
    soft_score: torch.Tensor  # A, float; normalized alignment metric x IoU, 0 = background
    ignore: torch.Tensor      # A, bool; center lies in an ignore region


class TaskAlignedAssigner:
    """Pick the ``topk`` best aligned anchors per GT with metric = score^alpha * IoU^beta."""

    def __init__(self, topk: int, alpha: float = 0.5, beta: float = 6.0, eps: float = 1e-9):
        self.topk, self.alpha, self.beta, self.eps = topk, alpha, beta, eps

    @torch.no_grad()
    def __call__(self, scores: torch.Tensor, boxes: torch.Tensor, centers: torch.Tensor,
                 gt_boxes: torch.Tensor, gt_labels: torch.Tensor,
                 ignore_boxes: torch.Tensor | None = None) -> Assignment:
        """scores A,C (combined hierarchical); boxes A,4 px; centers A,2 px; GTs M,4 and M."""
        n, m, dev = boxes.shape[0], gt_boxes.shape[0], boxes.device
        ignore = torch.zeros(n, dtype=torch.bool, device=dev)
        if ignore_boxes is not None and len(ignore_boxes):
            ignore = points_in_boxes(centers, ignore_boxes).any(0)
        gt_index = torch.full((n,), -1, dtype=torch.long, device=dev)
        soft = torch.zeros(n, device=dev)
        if m == 0:
            return Assignment(gt_index, soft, ignore)

        scores, boxes = scores.float(), boxes.float()
        inside = points_in_boxes(centers, gt_boxes)                       # M,A
        iou = pairwise_iou(gt_boxes, boxes)
        s = scores[:, gt_labels].T
        metric = s.clamp_min(0).pow(self.alpha) * iou.pow(self.beta)

        # Candidates must beat non-candidates even when their metric is 0, hence the -1 fill.
        vals, idx = metric.masked_fill(~inside, -1.0).topk(min(self.topk, n), dim=1)
        pos = torch.zeros(m, n, device=dev).scatter_(1, idx, (vals >= 0).float()) > 0

        best_iou, best_gt = iou.masked_fill(~pos, -1.0).max(0)            # conflict -> highest IoU
        fg = best_iou >= 0
        gt_index = torch.where(fg, best_gt, gt_index)
        pos = pos & (best_gt[None] == torch.arange(m, device=dev)[:, None])

        metric, iou = metric * pos, iou * pos
        norm = iou.amax(1, keepdim=True) / (metric.amax(1, keepdim=True) + self.eps)
        soft = (metric * norm).amax(0)
        return Assignment(gt_index, soft, ignore)
