"""Dual-assignment detection loss: hierarchical BCE + CIoU + DFL on both heads, plus focus loss."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.defocus import focus_loss
from ..models import FocusNanoConfig
from .assigner import TaskAlignedAssigner
from .boxes import elementwise_ciou

Target = dict[str, torch.Tensor]  # boxes M,4 px | labels M | ignore K,4 px


def dfl_loss(logits: torch.Tensor, target: torch.Tensor, reg_max: int) -> torch.Tensor:
    """Distribution focal loss. logits N,4,reg_max+1; target N,4 in stride units -> N."""
    target = target.clamp(0, reg_max - 0.01)
    lo = target.floor().long()
    w_hi = target - lo
    logp = logits.log_softmax(-1)
    nll = -(logp.gather(-1, lo[..., None])[..., 0] * (1 - w_hi)
            + logp.gather(-1, lo[..., None] + 1)[..., 0] * w_hi)
    return nll.mean(-1)


class HeadLoss(nn.Module):
    """Loss of one head (o2m or o2o). Returns unweighted cls / box / dfl terms."""

    def __init__(self, cfg: FocusNanoConfig, topk: int, alpha: float = 0.5, beta: float = 6.0):
        super().__init__()
        self.cfg = cfg
        self.assigner = TaskAlignedAssigner(topk, alpha, beta)

    def _flatten(self, out: dict, strides: list[int]):
        cls, reg, centers, stride_t = [], [], [], []
        for c, r, s in zip(out["cls"], out["reg"], strides):
            b, _, h, w = c.shape
            cls.append(c.flatten(2).transpose(1, 2))
            reg.append(r.reshape(b, 4, self.cfg.reg_max + 1, h * w).permute(0, 3, 1, 2))
            gy, gx = torch.meshgrid(torch.arange(h, device=c.device), torch.arange(w, device=c.device),
                                    indexing="ij")
            centers.append((torch.stack([gx, gy], -1).reshape(-1, 2).float() + 0.5) * s)
            stride_t.append(torch.full((h * w,), float(s), device=c.device))
        # losses always in fp32: s^0.5 * IoU^6 underflows in half precision
        return torch.cat(cls, 1).float(), torch.cat(reg, 1).float(), torch.cat(centers), torch.cat(stride_t)

    def forward(self, out: dict, strides: list[int], targets: list[Target]) -> dict[str, torch.Tensor]:
        cls, reg, centers, stride = self._flatten(out, strides)
        S, R = self.cfg.num_super, self.cfg.reg_max
        super_of = torch.tensor(self.cfg.super_of, device=cls.device)
        bins = torch.arange(R + 1, device=cls.device, dtype=torch.float32)
        dist = (reg.softmax(-1) * bins).sum(-1) * stride[None, :, None]
        boxes = torch.cat([centers - dist[..., :2], centers + dist[..., 2:]], -1)
        scores = cls.detach()[..., S:].sigmoid() * cls.detach()[..., :S].sigmoid()[..., super_of]

        cls_t, weight = torch.zeros_like(cls), torch.ones_like(cls[..., 0])
        n_pos, tss = 0, cls.new_zeros(())
        box_sum, dfl_sum = boxes.sum() * 0.0, reg.sum() * 0.0            # keep graph when no GT
        for i, t in enumerate(targets):
            a = self.assigner(scores[i], boxes[i].detach(), centers, t["boxes"], t["labels"], t["ignore"])
            weight[i] = (~a.ignore).float()
            fg = (a.gt_index >= 0).nonzero().flatten()
            if not len(fg):
                continue
            g, w = a.gt_index[fg], a.soft_score[fg]
            lab, gtb = t["labels"][g], t["boxes"][g]
            cls_t[i, fg, S + lab] = w
            cls_t[i, fg, super_of[lab]] = w
            n_pos += len(fg)
            tss = tss + w.sum()
            box_sum = box_sum + ((1 - elementwise_ciou(boxes[i, fg], gtb)) * w).sum()
            ltrb = torch.cat([centers[fg] - gtb[:, :2], gtb[:, 2:] - centers[fg]], -1) / stride[fg, None]
            dfl_sum = dfl_sum + (dfl_loss(reg[i, fg], ltrb, R) * w).sum()
        tss = tss.clamp_min(1.0)
        bce = F.binary_cross_entropy_with_logits(cls, cls_t, reduction="none").sum(-1)
        return {"cls": (bce * weight).sum() / tss, "box": box_sum / tss, "dfl": dfl_sum / tss,
                "num_pos": cls.new_tensor(float(n_pos))}


class DetectionLoss(nn.Module):
    """Total = L(o2m) + L(o2o) + lambda_focus * focus_loss."""

    def __init__(self, cfg: FocusNanoConfig, box: float = 7.5, cls: float = 0.5, dfl: float = 1.5,
                 focus: float = 0.5, o2m_topk: int = 10, alpha: float = 0.5, beta: float = 6.0):
        super().__init__()
        self.cfg, self.gain = cfg, {"box": box, "cls": cls, "dfl": dfl}
        self.focus_gain = focus
        self.o2m = HeadLoss(cfg, o2m_topk, alpha, beta)
        self.o2o = HeadLoss(cfg, 1, alpha, beta)

    def forward(self, out: dict, targets: list[Target], focus_target: torch.Tensor | None = None
                ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Return (total, detached per-term log). ``focus_target`` is the signed map in [-1, 1]."""
        logs: dict[str, torch.Tensor] = {}
        total = 0.0
        for name, fn in (("o2m", self.o2m), ("o2o", self.o2o)):
            if out[name] is None:
                continue
            parts = fn(out[name], out["strides"], targets)
            total = total + sum(self.gain[k] * parts[k] for k in self.gain)
            logs.update({f"{name}_{k}": v.detach() for k, v in parts.items()})
        if out["focus_logit"] is not None and focus_target is not None:
            # L1 of the bounded prediction vs. target, i.e. also the logged focus MAE
            fl = focus_loss(out["focus_logit"].float(), focus_target, signed=self.cfg.signed_focus)
            total = total + self.focus_gain * fl
            logs["focus_mae"] = fl.detach()
        logs["total"] = total.detach()
        return total, logs
