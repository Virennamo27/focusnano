"""FocusNano-Det: a sub-3M-parameter, defocus-aware detector for microscopy on edge devices.

Backbone : RepIR blocks (MobileOne reparameterization + MobileNet inverted residuals + ECA)
Neck     : Ghost-PAN with EfficientDet fast weighted fusion; C5 used as context only
Focus    : dense *signed* defocus map predicted from C3 (above vs below focus look different in
           bright-field), conditions every neck output via FiLM on (|d|, d)
Context  : one edge-friendly self-attention block on the stride-32 map (RT-DETR AIFI, LeViT BN, CPVT)
Head     : shared, decoupled, anchor-free; hierarchical classes (super-class x fine class);
           box regression with Distribution Focal Loss bins (GFL / YOLOv8)
NMS-free : YOLOv10 consistent dual assignments -- a one-to-many head for training signal and a
           one-to-one head that is the only head deployed; inference = top-k, no NMS
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import (ConvBNAct, EdgeAttention, FocusFiLM, GhostBlock, RepConv, RepIRBlock, WeightedFusion,
                     reparameterize_model)

ALL_STRIDES = (4, 8, 16, 32)


@dataclass
class FocusNanoConfig:
    # BBBC041 defaults: fine classes and their parent super-class
    class_names: tuple = ("red blood cell", "leukocyte", "ring", "trophozoite", "schizont",
                          "gametocyte")
    super_names: tuple = ("uninfected", "parasite")
    super_of: tuple = (0, 0, 1, 1, 1, 1)
    # backbone
    stem_ch: int = 16
    stage_ch: tuple = (32, 64, 128, 192)       # strides 4, 8, 16, 32
    stage_depth: tuple = (1, 2, 4, 2)
    stage_expand: tuple = (2, 3, 3, 3)
    num_branches: int = 2                       # MobileOne over-parameterization (train only)
    act: str = "relu"
    # neck / head
    neck_ch: int = 96
    # Detection levels. (8,16,32) halves compute vs (4,8,16); use (4,8,16) only if the
    # data audit shows many objects < ~16 px at training resolution.
    out_strides: tuple = (8, 16, 32)
    head_convs: int = 2
    reg_max: int = 7
    # focus
    use_focus: bool = True
    signed_focus: bool = True      # predict defocus direction too (tanh); False -> magnitude (sigmoid)
    focus_hidden: int = 32
    # global context on stride-32 map
    use_attn: bool = True
    attn_heads: int = 4
    # NMS-free (YOLOv10). max_det=0 -> return dense boxes/scores (needs NMS outside)
    dual_head: bool = True
    o2o_detach: bool = True        # one-to-one head does not push gradients into the shared features
    max_det: int = 300

    @classmethod
    def preset(cls, size: str = "s", **overrides):
        """Deployed (after reparameterization) sizes: 'n' ~0.97M params, 's' ~2.38M params."""
        sizes = {
            "n": {},
            "s": dict(stage_ch=(32, 72, 160, 288), stage_depth=(1, 3, 5, 3), neck_ch=128),
        }
        return cls(**{**sizes[size], **overrides})

    @property
    def num_classes(self):
        return len(self.class_names)

    @property
    def num_super(self):
        return len(self.super_names)


class Backbone(nn.Module):
    def __init__(self, cfg: FocusNanoConfig):
        super().__init__()
        self.stem = RepConv(3, cfg.stem_ch, 3, 2, num_branches=cfg.num_branches, act=cfg.act)
        stages, c_in = [], cfg.stem_ch
        for c_out, depth, e in zip(cfg.stage_ch, cfg.stage_depth, cfg.stage_expand):
            blocks = [RepIRBlock(c_in if i == 0 else c_out, c_out, s=2 if i == 0 else 1, expand=e,
                                 num_branches=cfg.num_branches, act=cfg.act) for i in range(depth)]
            stages.append(nn.Sequential(*blocks))
            c_in = c_out
        self.stages = nn.ModuleList(stages)

    def forward(self, x):
        x = self.stem(x)
        feats = []
        for stage in self.stages:
            x = stage(x)
            feats.append(x)
        return feats  # C2, C3, C4, C5


class GhostPAN(nn.Module):
    """Top-down over C_lo..C5, bottom-up over the output levels (BiFPN-style 3-input nodes)."""

    def __init__(self, in_chs, ch, out_strides, act="relu", attn_heads=0):
        super().__init__()
        self.attn = EdgeAttention(ch, attn_heads, act=act) if attn_heads else nn.Identity()
        self.lo = ALL_STRIDES.index(min(out_strides))
        self.hi = ALL_STRIDES.index(max(out_strides))
        self.out_idx = [ALL_STRIDES.index(s) for s in out_strides]
        self.lateral = nn.ModuleDict({str(i): ConvBNAct(in_chs[i], ch, 1, act=act)
                                      for i in range(self.lo, 4)})
        self.td_fuse = nn.ModuleDict({str(i): WeightedFusion(2) for i in range(self.lo, 3)})
        self.td_block = nn.ModuleDict({str(i): GhostBlock(ch, ch, act=act) for i in range(self.lo, 3)})
        self.down = nn.ModuleDict({str(i): ConvBNAct(ch, ch, 3, 2, groups=ch, act=act)
                                   for i in range(self.lo + 1, self.hi + 1)})
        self.bu_fuse = nn.ModuleDict({str(i): WeightedFusion(2 if i == 3 else 3)
                                      for i in range(self.lo + 1, self.hi + 1)})
        self.bu_block = nn.ModuleDict({str(i): GhostBlock(ch, ch, act=act)
                                       for i in range(self.lo + 1, self.hi + 1)})

    def forward(self, feats):
        lat = {i: self.lateral[str(i)](feats[i]) for i in range(self.lo, 4)}
        lat[3] = self.attn(lat[3])
        td = {3: lat[3]}
        for i in range(2, self.lo - 1, -1):
            up = F.interpolate(td[i + 1], scale_factor=2.0, mode="nearest")
            td[i] = self.td_block[str(i)](self.td_fuse[str(i)]([lat[i], up]))
        bu = {self.lo: td[self.lo]}
        for i in range(self.lo + 1, self.hi + 1):
            d = self.down[str(i)](bu[i - 1])
            inputs = [td[i], d] if i == 3 else [lat[i], td[i], d]
            bu[i] = self.bu_block[str(i)](self.bu_fuse[str(i)](inputs))
        return [bu[i] for i in self.out_idx]


class FocusEstimator(nn.Module):
    """Dense defocus map at stride 8 (one logit per location). Supervised with synthetic blur levels."""

    def __init__(self, c_in, hidden, act="relu"):
        super().__init__()
        self.net = nn.Sequential(ConvBNAct(c_in, hidden, 1, act=act),
                                 ConvBNAct(hidden, hidden, 3, groups=hidden, act=act),
                                 nn.Conv2d(hidden, 1, 1))

    def forward(self, c3):
        return self.net(c3)  # logits; sigmoid -> defocus level in [0, 1]


def _dw_sep(ch, act):
    return nn.Sequential(ConvBNAct(ch, ch, 3, groups=ch, act=act), ConvBNAct(ch, ch, 1, act=act))


class SharedHead(nn.Module):
    """One set of weights for all levels. Decoupled cls / reg towers of depthwise-separable convs."""

    def __init__(self, ch, num_super, num_classes, reg_max, n_convs=2, act="relu"):
        super().__init__()
        self.cls_tower = nn.Sequential(*[_dw_sep(ch, act) for _ in range(n_convs)])
        self.reg_tower = nn.Sequential(*[_dw_sep(ch, act) for _ in range(n_convs)])
        self.cls_out = nn.Conv2d(ch, num_super + num_classes, 1)
        self.reg_out = nn.Conv2d(ch, 4 * (reg_max + 1), 1)
        prior = -torch.log(torch.tensor((1 - 0.01) / 0.01))
        nn.init.constant_(self.cls_out.bias, prior.item())
        nn.init.zeros_(self.reg_out.bias)

    def forward(self, x):
        return self.cls_out(self.cls_tower(x)), self.reg_out(self.reg_tower(x))


class FocusNanoDet(nn.Module):
    def __init__(self, cfg: FocusNanoConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or FocusNanoConfig()
        assert len(cfg.super_of) == cfg.num_classes
        self.backbone = Backbone(cfg)
        self.neck = GhostPAN(cfg.stage_ch, cfg.neck_ch, cfg.out_strides, act=cfg.act,
                             attn_heads=cfg.attn_heads if cfg.use_attn else 0)
        self.focus = FocusEstimator(cfg.stage_ch[1], cfg.focus_hidden, cfg.act) if cfg.use_focus else None
        self.film = (nn.ModuleList(FocusFiLM(cfg.neck_ch, in_ch=2 if cfg.signed_focus else 1)
                                   for _ in cfg.out_strides) if cfg.use_focus else None)
        mk_head = lambda: SharedHead(cfg.neck_ch, cfg.num_super, cfg.num_classes, cfg.reg_max,
                                     cfg.head_convs, cfg.act)
        self.head = mk_head()                                   # one-to-many (train-only if dual)
        self.head_o2o = mk_head() if cfg.dual_head else None    # one-to-one (deployed)
        self.register_buffer("super_index", torch.tensor(cfg.super_of, dtype=torch.long),
                             persistent=False)
        self.register_buffer("dfl_bins", torch.arange(cfg.reg_max + 1, dtype=torch.float32),
                             persistent=False)
        self.export_mode = False

    # ------------------------------------------------------------------ forward
    def _features(self, x, focus_map=None):
        feats = self.backbone(x)
        outs = self.neck(feats)
        focus_logit = None
        if self.focus is not None:
            focus_logit = self.focus(feats[1])
            if focus_map is not None and self.training:
                d = F.adaptive_avg_pool2d(focus_map, focus_logit.shape[-2:])
            else:
                d = torch.tanh(focus_logit) if self.cfg.signed_focus else torch.sigmoid(focus_logit)
            cond = torch.cat([d.abs(), d], 1) if self.cfg.signed_focus else d
            outs = [film(o, cond) for film, o in zip(self.film, outs)]
        return outs, focus_logit

    def forward(self, x, focus_map: torch.Tensor | None = None):
        """
        x         : B,3,H,W (H, W divisible by 32)
        focus_map : optional ground-truth defocus map, [-1,1] if signed else [0,1] (B,1,h,w), to teacher-force
                    the FiLM during early training; the estimator is still trained on it.
        train     -> dict: o2m / o2o raw per-level outputs, focus_logit, strides (for the loss)
        eval      -> dual_head and max_det>0: (boxes B,K,4, conf B,K, labels B,K)  -- no NMS needed
                     otherwise:                (boxes B,N,4, scores B,N,C)       -- run NMS after
        """
        if self.training and not self.export_mode:
            outs, focus_logit = self._features(x, focus_map)
            c, r = zip(*(self.head(o) for o in outs))
            res = {"o2m": {"cls": list(c), "reg": list(r)}, "o2o": None,
                   "focus_logit": focus_logit, "strides": list(self.cfg.out_strides)}
            if self.head_o2o is not None:
                oo = [o.detach() for o in outs] if self.cfg.o2o_detach else outs
                c, r = zip(*(self.head_o2o(o) for o in oo))
                res["o2o"] = {"cls": list(c), "reg": list(r)}
            return res
        boxes, scores = self.predict_dense(x)
        if self.head_o2o is not None and self.cfg.max_det > 0:
            return self.select_topk(boxes, scores)
        return boxes, scores

    def predict_dense(self, x):
        """Per-anchor boxes and class scores from the deployed head (o2o if dual, else o2m)."""
        outs, _ = self._features(x)
        head = self.head_o2o if self.head_o2o is not None else self.head
        cls, reg = zip(*(head(o) for o in outs))
        return self.decode(cls, reg)

    def select_topk(self, boxes, scores):
        """NMS-free selection: best class per anchor, then top-k anchors."""
        k = min(self.cfg.max_det, scores.shape[1])
        conf, labels = scores.max(-1)
        conf, idx = conf.topk(k, dim=1)
        boxes = boxes.gather(1, idx.unsqueeze(-1).expand(-1, -1, 4))
        return boxes, conf, labels.gather(1, idx)

    # ------------------------------------------------------------------ decode
    def decode(self, cls_levels, reg_levels):
        boxes, scores = [], []
        S, R = self.cfg.num_super, self.cfg.reg_max + 1
        for cls, reg, stride in zip(cls_levels, reg_levels, self.cfg.out_strides):
            b, _, h, w = cls.shape
            ys = torch.arange(h, device=cls.device, dtype=cls.dtype)
            xs = torch.arange(w, device=cls.device, dtype=cls.dtype)
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            centers = torch.stack([(gx + 0.5) * stride, (gy + 0.5) * stride], -1).reshape(1, -1, 2)

            reg = reg.reshape(b, 4, R, h * w).permute(0, 3, 1, 2)          # B,HW,4,R
            dist = (reg.softmax(-1) * self.dfl_bins).sum(-1) * stride       # B,HW,4 (l,t,r,b)
            boxes.append(torch.cat([centers - dist[..., :2], centers + dist[..., 2:]], -1))

            cls = cls.reshape(b, cls.shape[1], h * w).permute(0, 2, 1)      # B,HW,S+F
            p_super = torch.sigmoid(cls[..., :S]).index_select(-1, self.super_index)
            scores.append(torch.sigmoid(cls[..., S:]) * p_super)
        return torch.cat(boxes, 1), torch.cat(scores, 1)

    # ------------------------------------------------------------------ deploy
    def deploy(self):
        """Drop the train-only one-to-many head (if dual), merge branches + BNs, switch to inference."""
        if self.head_o2o is not None:
            self.head = None
        reparameterize_model(self)
        self.export_mode = True
        return self


def count_params(model: nn.Module, trainable_only=False) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)
