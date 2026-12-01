"""Edge-friendly building blocks for FocusNano-Det.

Everything here exports to plain Conv / ReLU / Add / Mul / Resize ops after
`reparameterize()`, so it quantizes cleanly to INT8 and runs on TFLite, NCNN,
OpenVINO and TensorRT without custom ops.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _act(name: str | None) -> nn.Module:
    if name is None:
        return nn.Identity()
    return {"relu": nn.ReLU(inplace=True), "relu6": nn.ReLU6(inplace=True),
            "hswish": nn.Hardswish(inplace=True)}[name]


def _fuse_conv_bn(kernel: torch.Tensor, bn: nn.BatchNorm2d):
    """Fold BatchNorm into a conv kernel. Returns (kernel, bias)."""
    std = (bn.running_var + bn.eps).sqrt()
    t = (bn.weight / std).reshape(-1, 1, 1, 1)
    return kernel * t, bn.bias - bn.running_mean * bn.weight / std


class ConvBNAct(nn.Module):
    """Conv + BN + activation. `reparameterize()` folds the BN into the conv."""

    def __init__(self, c_in, c_out, k=1, s=1, groups=1, act="relu"):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, k, s, k // 2, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(c_out)
        self.act = _act(act)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

    @torch.no_grad()
    def reparameterize(self):
        if isinstance(self.bn, nn.Identity):
            return
        w, b = _fuse_conv_bn(self.conv.weight, self.bn)
        conv = nn.Conv2d(self.conv.in_channels, self.conv.out_channels, self.conv.kernel_size,
                         self.conv.stride, self.conv.padding, groups=self.conv.groups, bias=True)
        conv.weight.copy_(w)
        conv.bias.copy_(b)
        self.conv, self.bn = conv, nn.Identity()


class RepConv(nn.Module):
    """MobileOne-style reparameterizable conv.

    Training: `num_branches` parallel kxk conv+BN, plus a 1x1 conv+BN branch
    (when k > 1) and an identity BN branch (when shapes allow).
    Deployment: one kxk conv with bias.
    """

    def __init__(self, c_in, c_out, k=3, s=1, groups=1, num_branches=2, act="relu"):
        super().__init__()
        self.c_in, self.c_out, self.k, self.s, self.groups = c_in, c_out, k, s, groups
        self.act = _act(act)
        self.deployed = False
        self.branches = nn.ModuleList(
            nn.Sequential(nn.Conv2d(c_in, c_out, k, s, k // 2, groups=groups, bias=False),
                          nn.BatchNorm2d(c_out))
            for _ in range(num_branches))
        self.scale = (nn.Sequential(nn.Conv2d(c_in, c_out, 1, s, 0, groups=groups, bias=False),
                                    nn.BatchNorm2d(c_out)) if k > 1 else None)
        self.identity = nn.BatchNorm2d(c_out) if (c_in == c_out and s == 1) else None

    def forward(self, x):
        if self.deployed:
            return self.act(self.fused(x))
        out = sum(b(x) for b in self.branches)
        if self.scale is not None:
            out = out + self.scale(x)
        if self.identity is not None:
            out = out + self.identity(x)
        return self.act(out)

    @torch.no_grad()
    def reparameterize(self):
        if self.deployed:
            return
        dev = self.branches[0][0].weight.device
        k_total = torch.zeros(self.c_out, self.c_in // self.groups, self.k, self.k, device=dev)
        b_total = torch.zeros(self.c_out, device=dev)
        for br in self.branches:
            w, b = _fuse_conv_bn(br[0].weight, br[1])
            k_total += w
            b_total += b
        if self.scale is not None:
            w, b = _fuse_conv_bn(self.scale[0].weight, self.scale[1])
            pad = self.k // 2
            k_total += F.pad(w, [pad, pad, pad, pad])
            b_total += b
        if self.identity is not None:
            in_per_group = self.c_in // self.groups
            id_kernel = torch.zeros_like(k_total)
            for i in range(self.c_in):
                id_kernel[i, i % in_per_group, self.k // 2, self.k // 2] = 1.0
            w, b = _fuse_conv_bn(id_kernel, self.identity)
            k_total += w
            b_total += b
        self.fused = nn.Conv2d(self.c_in, self.c_out, self.k, self.s, self.k // 2,
                               groups=self.groups, bias=True).to(dev)
        self.fused.weight.copy_(k_total)
        self.fused.bias.copy_(b_total)
        del self.branches, self.scale, self.identity
        self.deployed = True


class ECA(nn.Module):
    """Efficient Channel Attention: ~3 parameters per block."""

    def __init__(self, channels, gamma=2, b=1):
        super().__init__()
        k = int(abs((math.log2(channels) + b) / gamma))
        k = k if k % 2 else k + 1
        self.conv = nn.Conv1d(1, 1, k, padding=k // 2, bias=False)

    def forward(self, x):
        y = x.mean((2, 3), keepdim=False).unsqueeze(1)          # B,1,C
        y = torch.sigmoid(self.conv(y)).transpose(1, 2).unsqueeze(-1)  # B,C,1,1
        return x * y


class RepIRBlock(nn.Module):
    """Inverted residual block (MobileNetV2/V4-UIB) built from RepConvs + ECA.

    expand 1x1 -> depthwise 3x3 (stride) -> project 1x1 (linear) -> ECA -> +skip
    """

    def __init__(self, c_in, c_out, s=1, expand=2, num_branches=2, act="relu", eca=True):
        super().__init__()
        hidden = int(round(c_in * expand))
        self.expand = RepConv(c_in, hidden, 1, 1, num_branches=num_branches, act=act)
        self.dw = RepConv(hidden, hidden, 3, s, groups=hidden, num_branches=num_branches, act=act)
        self.project = RepConv(hidden, c_out, 1, 1, num_branches=num_branches, act=None)
        self.eca = ECA(c_out) if eca else nn.Identity()
        self.residual = (s == 1 and c_in == c_out)

    def forward(self, x):
        y = self.eca(self.project(self.dw(self.expand(x))))
        return x + y if self.residual else y


class GhostModule(nn.Module):
    """GhostNet module: half the channels from a 1x1 conv, the rest from a cheap depthwise op."""

    def __init__(self, c_in, c_out, act="relu"):
        super().__init__()
        self.c_out = c_out
        c_primary = math.ceil(c_out / 2)
        self.primary = ConvBNAct(c_in, c_primary, 1, act=act)
        self.cheap = ConvBNAct(c_primary, c_primary, 3, groups=c_primary, act=act)

    def forward(self, x):
        y = self.primary(x)
        return torch.cat([y, self.cheap(y)], 1)[:, :self.c_out]


class GhostBlock(nn.Module):
    """Ghost bottleneck used in the neck: Ghost(expand) -> DW 5x5 -> Ghost(project) + skip."""

    def __init__(self, c_in, c_out, expand=2, act="relu"):
        super().__init__()
        hidden = int(c_in * expand)
        self.ghost1 = GhostModule(c_in, hidden, act=act)
        self.dw = ConvBNAct(hidden, hidden, 5, groups=hidden, act=None)
        self.ghost2 = GhostModule(hidden, c_out, act=None)
        self.skip = nn.Identity() if c_in == c_out else ConvBNAct(c_in, c_out, 1, act=None)

    def forward(self, x):
        return self.ghost2(self.dw(self.ghost1(x))) + self.skip(x)


class WeightedFusion(nn.Module):
    """EfficientDet fast normalized fusion: n learnable scalars."""

    def __init__(self, n, eps=1e-4):
        super().__init__()
        self.w = nn.Parameter(torch.ones(n))
        self.eps = eps

    def forward(self, xs):
        w = F.relu(self.w)
        w = w / (w.sum() + self.eps)
        return sum(w[i] * x for i, x in enumerate(xs))


class EdgeAttention(nn.Module):
    """Single-scale self-attention on the lowest-resolution map (RT-DETR's AIFI idea),
    made edge-friendly:
      - BatchNorm instead of LayerNorm, so every norm folds into a conv (LeViT)
      - conditional positional encoding via a depthwise 3x3 conv, so any input size works (CPVT)
      - 1x1 convs for qkv / projection / FFN -> plain Conv + MatMul + Softmax in ONNX
    """

    def __init__(self, ch, heads=4, ffn_expand=2, act="relu"):
        super().__init__()
        assert ch % heads == 0
        self.heads, self.scale = heads, (ch // heads) ** -0.5
        self.cpe = ConvBNAct(ch, ch, 3, groups=ch, act=None)
        self.qkv = ConvBNAct(ch, 3 * ch, 1, act=None)
        self.proj = ConvBNAct(ch, ch, 1, act=None)
        self.ffn = nn.Sequential(ConvBNAct(ch, ch * ffn_expand, 1, act=act),
                                 ConvBNAct(ch * ffn_expand, ch, 1, act=None))

    def forward(self, x):
        x = x + self.cpe(x)
        b, c, h, w = x.shape
        q, k, v = self.qkv(x).reshape(b, 3, self.heads, c // self.heads, h * w).unbind(1)
        attn = ((q.transpose(-2, -1) @ k) * self.scale).softmax(-1)        # B,heads,N,N
        y = (v @ attn.transpose(-2, -1)).reshape(b, c, h, w)                # B,C,H,W
        x = x + self.proj(y)
        return x + self.ffn(x)


class FocusFiLM(nn.Module):
    """Spatially varying FiLM conditioned on a predicted focus (defocus) map.

    focus map (B,in_ch,h,w) -> 1x1 conv -> ReLU -> 1x1 conv -> (gamma, beta), each C channels.
    Signed focus uses in_ch=2: (|d|, d) so magnitude and direction are both easy to use.
    Zero-initialised last layer => starts as identity, so the plain detector is
    the starting point and the ablation is clean.
    """

    def __init__(self, channels, hidden=16, in_ch=1):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(in_ch, hidden, 1), nn.ReLU(inplace=True),
                                 nn.Conv2d(hidden, 2 * channels, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, focus):
        if focus.shape[-2:] != x.shape[-2:]:
            focus = F.interpolate(focus, size=x.shape[-2:], mode="bilinear", align_corners=False)
        gamma, beta = self.net(focus).chunk(2, dim=1)
        return x * (1 + gamma) + beta


def reparameterize_model(model: nn.Module) -> nn.Module:
    """Merge all training-time branches / BNs in place. Call on a model in eval mode."""
    model.eval()
    for m in list(model.modules()):
        if hasattr(m, "reparameterize") and m is not model:
            m.reparameterize()
    return model
