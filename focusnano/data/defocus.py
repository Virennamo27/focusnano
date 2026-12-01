"""Physics-based, signed, spatially varying defocus for bright-field microscopy.

Why: in bright-field, defocus is *signed*. A cell above the focal plane and the same cell below it
look different (contrast inverts through focus, as the transport-of-intensity equation predicts:
dI/dz = -(1/k) div(I grad(phi)), which is antisymmetric in z). Gaussian / disk blur is symmetric
in z and cannot produce this. This module simulates it and returns a dense signed defocus target.

Model (training-time only, zero inference cost):
  1. Thin-object field   U0 = sqrt(I) * exp(i*phi),  phi = -r * ln(I)
     (single-material assumption: phase proportional to optical thickness, as in Paganin's
      method; r is randomised per sample as domain randomisation since it is unknown per stain)
  2. Partially coherent (Abbe) imaging: sum intensities over L condenser illumination angles f0
         I_z = mean_f0 | IFFT( S(g) * P(g+f0) * H_z(g+f0) ) |^2
     P = objective pupil (|f| <= NA_obj / lambda), H_z = angular-spectrum propagator.
  3. Spatially varying defocus: propagate to K depths, then blend per pixel using a smooth random
     field z(x, y) (slide tilt + cells at different heights). Target = z / z_max in [-1, 1].

All of it runs on GPU in torch, batched. Pixel size and NA must be set (or randomised) per dataset,
and the simulator should be checked against real through-focus images before trusting it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class OpticsConfig:
    dx_um: float = 0.1                          # sample-plane pixel size (calibrate per dataset)
    wavelengths_um: tuple = (0.61, 0.55, 0.47)  # R, G, B centre wavelengths
    na_obj: float = 1.25                        # e.g. 100x oil objective
    na_cond: float = 0.5                        # condenser NA -> partial coherence
    n_medium: float = 1.515                     # immersion oil
    n_illum: int = 5                            # condenser samples (1 = coherent)
    pad: int = 32                               # reflect padding against FFT wrap-around


def _illumination_points(n: int) -> list[tuple[float, float]]:
    """Unit-disk sample points for the condenser aperture: centre + ring."""
    if n <= 1:
        return [(0.0, 0.0)]
    ring = n - 1
    return [(0.0, 0.0)] + [(0.7 * math.cos(2 * math.pi * i / ring),
                            0.7 * math.sin(2 * math.pi * i / ring)) for i in range(ring)]


def _background(img: torch.Tensor, q: float = 0.95) -> torch.Tensor:
    """Per-image, per-channel background level (bright-field background is the brightest)."""
    b, c = img.shape[:2]
    return img.reshape(b, c, -1).quantile(q, dim=-1).clamp_min(1e-3).reshape(b, c, 1, 1)


@torch.no_grad()
def propagate_stack(img: torch.Tensor, z_um: torch.Tensor | list, optics: OpticsConfig,
                    phase_ratio: torch.Tensor | float = 1.0) -> torch.Tensor:
    """Bright-field images refocused to each depth.

    img         : B,C,H,W in [0,1] (C must match len(optics.wavelengths_um))
    z_um        : K depths in micrometres (signed; 0 = original focus)
    phase_ratio : scalar or B-tensor, phase per unit absorption (randomise in training)
    returns     : B,K,C,H,W in [0,1]
    """
    b, c, h, w = img.shape
    assert c == len(optics.wavelengths_um)
    dev = img.device
    z = torch.as_tensor(z_um, dtype=torch.float32, device=dev).flatten()
    r = torch.as_tensor(phase_ratio, dtype=torch.float32, device=dev).reshape(-1, 1, 1, 1)

    bg = _background(img)
    trans = (img / bg).clamp(1e-3, 1.0)
    p = optics.pad
    trans = F.pad(trans, (p, p, p, p), mode="reflect")
    hp, wp = trans.shape[-2:]

    field = torch.polar(trans.sqrt(), -r * torch.log(trans))          # B,C,Hp,Wp complex
    spec = torch.fft.fft2(field)

    fy = torch.fft.fftfreq(hp, d=optics.dx_um, device=dev)
    fx = torch.fft.fftfreq(wp, d=optics.dx_um, device=dev)
    gy, gx = torch.meshgrid(fy, fx, indexing="ij")                    # Hp,Wp (cycles / um)
    lam = torch.tensor(optics.wavelengths_um, device=dev).reshape(1, c, 1, 1)
    k_med = optics.n_medium / lam                                     # 1,C,1,1
    f_cut = optics.na_obj / lam
    pts = _illumination_points(optics.n_illum)

    out = torch.zeros(b, len(z), c, h, w, device=dev)
    for (ux, uy) in pts:
        f0x = optics.na_cond / lam * ux
        f0y = optics.na_cond / lam * uy
        sx, sy = gx + f0x, gy + f0y                                   # 1,C,Hp,Wp
        rho2 = sx ** 2 + sy ** 2
        pupil = (rho2 <= f_cut ** 2).to(spec.dtype)
        kz = torch.sqrt((k_med ** 2 - rho2).clamp_min(0.0))
        kz0 = torch.sqrt((k_med ** 2 - f0x ** 2 - f0y ** 2).clamp_min(0.0))
        base = spec * pupil
        for i, zi in enumerate(z):
            # subtract the carrier's own phase (does not change intensity, keeps numbers tame)
            prop = torch.polar(torch.ones_like(kz), 2 * math.pi * zi * (kz - kz0))
            u = torch.fft.ifft2(base * prop)
            out[:, i] += (u.abs() ** 2)[..., p:p + h, p:p + w]
    out = out / len(pts)
    return (out * bg.unsqueeze(1)).clamp(0.0, 1.0)


@torch.no_grad()
def gaussian_stack(img: torch.Tensor, z_um, sigma_px_per_um: float = 1.5) -> torch.Tensor:
    """Symmetric baseline: Gaussian blur with sigma proportional to |z| (what most papers use)."""
    out = []
    for zi in torch.as_tensor(z_um, dtype=torch.float32).flatten().tolist():
        s = abs(zi) * sigma_px_per_um
        if s < 0.3:
            out.append(img)
            continue
        k = int(2 * math.ceil(3 * s) + 1)
        x = torch.arange(k, device=img.device, dtype=img.dtype) - k // 2
        g = torch.exp(-x ** 2 / (2 * s * s))
        g = (g / g.sum()).reshape(1, 1, 1, k)
        c = img.shape[1]
        y = F.pad(img, (k // 2, k // 2, k // 2, k // 2), mode="reflect")
        y = F.conv2d(y, g.expand(c, 1, 1, k), groups=c)
        y = F.conv2d(y, g.transpose(-1, -2).expand(c, 1, k, 1), groups=c)
        out.append(y)
    return torch.stack(out, 1)


def random_defocus_field(b: int, h: int, w: int, z_max: float, device="cpu",
                         generator: torch.Generator | None = None) -> torch.Tensor:
    """Smooth signed defocus field (um): global offset + tilt + low-frequency bumps. B,1,H,W."""
    g = generator
    rnd = lambda *s: torch.rand(*s, generator=g, device="cpu").to(device)  # noqa: E731
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, h, device=device),
                            torch.linspace(-1, 1, w, device=device), indexing="ij")
    offset = (rnd(b, 1, 1, 1) * 2 - 1) * 0.6
    tilt = (rnd(b, 2, 1, 1) * 2 - 1) * 0.3
    bumps = F.interpolate(rnd(b, 1, 4, 4) * 2 - 1, size=(h, w), mode="bicubic", align_corners=True)
    field = offset + tilt[:, :1] * xx + tilt[:, 1:] * yy + 0.4 * bumps
    return (field.clamp(-1, 1) * z_max)


def blend_stack(stack: torch.Tensor, levels: torch.Tensor, field: torch.Tensor) -> torch.Tensor:
    """Per-pixel linear interpolation between the two nearest depths. stack B,K,C,H,W; field B,1,H,W."""
    k = len(levels)
    dz = (levels[-1] - levels[0]) / (k - 1)
    pos = ((field - levels[0]) / dz).clamp(0, k - 1 - 1e-6)           # B,1,H,W
    lo = pos.floor().long()
    t = (pos - lo).unsqueeze(1)                                       # B,1,1,H,W
    c = stack.shape[2]
    idx = lo.unsqueeze(1).expand(-1, 1, c, -1, -1)                    # B,1,C,H,W
    a = stack.gather(1, idx)
    bnext = stack.gather(1, (idx + 1).clamp(max=k - 1))
    return ((1 - t) * a + t * bnext).squeeze(1)


class DefocusAugment(nn.Module):
    """Batch augmentation. Returns (images, signed target map in [-1, 1] at full resolution).

    mode="physics"  : signed, partially coherent bright-field defocus (this work)
    mode="gaussian" : symmetric Gaussian blur with the same field (baseline for the ablation)
    """

    def __init__(self, optics: OpticsConfig | None = None, mode="physics", p=0.7, z_max_um=3.0,
                 n_levels=7, phase_ratio=(0.3, 3.0), na_cond=(0.3, 0.8)):
        super().__init__()
        self.optics = optics or OpticsConfig()
        self.mode, self.p, self.z_max, self.n_levels = mode, p, z_max_um, n_levels
        self.phase_ratio, self.na_cond = phase_ratio, na_cond

    @torch.no_grad()
    def forward(self, img: torch.Tensor, generator: torch.Generator | None = None):
        b, _, h, w = img.shape
        dev = img.device
        target = torch.zeros(b, 1, h, w, device=dev)
        apply = torch.rand(b, generator=generator) < self.p
        if not apply.any():
            return img, target
        sel = apply.nonzero().flatten().to(dev)
        x = img[sel]
        levels = torch.linspace(-self.z_max, self.z_max, self.n_levels, device=dev)
        field = random_defocus_field(len(sel), h, w, self.z_max, dev, generator)
        if self.mode == "physics":
            lo, hi = self.phase_ratio
            r = lo + (hi - lo) * torch.rand(len(sel), generator=generator).to(dev)
            optics = OpticsConfig(**{**self.optics.__dict__,
                                     "na_cond": float(torch.empty(1).uniform_(*self.na_cond,
                                                                              generator=generator))})
            stack = propagate_stack(x, levels, optics, r)
        else:
            stack = gaussian_stack(x, levels)
        out = img.clone()
        out[sel] = blend_stack(stack, levels, field)
        target[sel] = field / self.z_max
        return out, target


def focus_loss(focus_logit: torch.Tensor, target: torch.Tensor, signed: bool = True) -> torch.Tensor:
    """L1 between predicted defocus (tanh for signed, sigmoid for magnitude) and the target,
    which is average-pooled to the estimator's resolution."""
    t = F.adaptive_avg_pool2d(target, focus_logit.shape[-2:])
    if signed:
        return F.l1_loss(torch.tanh(focus_logit), t)
    return F.l1_loss(torch.sigmoid(focus_logit), t.abs())
