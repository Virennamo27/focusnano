"""Save 16 annotated training samples, with and without defocus augmentation, to runs/vis/.

    python tools/visualize_dataset.py [--mode physics|gaussian] [--dx-um 0.07]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from focusnano.data.dataset import TrainDataset, load_records  # noqa: E402
from focusnano.data.defocus import DefocusAugment, OpticsConfig  # noqa: E402
from focusnano.models import FocusNanoConfig  # noqa: E402

COLORS = [(60, 160, 60), (0, 0, 0), (220, 30, 30), (30, 60, 220), (200, 0, 200), (255, 140, 0)]


def draw(img: torch.Tensor, target: dict) -> np.ndarray:
    """Float 3,H,W image in [0,1] -> annotated RGB uint8."""
    im = np.ascontiguousarray((img.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8))
    for b, l in zip(target["boxes"].int().tolist(), target["labels"].tolist()):
        cv2.rectangle(im, b[:2], b[2:], COLORS[l], 2)
        cv2.putText(im, FocusNanoConfig().class_names[l][:6], (b[0] + 2, b[1] + 14), 0, 0.45, COLORS[l], 1)
    for b in target["ignore"].int().tolist():
        cv2.rectangle(im, b[:2], b[2:], (255, 255, 0), 4)
    return im


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", default=str(ROOT / "data/bbbc041/train.json"))
    ap.add_argument("--out", type=Path, default=ROOT / "runs/vis")
    ap.add_argument("--mode", default="physics", choices=["physics", "gaussian"])
    ap.add_argument("--dx-um", type=float, default=0.07)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    ds = TrainDataset(load_records(a.ann), seed=a.seed)
    rng = np.random.default_rng(a.seed)
    aug = DefocusAugment(OpticsConfig(dx_um=a.dx_um), mode=a.mode, p=1.0, z_max_um=3.0)
    a.out.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(a.seed)
    sheet = []
    for k, i in enumerate(rng.choice(len(ds), 16, replace=False)):
        img, t = ds[int(i)]
        img = img[None].float() / 255
        out, z = aug(img, generator=gen)
        pair = np.concatenate([draw(img[0], t), draw(out[0], t)], 1)
        cv2.putText(pair, f"z {z.min() * 3:+.1f}..{z.max() * 3:+.1f} um", (650, 630), 0, 0.7, (255, 0, 0), 2)
        cv2.imwrite(str(a.out / f"{k:02d}.png"), pair[:, :, ::-1])
        sheet.append(cv2.resize(pair, (640, 320), interpolation=cv2.INTER_AREA))
    grid = np.concatenate([np.concatenate(sheet[r * 2:r * 2 + 2], 1) for r in range(8)])
    cv2.imwrite(str(a.out / "sheet.png"), grid[:, :, ::-1])
    print(f"saved 16 samples (left: clean, right: {a.mode} defocus) to {a.out}")


if __name__ == "__main__":
    main()
