"""Box-aware crop / flip / rotate and stain jitter on uint8 HWC RGB arrays (xyxy pixel boxes)."""
from __future__ import annotations

import cv2
import numpy as np


def clip_boxes(boxes: np.ndarray, x0: float, y0: float, x1: float, y1: float) -> tuple[np.ndarray, np.ndarray]:
    """Clip to a window. Returns (clipped boxes in the same frame, visible area fraction)."""
    out = boxes.copy()
    out[:, 0::2] = out[:, 0::2].clip(x0, x1)
    out[:, 1::2] = out[:, 1::2].clip(y0, y1)
    vis = (out[:, 2] - out[:, 0]) * (out[:, 3] - out[:, 1])
    full = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return out, vis / np.maximum(full, 1e-6)


def rot90(img: np.ndarray, boxes: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Rotate k*90 degrees counter-clockwise (np.rot90)."""
    b = boxes.copy()
    w = img.shape[1]
    for _ in range(k % 4):
        b = np.stack([b[:, 1], w - b[:, 2], b[:, 3], w - b[:, 0]], 1)
        img = np.rot90(img)
        w = img.shape[1]
    return img, b


def hflip(img: np.ndarray, boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mirror left-right."""
    b = boxes.copy()
    b[:, [0, 2]] = img.shape[1] - boxes[:, [2, 0]]
    return img[:, ::-1], b


def hsv_jitter(img: np.ndarray, rng: np.random.Generator, gains: tuple[float, float, float]) -> np.ndarray:
    """Mild random hue / saturation / value gain (stain variation)."""
    r = rng.uniform(-1, 1, 3) * np.asarray(gains) + 1
    h, s, v = cv2.split(cv2.cvtColor(img, cv2.COLOR_RGB2HSV))
    x = np.arange(256)
    lut_h = ((x * r[0]) % 180).astype(np.uint8)
    lut_s, lut_v = (np.clip(x * g, 0, 255).astype(np.uint8) for g in r[1:])
    return cv2.cvtColor(cv2.merge((lut_h[h], lut_s[s], lut_v[v])), cv2.COLOR_HSV2RGB)
