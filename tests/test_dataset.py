"""Checks for transforms, crops, ignore handling and repeat-factor sampling (no dataset needed).

Run:  python -m pytest tests -q      (or)      python tests/test_dataset.py
"""
import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from focusnano.data.dataset import (EvalDataset, Record, RepeatFactorSampler, TrainDataset,  # noqa: E402
                                    collate, repeat_factors)
from focusnano.data.transforms import hflip, rot90  # noqa: E402


def _records(n=6, w=900, h=800):
    d, rng, recs = Path(tempfile.mkdtemp()), np.random.default_rng(0), []
    for i in range(n):
        img = np.full((h, w, 3), 200, np.uint8)
        xy = rng.integers(0, [w - 90, h - 90], (12, 2))
        boxes = np.concatenate([xy, xy + 80], 1).astype(np.float32)
        labels = np.zeros(12, np.int64)
        if i % 3 == 0:
            labels[0] = 2
        cv2.imwrite(str(d / f"{i}.png"), img)
        recs.append(Record(i, d / f"{i}.png", w, h, boxes, labels, np.array([[0, 0, 900, 30]], np.float32)))
    return recs


def test_geometry_follows_pixels():
    img = np.zeros((40, 60, 3), np.uint8)
    img[5:15, 20:50] = 255
    box = np.array([[20, 5, 50, 15]], np.float32)
    for k in range(4):
        for f in (False, True):
            im, b = rot90(img, box, k)
            if f:
                im, b = hflip(im, b)
            ys, xs = np.nonzero(im[..., 0])
            assert b[0].tolist() == [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]


def test_crops():
    recs = _records()
    ds = TrainDataset(recs, rare_p=1.0)
    for mosaic in (0.0, 1.0):
        ds.set_epoch(1, mosaic)
        for i in range(60):
            img, t = ds[(i, i % 6)]
            assert img.shape == (3, 640, 640)
            b = t["boxes"]
            assert (b >= 0).all() and (b <= 640).all() and len(b) == len(t["labels"])
            assert ((b[:, 2:] - b[:, :2]).prod(1) >= 0.4 * 6400 - 1e-3).all()
            assert (t["labels"] != 0).any()
    a, b = ds[(3, 3)], ds[(3, 3)]
    assert (a[0] == b[0]).all() and (a[1]["boxes"] == b[1]["boxes"]).all()


def test_eval_padding():
    imgs, t = collate([EvalDataset(_records(1))[0]])
    assert imgs.shape == (1, 3, 800, 928) and t[0]["ignore"].shape == (1, 4)
    assert (imgs[..., 900:] == 114).all() and (imgs[..., :900] == 200).all()


def test_repeat_factor():
    recs = _records(100, 100, 100)
    for i, r in enumerate(recs):
        r.labels[:] = 0
        if i < 4:
            r.labels[0] = 5                                       # frequency 0.04 -> sqrt(.1/.04)
    rf = repeat_factors(recs)
    assert np.allclose(rf[:4], np.sqrt(2.5)) and (rf[4:] == 1).all()
    s = RepeatFactorSampler(recs)
    assert list(s) == list(s) and len(s) == len(list(s))
    o = list(s)
    s.set_epoch(1)
    assert list(s) != o


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
