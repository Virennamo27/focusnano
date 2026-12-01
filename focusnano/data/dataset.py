"""BBBC041 COCO datasets: 640x640 training crops and full-image val/test, plus repeat-factor sampling."""
from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from multiprocessing import Value
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, Sampler

from .transforms import clip_boxes, hflip, hsv_jitter, rot90

PAD_VALUE = 114
cv2.setNumThreads(0)


@dataclass
class Record:
    """One image and its annotations (xyxy px)."""

    image_id: int
    path: Path
    width: int
    height: int
    boxes: np.ndarray    # M,4
    labels: np.ndarray   # M
    ignore: np.ndarray   # K,4


def load_records(ann_file: str | Path) -> list[Record]:
    """Read a COCO JSON written by tools/prepare_bbbc041.py."""
    ann_file = Path(ann_file)
    coco = json.loads(ann_file.read_text())
    root = (ann_file.parent / coco.get("info", {}).get("image_root", ".")).resolve()
    by_img: dict[int, list] = {i["id"]: [] for i in coco["images"]}
    for a in coco["annotations"]:
        by_img[a["image_id"]].append(a)
    out = []
    for im in coco["images"]:
        def arr(anns):
            b = np.array([a["bbox"] for a in anns], np.float32).reshape(-1, 4)
            b[:, 2:] += b[:, :2]
            return b
        real = [a for a in by_img[im["id"]] if not a["iscrowd"]]
        out.append(Record(im["id"], root / im["file_name"], im["width"], im["height"], arr(real),
                          np.array([a["category_id"] for a in real], np.int64),
                          arr([a for a in by_img[im["id"]] if a["iscrowd"]])))
    return out


def read_image(path: Path, cache_dir: Path | None = None) -> np.ndarray:
    """RGB uint8 HWC. With ``cache_dir`` decoded pixels are memory-mapped, so crops read only their rows."""
    if cache_dir is not None:
        f = cache_dir / (path.name + ".npy")
        if f.is_file():
            return np.load(f, mmap_mode="r")
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(f".{torch.randint(1 << 30, ()).item()}.tmp")
        with open(tmp, "wb") as fh:
            np.save(fh, img)
        tmp.replace(f)
    return img


def _target(boxes: np.ndarray, labels: np.ndarray, ignore: np.ndarray) -> dict[str, torch.Tensor]:
    return {"boxes": torch.from_numpy(np.ascontiguousarray(boxes)).float(),
            "labels": torch.from_numpy(labels).long(),
            "ignore": torch.from_numpy(np.ascontiguousarray(ignore)).float()}


class TrainDataset(Dataset):
    """Random native-resolution crops, flips, rot90, stain jitter and mosaic.

    With probability ``rare_p`` the sample is required to contain a non-RBC object: an image that has
    one is used (substituted if needed) and the crop is placed around it.
    """

    def __init__(self, records: list[Record], crop: int = 640, mosaic_p: float = 0.5, rare_p: float = 0.6,
                 min_visible: float = 0.4, hsv: tuple[float, float, float] = (0.015, 0.2, 0.15),
                 seed: int = 0, cache_dir: Path | None = None, rbc_id: int = 0, augment: bool = True):
        self.records, self.crop, self.min_visible = records, crop, min_visible
        self.rare_p, self.hsv, self.seed, self.cache_dir = rare_p, hsv, seed, cache_dir
        self.rbc_id, self.augment = rbc_id, augment
        self.rare_images = [i for i, r in enumerate(records) if (r.labels != rbc_id).any()]
        # shared memory, so set_epoch() reaches persistent workers
        self._epoch, self._mosaic_p = Value("i", 0), Value("d", mosaic_p if augment else 0.0)

    def set_epoch(self, epoch: int, mosaic_p: float) -> None:
        """Reseed the per-sample RNG and set the mosaic probability for this epoch."""
        self._epoch.value, self._mosaic_p.value = epoch, mosaic_p if self.augment else 0.0

    def __len__(self) -> int:
        return len(self.records)

    def _crop(self, idx: int, w: int, h: int, rng: np.random.Generator, rare: bool):
        """w x h window of one image as (pixels, boxes, labels, ignore) in window coordinates."""
        r = self.records[idx]
        mx, my = max(r.width - w, 0), max(r.height - h, 0)
        x0, y0 = int(rng.integers(0, mx + 1)), int(rng.integers(0, my + 1))
        cand = np.flatnonzero(r.labels != self.rbc_id)
        if rare and len(cand):
            cls = rng.choice(np.unique(r.labels[cand]))              # uniform over the classes present
            b = r.boxes[rng.choice(cand[r.labels[cand] == cls])]
            # random window that contains the whole object (its center, if it does not fit)
            def place(lo, hi, size, m):
                a, z = hi - size, lo
                if a > z:
                    a = z = (lo + hi - size) / 2
                a, z = int(np.clip(math.ceil(a), 0, m)), int(np.clip(math.floor(z), 0, m))
                return int(rng.integers(min(a, z), max(a, z) + 1))
            x0, y0 = place(b[0], b[2], w, mx), place(b[1], b[3], h, my)
        img = np.asarray(read_image(r.path, self.cache_dir)[y0:y0 + h, x0:x0 + w])
        ih, iw = img.shape[:2]
        if (ih, iw) != (h, w):
            img = cv2.copyMakeBorder(img, 0, h - ih, 0, w - iw, cv2.BORDER_CONSTANT, value=(PAD_VALUE,) * 3)
        off = np.array([x0, y0, x0, y0], np.float32)
        boxes, vis = clip_boxes(r.boxes - off, 0, 0, iw, ih)
        ignore, ig_vis = clip_boxes(r.ignore - off, 0, 0, iw, ih)
        keep = vis >= self.min_visible
        # any visible part of an ignore region stays ignored
        return img, boxes[keep], r.labels[keep], ignore[ig_vis > 0]

    def _pick_rare(self, rng: np.random.Generator) -> int:
        return int(rng.choice(self.rare_images))

    def _mosaic(self, idx: int, rng: np.random.Generator, rare: bool):
        s = self.crop
        cx, cy = (int(v) for v in rng.integers(s // 4, 3 * s // 4 + 1, 2))
        windows = [(0, 0, cx, cy), (cx, 0, s, cy), (0, cy, cx, s), (cx, cy, s, s)]
        # the object-centred tile is the largest one, so the object usually fits
        main = int(np.argmax([(x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in windows]))
        canvas = np.empty((s, s, 3), np.uint8)
        bs, ls, gs = [], [], []
        for k, (x0, y0, x1, y1) in enumerate(windows):
            i = idx if k == main else int(rng.integers(len(self.records)))
            img, b, lab, g = self._crop(i, x1 - x0, y1 - y0, rng, rare and k == main)
            canvas[y0:y1, x0:x1] = img
            off = np.array([x0, y0, x0, y0], np.float32)
            bs.append(b + off), ls.append(lab), gs.append(g + off)
        return canvas, np.concatenate(bs), np.concatenate(ls), np.concatenate(gs)

    def __getitem__(self, idx: int):
        # sample index is (epoch position, image) when repeat-factor sampling is used
        pos, idx = idx if isinstance(idx, tuple) else (idx, idx)
        rng = np.random.default_rng((self.seed, self._epoch.value, pos))
        rare = bool(self.rare_images) and rng.random() < self.rare_p
        if rare and not (self.records[idx].labels != self.rbc_id).any():
            idx = self._pick_rare(rng)
        if rng.random() < self._mosaic_p.value:
            img, boxes, labels, ignore = self._mosaic(idx, rng, rare)
        else:
            img, boxes, labels, ignore = self._crop(idx, self.crop, self.crop, rng, rare)
        if self.augment:
            img = hsv_jitter(img, rng, self.hsv)
            k, flip = int(rng.integers(4)), rng.random() < 0.5
            n = len(boxes)
            both = np.concatenate([boxes, ignore])
            img, both = rot90(img, both, k)
            if flip:
                img, both = hflip(img, both)
            boxes, ignore = both[:n], both[n:]
        t = torch.from_numpy(np.ascontiguousarray(img).copy()).permute(2, 0, 1)
        return t, _target(boxes, labels, ignore)


class EvalDataset(Dataset):
    """Full images at native resolution; target also carries ``image_id`` and unpadded ``size`` (h, w)."""

    def __init__(self, records: list[Record], cache_dir: Path | None = None):
        self.records, self.cache_dir = records, cache_dir

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        r = self.records[idx]
        t = torch.from_numpy(np.array(read_image(r.path, self.cache_dir))).permute(2, 0, 1)
        return t, {**_target(r.boxes, r.labels, r.ignore), "image_id": r.image_id,
                   "size": (t.shape[1], t.shape[2])}


def collate(batch):
    """Stack images as uint8 B,3,H,W, padding bottom/right to a multiple of 32; targets stay a list."""
    imgs, targets = zip(*batch)
    h = math.ceil(max(i.shape[1] for i in imgs) / 32) * 32
    w = math.ceil(max(i.shape[2] for i in imgs) / 32) * 32
    imgs = [F.pad(i, (0, w - i.shape[2], 0, h - i.shape[1]), value=PAD_VALUE) for i in imgs]
    return torch.stack(imgs), list(targets)


def repeat_factors(records: list[Record], t: float = 0.1) -> np.ndarray:
    """LVIS repeat factor per image: max over its classes of max(1, sqrt(t / image_frequency))."""
    freq = Counter(c for r in records for c in set(r.labels.tolist()))
    rc = {c: max(1.0, math.sqrt(t / (n / len(records)))) for c, n in freq.items()}
    return np.array([max((rc[c] for c in set(r.labels.tolist())), default=1.0) for r in records])


class RepeatFactorSampler(Sampler):
    """Shuffled repeat-factor sampling with stochastic rounding, deterministic per (seed, epoch)."""

    def __init__(self, records: list[Record], t: float = 0.1, seed: int = 0):
        self.rf, self.seed, self.epoch = repeat_factors(records, t), seed, 0

    def set_epoch(self, epoch: int) -> None:
        """Select the epoch whose order ``__iter__`` yields."""
        self.epoch = epoch

    def _indices(self) -> np.ndarray:
        rng = np.random.default_rng((self.seed, self.epoch, 7))
        base = np.floor(self.rf)
        reps = (base + (rng.random(len(self.rf)) < self.rf - base)).astype(int)
        return rng.permutation(np.repeat(np.arange(len(self.rf)), reps))

    def __iter__(self):
        return iter([(p, int(i)) for p, i in enumerate(self._indices())])

    def __len__(self) -> int:
        return len(self._indices())
