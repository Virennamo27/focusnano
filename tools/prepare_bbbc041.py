"""Convert BBBC041 (P. vivax blood smears) to COCO JSON and print a data summary.

    python tools/prepare_bbbc041.py [--raw data/raw/BBBC041/malaria] [--out data/bbbc041]

`difficult` objects become ignore regions: iscrowd=1, category_id=-1 (they belong to no class; the
evaluator expands them to every class).  The official test split is converted untouched.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from focusnano.models import FocusNanoConfig  # noqa: E402

CLASSES = FocusNanoConfig().class_names


def convert(records: list[dict], img_root: Path) -> dict:
    """BBBC041 records -> COCO dict. Raises on any unexpected field, class or box."""
    images, anns = [], []
    for i, rec in enumerate(records):
        shape, rel = rec["image"]["shape"], rec["image"]["pathname"].lstrip("/")
        if not (img_root / rel).is_file():
            raise FileNotFoundError(img_root / rel)
        images.append({"id": i, "file_name": rel, "width": shape["c"], "height": shape["r"]})
        for obj in rec["objects"]:
            lo, hi = obj["bounding_box"]["minimum"], obj["bounding_box"]["maximum"]
            w, h = hi["c"] - lo["c"], hi["r"] - lo["r"]
            if w <= 0 or h <= 0 or lo["r"] < 0 or lo["c"] < 0 or hi["r"] > shape["r"] or hi["c"] > shape["c"]:
                raise ValueError(f"bad box in {rel}: {obj}")
            difficult = obj["category"] == "difficult"
            anns.append({"id": len(anns) + 1, "image_id": i,
                         "category_id": -1 if difficult else CLASSES.index(obj["category"]),
                         "bbox": [lo["c"], lo["r"], w, h], "area": w * h, "iscrowd": int(difficult)})
    return {"images": images, "annotations": anns,
            "categories": [{"id": k, "name": n} for k, n in enumerate(CLASSES)]}


def summarize(name: str, coco: dict) -> None:
    """Print image sizes, boxes per class and box size percentiles."""
    names = {**dict(enumerate(CLASSES)), -1: "difficult (ignore)"}
    sizes = Counter((i["width"], i["height"]) for i in coco["images"])
    per_img = Counter(a["image_id"] for a in coco["annotations"])
    print(f"\n[{name}] {len(coco['images'])} images {dict(sizes)}; {len(coco['annotations'])} boxes, "
          f"max {max(per_img.values())}/image")
    for k, n in names.items():
        a = [x for x in coco["annotations"] if x["category_id"] == k]
        size = np.sqrt([x["area"] for x in a])
        pct = " / ".join(f"{p:.0f}" for p in np.percentile(size, [5, 25, 50, 75, 95])) if len(a) else "-"
        n_img = len({x["image_id"] for x in a})
        print(f"  {n:20s} {len(a):6d} boxes in {n_img:5d} images   sqrt(area) px p5/25/50/75/95: {pct}")
    print(f"  boxes < 32^2 px (COCO small): {sum(x['area'] < 32 ** 2 for x in coco['annotations'])}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=ROOT / "data/raw/BBBC041/malaria")
    ap.add_argument("--out", type=Path, default=ROOT / "data/bbbc041")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-frac", type=float, default=0.1)
    args = ap.parse_args()
    if not (args.raw / "training.json").is_file():
        sys.exit(f"{args.raw}/training.json not found: download and unzip "
                 "https://data.broadinstitute.org/bbbc/BBBC041/malaria.zip there first")
    train = json.loads((args.raw / "training.json").read_text())
    test = json.loads((args.raw / "test.json").read_text())
    order = sorted(range(len(train)), key=lambda i: train[i]["image"]["pathname"])
    random.Random(args.seed).shuffle(order)
    n_val = round(args.val_frac * len(train))
    splits = {"train": [train[i] for i in sorted(order[n_val:])],
              "val": [train[i] for i in sorted(order[:n_val])], "test": test}
    args.out.mkdir(parents=True, exist_ok=True)
    for name, recs in splits.items():
        coco = convert(recs, args.raw)
        coco["info"] = {"image_root": os.path.relpath(args.raw.resolve(), args.out.resolve())}
        (args.out / f"{name}.json").write_text(json.dumps(coco))
        summarize(name, coco)


if __name__ == "__main__":
    main()
