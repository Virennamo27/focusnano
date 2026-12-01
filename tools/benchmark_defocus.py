"""Defocus robustness on fixed-seed variants of the test split, for one or more checkpoints.

    python tools/benchmark_defocus.py --weights runs/bbbc041_s/best.pt runs/abl_none/best.pt ...

Variants: clean; Gaussian |z| in {0.5,1,2,3} um; physics uniform z in {-3..+3} um; physics with random
spatial fields (3 seeds). Writes defocus.csv and defocus.png. These images come from the same simulator
used in training, so this is NOT evidence of robustness to real defocus.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from focusnano.data.dataset import EvalDataset, collate, load_records  # noqa: E402
from focusnano.data.defocus import DefocusAugment, OpticsConfig, gaussian_stack, propagate_stack  # noqa: E402
from focusnano.engine.build import load_checkpoint_model, pick_device  # noqa: E402
from focusnano.engine.trainer import resolve  # noqa: E402
from focusnano.evaluation.metrics import evaluate_detections  # noqa: E402
from focusnano.evaluation.predict import run_inference  # noqa: E402

GAUSS_Z = (0.5, 1.0, 2.0, 3.0)
PHYS_Z = (-3.0, -2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 3.0)
SEEDS = (0, 1, 2)
# fixed slot order, light surface; every line also gets its own marker and a legend entry
COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
MARKERS = "osD^vPX*"


def build_variants(optics: OpticsConfig, phase_ratio: float, z_max: float) -> list[tuple[str, float, int, object]]:
    """(kind, signed z or NaN, seed, transform). Every transform is deterministic per image."""
    def gauss(z):
        return lambda x, _: gaussian_stack(x, [z])[:, 0]

    def phys(z):
        return lambda x, _: propagate_stack(x, [z], optics, phase_ratio)[:, 0]

    def random_field(seed):
        aug = DefocusAugment(optics, "physics", p=1.0, z_max_um=z_max)
        return lambda x, i: aug(x, generator=torch.Generator().manual_seed(1_000_003 * (seed + 1) + i))[0]
    return ([("clean", 0.0, 0, None)] + [("gaussian", z, 0, gauss(z)) for z in GAUSS_Z]
            + [("physics", z, 0, phys(z)) for z in PHYS_Z]
            + [("physics_random", math.nan, s, random_field(s)) for s in SEEDS])


def plot(rows: list[dict], labels: list[str], path: Path) -> None:
    """mAP50-95 vs signed z, one line per checkpoint (the CSV is the table view)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.8), facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    for k, lab in enumerate(labels):
        pts = sorted((r["z_um"], 100 * r["mAP50-95"]) for r in rows
                     if r["checkpoint"] == lab and r["kind"] in ("clean", "physics"))
        ax.plot(*zip(*pts), color=COLORS[k], marker=MARKERS[k], ms=8, lw=2, mec="#fcfcfb", mew=1.5, label=lab)
        if len(labels) <= 4:
            ax.annotate(lab, pts[-1], xytext=(8, 0), textcoords="offset points", va="center",
                        fontsize=9, color="#52514e")
    ax.set(xlabel="Signed defocus z (µm)", ylabel="mAP50-95 (%)")
    ax.set_title("Test mAP under simulated physics defocus" + (f": {labels[0]}" if len(labels) == 1 else ""),
                 loc="left", fontsize=12)
    ax.set_xticks(sorted((0.0, *PHYS_Z)), [f"{z:+g}" if z else "0" for z in sorted((0.0, *PHYS_Z))])
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color="#e4e3df", lw=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0, colors="#52514e")
    if len(labels) > 1:
        ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.16),
                  ncols=min(len(labels), 3))
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", nargs="+", required=True, type=Path)
    ap.add_argument("--labels", nargs="+", default=None, help="one per checkpoint (default: run folder name)")
    ap.add_argument("--dx-um", type=float, default=None, help="pixel size of the test images "
                    "(default: the aug.dx_um of the first checkpoint; must be equal for all)")
    ap.add_argument("--phase-ratio", type=float, default=1.5, help="uniform-field physics variants")
    ap.add_argument("--z-max", type=float, default=3.0, help="random-field physics variants")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit", type=int, default=0, help="only the first N images (debugging)")
    ap.add_argument("--out", type=Path, default=ROOT / "runs/defocus_benchmark")
    a = ap.parse_args()
    if len(a.weights) > len(COLORS):
        ap.error(f"at most {len(COLORS)} checkpoints per plot")
    labels = a.labels or [w.resolve().parent.name for w in a.weights]
    if len(labels) != len(a.weights) or len(set(labels)) != len(labels):
        ap.error("need one unique label per checkpoint (use --labels)")

    device, rows = pick_device(a.device), []
    loaded = [load_checkpoint_model(w) for w in a.weights]
    dx = a.dx_um or loaded[0][1].aug.dx_um
    # one fixed test set for every checkpoint, whatever each was trained with
    variants = build_variants(OpticsConfig(dx_um=dx), a.phase_ratio, a.z_max)
    print(f"device {device}, dx_um {dx}, {len(variants)} variants x {len(labels)} checkpoints")
    for lab, (model, cfg, _) in zip(labels, loaded):
        model.to(device)
        recs = load_records(resolve(cfg.data.test))[:a.limit or None]
        loader = DataLoader(EvalDataset(recs), a.batch, num_workers=a.workers, collate_fn=collate)
        for kind, z, seed, tf in variants:
            dets = run_inference(model, loader, device, "o2o", cfg.train.eval_conf, cfg.model.max_det, tf)
            m = evaluate_detections(recs, dets, model.cfg.class_names, cfg.model.max_det, cfg.train.count_conf)
            rows.append({"checkpoint": lab, "kind": kind, "z_um": z, "seed": seed, "dx_um": dx, **m})
            print(f"{lab:24s} {kind:15s} z {z:+.1f} seed {seed}  mAP50-95 {m['mAP50-95']:.4f}", flush=True)
        model.cpu()
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "defocus.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows({k: "" if isinstance(v, float) and math.isnan(v) else v for k, v in r.items()} for r in rows)
    plot(rows, labels, a.out / "defocus.png")
    print(f"saved {a.out / 'defocus.csv'} and {a.out / 'defocus.png'}")


if __name__ == "__main__":
    main()
