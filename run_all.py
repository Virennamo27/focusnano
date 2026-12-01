"""Run every milestone in order, stopping at the first failure. Output goes to runs/logs/ as well.

    python run_all.py                      # checks -> overfit gate -> 30-epoch s run -> eval -> benchmark
    python run_all.py --full               # the same with 300 epochs
    python run_all.py --ablations --full   # every configs/abl_*.yaml, then one joint benchmark
    python run_all.py --from overfit       # continue from a stage
    python run_all.py train.batch=16 data.workers=4        # overrides for the training stages

A training stage resumes by itself from its last.pt.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STAGES = ["data", "tests", "smoke", "overfit", "train", "eval", "benchmark"]


def run(name: str, *cmd: str) -> None:
    """Run ``python cmd...``, tee to runs/logs/<name>.log, exit on failure."""
    log = ROOT / "runs/logs" / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"\n=== {name}: python {' '.join(cmd)}", flush=True)
    with open(log, "a", encoding="utf-8") as f:
        p = subprocess.Popen([sys.executable, *cmd], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True, encoding="utf-8", errors="replace")
        for line in p.stdout:
            print(line, end="", flush=True)
            f.write(line)
    if p.wait():
        sys.exit(f"\nSTOPPED: stage '{name}' failed (exit {p.returncode}), see {log}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="start", default="data", choices=STAGES)
    ap.add_argument("--only", default=None, choices=STAGES)
    ap.add_argument("--full", action="store_true", help="300 epochs instead of 30")
    ap.add_argument("--ablations", action="store_true", help="all configs/abl_*.yaml instead of bbbc041_s")
    ap.add_argument("overrides", nargs="*", help="section.key=value for training")
    a = ap.parse_args()
    if any(o.startswith(("train.out=", "train.epochs=")) for o in a.overrides):
        ap.error("run_all.py sets train.out and train.epochs itself")
    todo = [a.only] if a.only else STAGES[STAGES.index(a.start):]
    epochs = 300 if a.full else 30
    names = sorted(p.stem for p in (ROOT / "configs").glob("abl_*.yaml")) if a.ablations else ["bbbc041_s"]
    runs = {n: f"runs/{n}_{epochs}e" for n in names}
    if "data" in todo:
        run("download", "tools/download_bbbc041.py")
        run("prepare", "tools/prepare_bbbc041.py")
        run("visualize", "tools/visualize_dataset.py")
    if "tests" in todo:
        for t in sorted((ROOT / "tests").glob("test_*.py")):
            run(t.stem, f"tests/{t.name}")
    if "smoke" in todo:
        run("smoke", "train.py", "--config", "configs/bbbc041_s.yaml", "--smoke")
    if "overfit" in todo:
        dev = [o for o in a.overrides if o.startswith(("train.device=", "train.amp="))]
        run("overfit", "tools/overfit_check.py", *dev)
    if "train" in todo:
        for n, out in runs.items():
            last = ROOT / out / "last.pt"
            run(f"train_{Path(out).name}", "train.py", "--config", f"configs/{n}.yaml",
                *(["--resume", str(last)] if last.exists() else []),
                f"train.epochs={epochs}", f"train.out={out}", *a.overrides)
    dev = [x for o in a.overrides if o.startswith("train.device=") for x in ("--device", o.split("=", 1)[1])]
    if "eval" in todo:
        for out in runs.values():
            run(f"eval_{Path(out).name}", "eval.py", "--weights", f"{out}/best.pt", "--split", "test",
                "--count-conf", "auto", *dev)
    if "benchmark" in todo:
        name = f"defocus_{'ablations' if a.ablations else 'bbbc041_s'}_{epochs}e"
        run(name, "tools/benchmark_defocus.py", "--weights", *[f"{o}/best.pt" for o in runs.values()],
            "--out", f"runs/{name}", *dev)
    print("\nALL REQUESTED STAGES PASSED")


if __name__ == "__main__":
    main()
