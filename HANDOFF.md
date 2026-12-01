# HANDOFF: FocusNano-Det on the training device

Written 2026-12-01 for a new Claude chat on the training device. The previous chat built the pipeline on a
MacBook (Apple M2, 8 GB). **No real training has been run, and nothing has been tested on CUDA.**

Read in this order: this file → `docs/claude_code_training_prompt.md` (the spec) → `README.md` (usage, data audit).

---

## 1. Rules from the user

- **Ask before changing any model architecture file** (`focusnano/models/*.py`). If one needs a real bug fix,
  explain it and wait for a yes.
- Do not change these interfaces without asking: `FocusNanoDet`, `DefocusAugment`, `focus_loss`.
- `python tests/test_model.py` and `python tests/test_defocus.py` must pass before and after any work.
- Work through the milestones **in order** and give a **short status after each**.
- No NMS in the deployed path. No new runtime dependencies in the model (training-only ones go in
  `requirements-train.txt`). Type hints and docstrings on public functions; keep modules small.
- The official test split stays untouched. Never tune on it.
- Commit or push only when the user asks. Repo: `github.com/Virennamo27/focusnano` (private).

**Decided by the user:** `aug.dx_um = 0.07` in every config, instead of the spec's fallback of 0.1.

## 2. What this project is

A sub-3M-parameter, NMS-free, defocus-aware detector for BBBC041 (P. vivax malaria blood smears, 6 classes).
The research claim: *signed, per-location* defocus estimation, trained with physics-based simulated defocus,
beats symmetric-blur augmentation. Section 8 lists the six ablations that test it.

## 3. State

| Milestone | State |
|---|---|
| Data download, COCO conversion, audit | Done on the laptop. **Must be redone here** (`data/` is not in the repo or bundle; `run_all.py` does it) |
| Dataset, assigner, loss, training loop, eval, benchmark, configs | Written |
| Tests | 33/33 passed on the laptop: model 5, defocus 3, assigner 11, dataset 4, pipeline 10 |
| `--smoke` on CPU | Passed (2 iterations, 4 images, train → eval → save → reload) |
| `eval.py` | Ran on the smoke checkpoint, 2 test images. All mAPs were 0, so its **deploy-parity check proved nothing yet** |
| Deployed parameters | n 1,013,385; s 2,466,086 (limit 3M) |
| **Overfit gate** (8 images, 300 iterations, s) | **NOT RUN** |
| **30-epoch s run** | **NOT RUN** |
| **Full eval on test** | **NOT RUN** |
| **Defocus benchmark end to end** | **NOT RUN** (the 16 variants are verified deterministic; the plot was checked with invented numbers) |
| **Ablations, 300-epoch run** | **NOT RUN** |
| **CUDA, AMP (bf16 / fp16), GradScaler, W&B, MLflow, Windows, Linux** | **NEVER EXECUTED** |

The only learning evidence so far: a reduced overfit check (size n, 4 crops at 320 px, CPU, spec SGD settings) went
from total loss 68.0 to 3.4 by iteration 176. It was stopped before any mAP was computed. It suggests that
assignment and loss work. It does **not** count as passing the gate.

## 4. Set up and run

Python ≥ 3.10. The laptop used Python 3.11, torch 2.7.1, torchvision 0.22.1, numpy 1.26.4, opencv 4.11.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch torchvision                          # choose the CUDA build on pytorch.org
pip install -r requirements-train.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python run_all.py
```

Before starting, confirm that line prints `True`. With no CUDA, the code silently falls back to MPS or CPU, which is
far too slow (the M2 managed about 4 img/s).

`run_all.py` stops at the first failure. Stages: `data → tests → smoke → overfit → train → eval → benchmark`.
Continue with `--from <stage>`, or run one with `--only <stage>`. Logs: `runs/logs/`. Training resumes by itself
from `last.pt`.

## 5. Remaining milestones, and how to judge each

1. **Tests + smoke here.** First real check of this OS and these package versions.
2. **Overfit gate.** Pass: o2o train mAP50 > 0.9. **If it fails, do not start the 30-epoch run.** See section 6.
3. **30-epoch s run** → `runs/bbbc041_s_30e/`. Watch for: falling losses, `focus_mae` falling below its starting
   value, val mAP rising, no non-finite loss (the trainer raises on one). About 34 iterations per epoch at batch 32.
4. **Full eval on test.** Report: mAP50-95, mAP50, per-class AP, count MAE, o2o vs o2m + NMS, and deploy parity
   (must be ≤ 0.1 mAP points; `eval.py` exits with an error otherwise).
5. **Defocus benchmark**, then again at the estimated test pixel size:
   ```bash
   python tools/benchmark_defocus.py --weights runs/bbbc041_s_30e/best.pt --out runs/defocus_dx07
   python tools/benchmark_defocus.py --weights runs/bbbc041_s_30e/best.pt --dx-um 0.055 --out runs/defocus_dx055
   ```
6. **Report deployed parameters** for n and s, rerun all tests, and **update the README status table** with real results.
7. With the user's go-ahead: `python run_all.py --from train --full`, then `--full --ablations`.

## 6. If something fails

**Overfit gate** (`runs/logs/overfit.log` prints o2o and o2m + NMS separately):

| Symptom | Likely meaning |
|---|---|
| o2m high, o2o low | o2o learns more slowly by design (top-1, detached features). Try more iterations before suspecting a bug |
| both low, losses still falling | under-training, not a bug. Try `loss.scale_by_batch=true` first |
| both low, losses flat | suspect assignment or loss; start from `tests/test_assigner.py` |
| non-finite loss under AMP only | rerun with `train.amp=false` to isolate it |

`loss.scale_by_batch` is `false` because the spec's total has no batch factor. Ultralytics multiplies the loss by
batch size, so the same lr 0.01 is effectively much larger there. If you turn it on, tell the user: it departs from
the spec, and it must be the same for every ablation.

`run_all.py` forwards only `train.device` and `train.amp` to the gate. For anything else, run it directly:

```bash
python tools/overfit_check.py loss.scale_by_batch=true
python tools/overfit_check.py --iters 600
python tools/overfit_check.py --micro-batch 4          # out of memory
```

**Out of memory**
- Training: `train.batch=16 train.accum=2`. BatchNorm then sees 16 images, so use the same setting for all ablations.
  Lowering `aug.chunk` (default 8) also caps the simulator's memory.
- Eval / benchmark: batch is 4 full images (test pads to 1408×1952). `run_all.py` cannot change it, so run
  `eval.py` or `tools/benchmark_defocus.py` directly with `--batch 1`.

**Data loading is the bottleneck** (low GPU use): set `data.cache_dir=data/bbbc041/cache` (about 7 GB on disk) and
`data.workers`.

**Resume refuses to load:** `model` and `loss` config sections must match the checkpoint. Use a new output folder.

## 7. Facts about the data

| | train | val | test |
|---|---|---|---|
| images | 1087, 1600×1200 PNG | 121, 1600×1200 PNG | 120, **1944×1383 JPG** |
| red blood cell | 69,852 | 7,568 | 5,614 |
| leukocyte | 93 | 10 | **0** |
| ring | 327 | 26 | 169 |
| trophozoite | 1,311 | 162 | 111 |
| schizont | 168 | 11 | **11** |
| gametocyte | 126 | 18 | **12** |
| difficult (ignored) | 393 | 48 | 5 |
| median RBC √area | 107 px | 107 px | **136 px** |

Audit: every MD5 and image shape matched; no degenerate, out-of-bounds or duplicate boxes; no pixel-identical images
within or across the official splits; no unlisted files.

- **Test is a domain shift** (different camera, 1.27× larger cells, JPG). A lower test score is expected and is not by
  itself a bug. The spec has no scale augmentation; suggest it to the user rather than adding it.
- **Val may be optimistic.** It is split by image, as the spec says. BBBC041 gives no slide or patient ids, so
  images of one slide can be in both train and val.
- Leukocyte test AP is n/a; schizont and gametocyte test AP rest on 11–12 boxes. Do not read much into small changes.
- mAP averages only the classes present: 6 on val, 5 on test. The two are not directly comparable.
- No box is under 32² px, so `AP_small` is always n/a.
- Up to 223 cells per image, so metrics use `max_det=500`, not COCO's default 100.
- License: CC BY-NC-SA 3.0 (non-commercial).

## 8. Design choices to know

- **The spec wins over the README's original text.** The README once said QFL + GIoU; the spec says BCE + CIoU,
  which is what is implemented.
- **Ablations** (`configs/abl_*.yaml`): `none`, `gaussian` and `physics` run **without** the focus module, to isolate the
  augmentation. Then `physics_magnitude`, `physics_pooled`, `physics_signed` (the proposed method, same as
  `bbbc041_s`). This reading of the README table was the previous chat's choice, so flag it if results are written up.
- **`model.pooled_focus`** is a FiLM pre-hook in `focusnano/engine/build.py`, because the model has no such switch.
- **`difficult` boxes:** `iscrowd=1, category_id=-1` in the JSON, expanded to a crowd of every class at evaluation.
  In training, anchors centred in one get no classification loss, positives included (as the spec says).
- **Crops:** `rare_p=0.6`; measured 77% of crops contain a non-RBC object (the spec asks for ≥ 50%).
- **Repeat-factor sampling barely acts:** 1092 samples per epoch against 1087 images, because at t=0.1 only
  leukocytes are rare enough.
- **Teacher forcing** is drawn once per batch. For `signed_focus=false` the map is passed as its absolute value.
- **Simulator** runs in fp32, outside autocast. `aug.chunk` means the condenser NA is drawn per 8 images.
- **EMA ramp:** decay only reaches about 0.40 after 30 epochs, so EMA ≈ live weights in the short run.
- **Checkpoints:** `model` = EMA weights, `train_model` = live weights.
- **Count threshold:** `--count-conf auto` is tuned on val and applied to test.
- **`deployed_copy()` fuses on CPU**, because `ConvBNAct.reparameterize()` creates its conv there. Calling `.deploy()`
  directly on a CUDA model would leave layers on the wrong device. This is in an architecture file: ask before fixing.

## 9. Known traps

- **`tools/export_onnx.py` only suits `bbbc041_s`, `bbbc041_n` and `abl_physics_signed`.** It rebuilds the model with
  default switches. It refuses `none`, `gaussian`, `physics` and `physics_magnitude` checkpoints, but it loads
  `physics_pooled` **without its hook and exports a wrong model with no error**. It also uses `max_det=300`
  rather than 500.
- **`OpticsConfig()` still defaults to `dx_um=0.1`** (interface left untouched). All pipeline code passes the value
  explicitly; only a bare `OpticsConfig()` is affected.
- **0.07 µm/px is an estimate** from red blood cell size, not a calibration. Test images are probably about 0.055.
- **Evaluating on the training simulator is not sufficient evidence.** Good physics-defocus scores may only show that
  the model learned the simulator. A robustness claim needs **real** through-focus images. Say so with any result.
- **Compare ablations fairly:** same batch, accum, lr, epochs, loss scaling and `dx_um`, and one joint benchmark call.
  One seed per variant is not enough to claim small differences.
- `tests/test_pipeline.py` takes about 25 s. If the machine sleeps, runs look hung: keep it awake.

## 10. Check that protected files are unchanged

In a clone: `git diff 15aa435 -- focusnano/models focusnano/data/defocus.py tests/test_model.py tests/test_defocus.py`
must print nothing. Otherwise compare the start of each SHA-256 (line-ending conversion on Windows changes these):

| File | SHA-256 starts with |
|---|---|
| `focusnano/models/__init__.py` | `543201cabbf76c7e` |
| `focusnano/models/blocks.py` | `5ae60d2831585dd0` |
| `focusnano/models/focusnano.py` | `3c04bb02549c20f3` |
| `focusnano/data/defocus.py` | `261727994eaef8c7` |
| `tests/test_defocus.py` | `4c922e9a49130800` |
| `tests/test_model.py` | `7fac1e3bfa15094b` |

## 11. Results log (fill in here)

Record the machine (GPU, VRAM, OS, torch version) and, for each run, the exact command, commit and overrides.

| Date | Run | Overrides | val mAP50-95 | test mAP50-95 | test mAP50 | Notes |
|---|---|---|---|---|---|---|
| | overfit gate | | – | – | – | o2o train mAP50: |
| | bbbc041_s, 30 epochs | | | | | |
