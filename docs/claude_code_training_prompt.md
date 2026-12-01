You are working in the `focusnano` repo: FocusNano-Det, a sub-3M-parameter, NMS-free, defocus-aware
object detector for bright-field microscopy on edge devices. The model and a physics-based defocus
simulator already exist and are tested. Your job: write the full training + evaluation pipeline for
the BBBC041 malaria dataset.

## 0. Read first (do not skip)
- `README.md`, `focusnano/models/focusnano.py`, `focusnano/models/blocks.py`, `focusnano/data/defocus.py`
- Run `python tests/test_model.py` and `python tests/test_defocus.py`; all must pass before and after your work.
- Key interfaces you must build on (do not change them without asking me):
  - `FocusNanoDet(FocusNanoConfig.preset("n"|"s"))`, input B,3,H,W with H,W divisible by 32, values in [0,1].
  - Train mode returns `{"o2m": {"cls": [..], "reg": [..]}, "o2o": {...}, "focus_logit": B,1,H/8,W/8, "strides": [8,16,32]}`.
    `cls` per level is B,(num_super+num_classes),h,w: first `num_super` channels are super-class logits,
    then fine-class logits. Combined score = sigmoid(fine) * sigmoid(super[cfg.super_of[fine]]).
    `reg` per level is B,4*(reg_max+1),h,w: DFL bins for (l,t,r,b) distances in stride units.
    Anchor centers are ((x+0.5)*stride, (y+0.5)*stride). See `FocusNanoDet.decode`.
  - `model(x, focus_map=target)` teacher-forces FiLM with a signed map in [-1,1].
  - Eval mode returns NMS-free top-k `(boxes B,K,4 xyxy px, conf B,K, labels B,K)`; `predict_dense` gives all anchors.
  - `model.deploy()` drops the o2m head and merges branches. Only for export, never during training.
  - `DefocusAugment(OpticsConfig(...), mode="physics"|"gaussian", p, z_max_um)(images) -> (images, signed_target)`;
    `focus_loss(focus_logit, target, signed=True)`.

## 1. Data: `tools/prepare_bbbc041.py`, `focusnano/data/dataset.py`
- BBBC041 (P. vivax blood smears) from the Broad Bioimage Benchmark Collection. If you can't download it,
  stop and ask me to place it in `data/raw/BBBC041/`.
- Inspect the real annotation files first (I believe `training.json` / `test.json` with per-object
  `bounding_box` min/max in (r, c) and a `category` string). Verify field names, image sizes and counts
  and print a summary (images per split, boxes per class, box size percentiles in px).
- Convert to COCO JSON (`data/bbbc041/{train,val,test}.json`). Class ids follow
  `FocusNanoConfig.class_names` order: red blood cell, leukocyte, ring, trophozoite, schizont, gametocyte.
  Map `difficult` to an ignore region (`iscrowd=1`), not a class.
- Keep the official test split untouched. Make val = 10% of train, split by image, fixed seed.
- Dataset class:
  - train: random 640x640 crops at native resolution, biased so ≥50% of crops contain a non-RBC object;
    flips + 90° rotations; mild HSV/stain jitter; mosaic with p=0.5, switched off for the last 15 epochs.
    Boxes are clipped to the crop; drop boxes with <40% of their area visible.
  - val/test: full images, padded (not resized) bottom/right to a multiple of 32.
  - Repeat-factor sampling (LVIS, threshold t=0.1) over images, by rarest class present.
- `DefocusAugment` runs on GPU after collation, inside the train step (config: mode, p=0.7, z_max_um=3).
  Pixel size `dx_um`: look for it in the dataset docs; if unknown, expose it in config, default 0.1, and flag it in the README.
- `tools/visualize_dataset.py`: save 16 annotated training samples (with and without defocus aug) to `runs/vis/`.

## 2. Assignment + loss: `focusnano/losses/`
- Task-aligned assigner (TOOD / YOLOv8 TAL). metric = s^alpha * IoU^beta with alpha=0.5, beta=6.0, where
  s = the combined hierarchical score for the GT's fine class. Candidates are anchor centers inside the GT box.
  - one-to-many (o2m head): top-k=10 per GT
  - one-to-one (o2o head): top-k=1, same alpha/beta (YOLOv10 consistent dual assignments)
  - If an anchor is assigned to several GTs, keep the highest IoU.
- Classification: BCE with soft targets (normalized alignment metric × IoU, as in YOLOv8) on BOTH the
  fine-class channel of the GT and the super-class channel of its parent; all other channels target 0.
  Anchors whose center lies in an ignore (`difficult`) box get no classification loss.
  Normalize by the sum of target scores.
- Box: CIoU weighted by target score + DFL (reg_max=7; distances in stride units clamped to reg_max-0.01).
- Weights (YOLOv8 defaults): box 7.5, cls 0.5, dfl 1.5. Total = L(o2m) + L(o2o) + λ_focus * focus_loss, λ_focus=0.5.
- Focus teacher forcing: pass `focus_map` with probability linearly decaying 1→0 over the first 30% of
  training (configurable); always supervise `focus_logit` with `focus_loss`.
- Unit tests `tests/test_assigner.py`: hand-built GTs/anchors → expected positives for k=10 and k=1;
  ignore regions; boxes on level borders; empty images (no GT) produce finite loss.

## 3. Training loop: `train.py` + `configs/*.yaml`
- Config: dataclass + YAML + CLI overrides. Every ablation switch is a config field:
  `model.size, model.use_focus, model.signed_focus, model.use_attn, model.dual_head, aug.defocus_mode (none|gaussian|physics)`.
  Ship configs: `bbbc041_s.yaml`, `bbbc041_n.yaml`, plus one file per ablation in README "Ablations that make the claim".
- Training from scratch: there are no pretrained weights for this backbone. Default 300 epochs, batch 32, 640 crops.
  SGD momentum 0.937, nesterov, lr 0.01, wd 5e-4 (no decay on BN/bias/FiLM/fusion weights), 3 warm-up epochs,
  cosine to 0.01×lr. Make AdamW a config option.
- EMA (decay 0.9999 with YOLO-style ramp), AMP (bf16 if supported, else fp16 with GradScaler), grad clip 10,
  seeded, resumable (model, EMA, optimizer, scaler, epoch, best metric), best checkpoint by val mAP50-95.
- Log losses, lr, focus MAE and val metrics to TensorBoard; W&B / MLflow optional via a flag.
- Auto-detect GPU; `--smoke` runs 2 iterations on 4 images on CPU end-to-end (train → eval → save).

## 4. Evaluation: `eval.py`
- EMA weights, eval mode, full padded images, NMS-free o2o outputs with max_det=500. Report COCO metrics via
  pycocotools: mAP50-95, mAP50, AP_small, per-class AP, plus mean absolute count error per image.
  Ignore regions handled as COCO crowd.
- Also report the o2m head + `torchvision.ops.batched_nms` (IoU 0.6) path, to show what NMS-free costs or gains.
- Also evaluate the deployed (`deploy()`) model and assert its metrics match the training-mode model within 0.1 mAP.

## 5. Defocus benchmark: `tools/benchmark_defocus.py`
- Fixed-seed test variants from the test split: clean; Gaussian at |z| ∈ {0.5,1,2,3} µm; physics at
  z ∈ {−3,−2,−1,−0.5,+0.5,+1,+2,+3} µm (uniform field); physics with random spatial fields (3 seeds).
- Output a CSV and a plot of mAP50-95 vs signed z, one line per checkpoint (pass several checkpoints to compare ablations).
- In the README, warn that evaluating on the same simulator used for training is not sufficient: real defocused images are needed.

## 6. Sanity checks you must run and report
1. Overfit 8 training images for 300 iterations with defocus aug off: train mAP50 should exceed 0.9. If not, debug assignment/loss before anything else.
2. `--smoke` passes on CPU.
3. All tests pass (`tests/test_model.py`, `tests/test_defocus.py`, new tests).
4. Deployed params still < 3M (print for n and s).

## Rules
- Don't change model architecture files except to fix a real bug; if you think one is needed, explain and ask first.
- No NMS in the deployed path. No new runtime dependencies in the model; training-only deps go in `requirements-train.txt`.
- Type hints and docstrings on public functions. Keep modules small: dataset, assigner, loss, engine, eval are separate files.
- Work in this order and give me a short status after each: data summary → assigner/loss tests → overfit result → full eval on a short run (30 epochs, s) → defocus benchmark. Then update the README status table and usage section.
