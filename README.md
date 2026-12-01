# FocusNano-Det

A sub-3M-parameter, defocus-aware object detector for microscopy on edge devices.
Primary dataset: BBBC041 (P. vivax malaria). Secondary: TXL-PBC, UMID.

## Status

| Stage | State |
|---|---|
| Model (backbone, neck, focus module, head, decode) | ✅ built and tested |
| Reparameterization (train branches → single convs) | ✅ verified output-equivalent |
| ONNX export + op audit + CPU benchmark | ✅ |
| Physics-based signed defocus simulator (training-time) + focus loss | ✅ built and tested |
| Data: BBBC041 → COCO, native-resolution crops, mosaic, repeat-factor sampling | ✅ built, tested, data verified |
| Loss: dual assignment (TAL top-10 o2m, top-1 o2o), hierarchical BCE, CIoU + DFL, focus loss | ✅ built and tested |
| Training loop (EMA, AMP, cosine LR, resume), COCO eval, defocus benchmark | ✅ built; CPU smoke test passes |
| Overfit gate (8 images, 300 iterations, mAP50 > 0.9) | ⏳ not run yet: `run_all.py` runs it first |
| 30-epoch run, full eval, defocus benchmark, ablations | ⏳ not run yet (needs a GPU machine) |
| Distillation, INT8 QAT | ⏳ |

## Architecture: proven parts, one new idea

| Component | Proven source | Problem it solves here |
|---|---|---|
| RepConv blocks (multi-branch train → single conv deploy) | MobileOne / RepVGG | Accuracy of a bigger model at the cost of a small one |
| Inverted residual blocks | MobileNetV2 / V4 (UIB) | Efficient feature extraction under 3M params |
| ECA channel attention | ECA-Net | Channel re-weighting for ~3 params per block |
| Ghost modules in the neck | GhostNet / NanoDet-Plus Ghost-PAN | Cheap multi-scale fusion |
| Fast weighted fusion, 3-input nodes | EfficientDet (BiFPN) | Learns how much each scale contributes |
| Self-attention on the stride-32 map only | RT-DETR (AIFI) | Global context (crowded fields, field-wide focus drift) at low cost |
| BN instead of LayerNorm in attention | LeViT | Norms fold into convs → INT8-friendly |
| Depthwise-conv positional encoding | CPVT | Works at any input size, no position tables |
| Anchor-free decoupled head, shared across levels | YOLOX / NanoDet | Few head params |
| DFL box regression | GFL / YOLOv8 | Better box quality for small models |
| Consistent dual assignments, NMS-free inference | YOLOv10 | No NMS latency on device; touching cells are not suppressed |
| **Signed, per-location focus estimator + Focus-FiLM on (\|d\|, d)** | **New** (FiLM is from Perez et al.) | **Features adapt to how far *and in which direction* each region is out of focus** |
| **Physics-based signed defocus simulation** (training only) | **New for detection** (optics: angular-spectrum propagation, Abbe partial coherence, TIE) | **Realistic bright-field defocus: contrast inverts through focus; Gaussian blur cannot do this** |
| **Hierarchical class scoring** | Hierarchical classification | Rare parasite stages separated from abundant uninfected cells |

```
Input (H, W divisible by 32)
 └─ Backbone: RepConv stem → 4 stages of RepIR blocks → C2..C5
 └─ Focus estimator on C3 → dense defocus map (stride 8)
 └─ Ghost-PAN neck: EdgeAttention on the stride-32 lateral → top-down + bottom-up fusion → s8, s16, s32
 └─ Focus-FiLM on each neck output (zero-init = identity at start)
 └─ Heads (shared across levels):
      one-to-many head  (training only, rich supervision)
      one-to-one head   (deployed; features detached like YOLOv10) → top-k, no NMS
```

## Measured numbers (640×640 input, deployed model, no NMS needed)

| Preset | Train params | Deployed params | GMACs | ONNX FP32 | ORT CPU latency* |
|---|---|---|---|---|---|
| `n` | 1.83M | 1.01M | 2.02 | 4.1 MB | ~42 ms |
| `s` | 4.60M | 2.47M | 3.73 | 10.0 MB | ~77 ms |

\*2-thread cloud CPU, ONNX Runtime FP32, untrained weights. Measure on the target device.
Attention adds ~0.08–0.13M params and ~0.1 GMACs. Stride-4 detection (`out_strides=(4,8,16)`)
roughly doubles GMACs; use it only for very small objects.

All exported ops are standard (Conv, Relu, Add, Mul, MatMul, Softmax, Sigmoid, Resize, TopK, …).

Every component has a config switch (`use_focus`, `use_attn`, `dual_head`, `out_strides`, sizes),
so each ablation is a one-line change.

## The novel part: signed, spatially varying defocus

Bright-field defocus has a direction. Above vs below focus, a cell's contrast inverts
(transport-of-intensity equation: dI/dz = −(1/k)∇·(I∇φ), antisymmetric in z). Detection work
models defocus as symmetric blur. FocusNano-Det:

1. **Simulates** it physically during training (`focusnano/data/defocus.py`): thin-object field with
   phase ∝ −ln(I) (single-material assumption, randomised ratio), objective pupil, angular-spectrum
   propagation, partial coherence over condenser angles, and a smooth random defocus field across the
   tile (tilt + cells at different heights). Returns a dense signed target in [−1, 1].
2. **Estimates** a signed defocus map per location (tanh head on C3).
3. **Conditions** the neck features on (|d|, d) with zero-initialised FiLM.

Zero inference cost for (1); ~2.5K params for (2) and ~10K for (3).

Check on a synthetic smear (`tests/test_defocus.py`): correlation between the change above focus and
the change below focus is **−0.92** at ±0.5 µm for the physics model vs **+1.00** for Gaussian blur.
See `docs/defocus_physics_vs_gaussian.png`.

⚠️ The simulator is an approximation (weak-object, single-material phase, scalar optics). Set
`OpticsConfig.dx_um` / NA for the dataset and **validate against real through-focus images** before
relying on it. Do not evaluate only on images made by the same simulator.

### Ablations that make the claim

| Variant | Question |
|---|---|
| no defocus aug | baseline |
| Gaussian aug (`mode="gaussian"`, same fields) | does symmetric blur already solve it? |
| physics aug | does realistic signed defocus help? |
| physics aug + magnitude-only focus (`signed_focus=False`) | does direction matter? |
| physics aug + signed focus, image-level (pooled map) | does per-location matter? |
| physics aug + signed per-location focus (full) | proposed |

Test sets: clean, Gaussian-blurred, physics-blurred, and **real** defocused images (cross-evaluate all).

## Usage

```bash
pip install torch onnx onnxruntime fvcore
python tests/test_model.py                       # budget, reparam equivalence, ONNX parity
python tests/test_defocus.py                     # simulator identity, contrast inversion, train step
python tools/plot_defocus.py                     # physics vs Gaussian figure
python tools/export_onnx.py --size s --imgsz 640 # export + op audit + latency
```

```python
from focusnano.models import FocusNanoDet, FocusNanoConfig
model = FocusNanoDet(FocusNanoConfig.preset("s"))         # train
out = model(images)                                       # dict: o2m, o2o, focus_logit, strides
# training-time augmentation + focus supervision
from focusnano.data.defocus import DefocusAugment, OpticsConfig, focus_loss
aug = DefocusAugment(OpticsConfig(dx_um=0.07), mode="physics", p=0.7, z_max_um=3.0)
images, focus_target = aug(images)                        # on GPU, batched
out = model(images, focus_map=focus_target)               # optional teacher forcing early on
loss_focus = focus_loss(out["focus_logit"], focus_target)

model.eval().deploy()                                     # drop o2m head, merge branches
boxes, conf, labels = model(images)                       # top-300, NMS-free
```

Custom classes / hierarchy:

```python
cfg = FocusNanoConfig.preset("s", class_names=("rbc", "wbc", "platelet"),
                             super_names=("cell",), super_of=(0, 0, 0))
```

## Training and evaluation

On the training machine (Linux, Windows or macOS; Python ≥ 3.10; a CUDA GPU is strongly recommended):

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install torch torchvision                         # pick your CUDA build on pytorch.org
pip install -r requirements-train.txt
python run_all.py
```

`run_all.py` runs, in order, and stops at the first failure: download + COCO conversion → tests → smoke →
**overfit gate** → 30-epoch `s` run → eval on test → defocus benchmark. Logs go to `runs/logs/`.
If it stops, fix the cause and continue with `--from <stage>`; training resumes from its `last.pt`.

```bash
python run_all.py --from train --full                 # 300 epochs
python run_all.py --from train --full --ablations     # the six ablations + one joint benchmark
python run_all.py train.batch=16 train.accum=2        # smaller GPU
python run_all.py data.cache_dir=data/bbbc041/cache   # decoded images on disk (~9 GB): faster loading
```

The steps on their own:

```bash
python tools/download_bbbc041.py                      # 2.26 GB, SHA-256 checked
python tools/prepare_bbbc041.py                       # COCO JSON + data summary
python tools/visualize_dataset.py                     # runs/vis/
python train.py --config configs/bbbc041_s.yaml --smoke
python tools/overfit_check.py
python train.py --config configs/bbbc041_s.yaml train.epochs=30 [--resume runs/.../last.pt]
python eval.py --weights runs/bbbc041_s/best.pt --split test --count-conf auto
python tools/benchmark_defocus.py --weights runs/a/best.pt runs/b/best.pt
python tools/export_onnx.py --size s --weights runs/bbbc041_s/best.pt
tensorboard --logdir runs
```

Every field of `focusnano/engine/config.py` can be set as `section.key=value`.

Ablation configs (`configs/abl_*.yaml`) in the order of the table above: `none`, `gaussian`, `physics` (these
three without the focus module, so they isolate the augmentation), `physics_magnitude`, `physics_pooled`,
`physics_signed`. `physics_pooled` is a FiLM pre-hook in `focusnano/engine/build.py`; no architecture file changed.

### What the BBBC041 audit found

| | train | val | test |
|---|---|---|---|
| images (size) | 1087 (1600×1200 PNG) | 121 (1600×1200 PNG) | 120 (1944×1383 JPG) |
| red blood cell | 69,852 | 7,568 | 5,614 |
| leukocyte | 93 | 10 | **0** |
| ring | 327 | 26 | 169 |
| trophozoite | 1,311 | 162 | 111 |
| schizont | 168 | 11 | **11** |
| gametocyte | 126 | 18 | **12** |
| difficult (ignored) | 393 | 48 | 5 |
| median RBC size (√area) | 107 px | 107 px | **136 px** |

- **The test split is a different camera and scale** (RBCs 1.27× larger, JPG). val measures in-domain accuracy and
  test measures a domain shift; expect a gap, and read both. The spec has no scale augmentation.
- **No leukocytes in test**, and 11–12 schizonts and gametocytes: their test AP is n/a or very noisy.
- **No box is below 32² px**, so `AP_small` is always n/a.
- Images hold up to 223 cells. COCO's default 100-detection cap would hide most of them, so metrics use
  `max_det=500` and differ from a stock `COCOeval.summarize()`.
- `difficult` boxes are expanded to a crowd region of every class at evaluation, since a COCO crowd only excuses
  its own class.

### Before you trust the numbers

- ⚠️ **Pixel size is an estimate.** BBBC041 does not document it. A normal RBC is ~7–8 µm wide, which suggests
  ~0.07 µm/px for train/val and ~0.055 µm/px for test. All configs use `aug.dx_um: 0.07` (chosen instead of the
  spec's fallback of 0.1). This comes from cell size, not a calibration. The benchmark uses the checkpoint's value
  for the test images too unless you pass `--dx-um`; run it with `--dx-um 0.055` as well to see how much it matters.
- ⚠️ **Evaluating on the simulator used for training is not sufficient.** Better scores on physics-blurred test
  images only show that the model learned the simulator. Any claim about defocus robustness needs **real**
  through-focus images.
- The `gaussian` ablation runs without the focus module: symmetric blur carries no sign to learn.
- `loss.scale_by_batch=false` follows the spec. Ultralytics multiplies the loss by the batch size, so its
  `lr 0.01` is effectively larger; if training looks slow, try `true` before changing the lr.

## Files

- `focusnano/models/blocks.py` — RepConv, RepIRBlock, ECA, GhostModule/GhostBlock, WeightedFusion, EdgeAttention, FocusFiLM
- `focusnano/models/focusnano.py` — config + presets, Backbone, GhostPAN, FocusEstimator, SharedHead, FocusNanoDet (dual heads, NMS-free top-k)
- `focusnano/data/defocus.py` — physics-based signed defocus simulator, Gaussian baseline, `DefocusAugment`, `focus_loss`
- `focusnano/data/synthetic.py` — synthetic RBC-like smear for tests
- `tests/test_model.py`, `tests/test_defocus.py` — checks
- `tools/plot_defocus.py` → `docs/defocus_physics_vs_gaussian.png`
- `tools/export_onnx.py` — export, op audit, benchmark
- `focusnano/data/dataset.py`, `transforms.py` — COCO records, training crops / mosaic, eval images, repeat-factor sampler
- `focusnano/losses/` — box geometry, task-aligned assigner, dual-head loss
- `focusnano/engine/` — config, model building + checkpoints, optimizer / LR / EMA, loggers, trainer
- `focusnano/evaluation/` — inference paths, COCO metrics + count error
- `train.py`, `eval.py`, `run_all.py`, `configs/*.yaml` — entry points
- `tools/download_bbbc041.py`, `prepare_bbbc041.py`, `visualize_dataset.py`, `overfit_check.py`, `benchmark_defocus.py`
- `tests/test_assigner.py`, `test_dataset.py`, `test_pipeline.py` — pipeline checks
