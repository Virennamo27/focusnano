"""Checks for config, optimizer groups, schedules, metrics, ablation switches and checkpoints.

Run:  python -m pytest tests -q      (or)      python tests/test_pipeline.py
"""
import copy
import glob
import math
import os
import random
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from focusnano.data.dataset import Record  # noqa: E402
from focusnano.engine.build import build_model, deployed_copy  # noqa: E402
from focusnano.engine.config import Config, load_config  # noqa: E402
from focusnano.engine.optim import ModelEMA, build_optimizer, lr_at, teacher_prob  # noqa: E402
from focusnano.evaluation.metrics import coco_metrics, count_errors  # noqa: E402
from focusnano.evaluation.predict import predict_batch  # noqa: E402
from focusnano.losses import DetectionLoss  # noqa: E402
from focusnano.models import FocusNanoConfig  # noqa: E402

NAMES = FocusNanoConfig().class_names


def _raises(fn, exc):
    try:
        fn()
    except exc:
        return True
    return False


def test_config():
    cfg = load_config(f"{ROOT}/configs/bbbc041_n.yaml", ["train.lr=5e-4", "model.use_attn=false", "train.batch=8"])
    assert cfg.model.size == "n" and cfg.train.lr == 5e-4 and cfg.model.use_attn is False and cfg.train.batch == 8
    assert _raises(lambda: load_config(None, ["train.nope=1"]), KeyError)
    assert _raises(lambda: load_config(None, ["aug.defocus_mode=disk"]), ValueError)
    paths = glob.glob(f"{ROOT}/configs/*.yaml")
    assert len(paths) == 8 and len({load_config(p).train.out for p in paths}) == 8


def test_every_config_trains_a_step():
    for p in sorted(glob.glob(f"{ROOT}/configs/*.yaml")) + ["single_head", "no_attn"]:
        ov = {"single_head": ["model.dual_head=false"], "no_attn": ["model.use_attn=false"]}.get(p, [])
        cfg = load_config(None if ov else p, [*ov, "model.size=n"])
        m = build_model(cfg).train()
        z = torch.rand(2, 1, 64, 64) * 2 - 1
        t = [{"boxes": torch.tensor([[5., 5., 50., 50.]]), "labels": torch.tensor([3]),
              "ignore": torch.zeros(0, 4)}] * 2
        out = m(torch.rand(2, 3, 64, 64), focus_map=z if cfg.model.use_focus else None)
        loss, logs = DetectionLoss(m.cfg)(out, t, z)
        loss.backward()
        assert torch.isfinite(loss) and ("focus_mae" in logs) == cfg.model.use_focus
        if not ov:
            m.eval()
            x = torch.rand(1, 3, 64, 64)
            with torch.no_grad():
                a, b = m(x), deployed_copy(m, "cpu")(x)
            assert torch.allclose(a[1], b[1], atol=1e-4), p


def test_pooled_focus_is_image_level():
    m = build_model(load_config(None, ["model.pooled_focus=true", "model.size=n"])).eval()
    torch.nn.init.normal_(m.film[0].net[-1].weight, std=0.1)
    d = torch.rand(1, 1, 8, 8) * 2 - 1
    flat = torch.full_like(d, d.mean().item())
    x = torch.rand(1, m.cfg.neck_ch, 8, 8)
    for film in (m.film[0], copy.deepcopy(m).film[0]):               # hook must survive the EMA deepcopy
        ya, yb = (film(x, torch.cat([v.abs(), v], 1)) for v in (d, flat))
        assert torch.allclose(ya, yb, atol=1e-5) and not torch.allclose(ya, x)


def test_optimizer_groups():
    m = build_model(Config())
    opt = build_optimizer(m, Config().train)
    nd = {id(p) for p in opt.param_groups[1]["params"]}
    for n, p in m.named_parameters():
        special = n.startswith("film.") or n.endswith("bias") or ".bn." in n or "fuse" in n
        assert not special or id(p) in nd, n
    assert sum(len(g["params"]) for g in opt.param_groups) == len(list(m.parameters()))


def test_schedules_and_ema():
    t = Config().train
    assert lr_at(0, t) < 1e-4 and abs(lr_at(3, t) - t.lr) < 1e-9 and abs(lr_at(300, t) - 1e-4) < 1e-9
    assert teacher_prob(0, t) == 1 and abs(teacher_prob(45, t) - 0.5) < 1e-9 and teacher_prob(90, t) == 0
    m = torch.nn.Linear(2, 2)
    e = ModelEMA(m)
    with torch.no_grad():
        m.weight.add_(1.0)
    e.update(m)
    d = 0.9999 * (1 - math.exp(-1 / 2000))
    assert torch.allclose(m.weight - e.model.weight, torch.full((2, 2), d), atol=1e-5)


def _rec(boxes, labels, ignore=()):
    return Record(0, Path(), 2000, 2000, np.array(boxes, np.float32).reshape(-1, 4), np.array(labels, np.int64),
                  np.array(ignore, np.float32).reshape(-1, 4))


def test_metrics_perfect_and_empty():
    r = _rec([[10, 10, 110, 110], [200, 200, 300, 320]], [0, 2])
    m = coco_metrics([r], {0: (r.boxes, np.array([.9, .8]), r.labels)}, NAMES)
    assert m["mAP50-95"] > 0.999 and math.isnan(m["AP_small"]) and math.isnan(m["AP/leukocyte"])
    none = (np.zeros((0, 4)), np.zeros(0), np.zeros(0, int))
    assert coco_metrics([r], {0: none}, NAMES)["mAP50"] == 0
    assert _raises(lambda: coco_metrics([r], {}, NAMES), ValueError)


def test_metrics_more_than_100_objects():
    xy = np.stack(np.meshgrid(np.arange(15), np.arange(15)), -1).reshape(-1, 2) * 120.0
    r = _rec(np.concatenate([xy, xy + 100], 1), np.zeros(225))
    m = coco_metrics([r], {0: (r.boxes, np.linspace(.9, .5, 225), r.labels)}, NAMES)
    assert m["mAP50"] > 0.999, "default COCO maxDets=100 would cap this near 0.44"


def test_ignore_region_excuses_any_class():
    gt = [[10, 10, 110, 110]]
    det_b = np.array([[500, 500, 600, 600], [10, 10, 110, 110]], np.float32)   # the FP scores highest
    for cls in (0, 4):
        dets = {0: (det_b, np.array([.99, .5]), np.array([cls, cls]))}
        bad = coco_metrics([_rec(gt, [cls])], dets, NAMES)["mAP50"]
        ok = coco_metrics([_rec(gt, [cls], [[495, 495, 605, 605]])], dets, NAMES)["mAP50"]
        assert bad < 0.6 and ok > 0.999
        assert count_errors([_rec(gt, [cls])], dets, NAMES)["count_mae"] == 1
        assert count_errors([_rec(gt, [cls], [[495, 495, 605, 605]])], dets, NAMES)["count_mae"] == 0


def test_nms_paths():
    m = build_model(load_config(None, ["model.size=n"])).eval()
    x = torch.rand(1, 3, 128, 128)
    with torch.no_grad():
        for h in ("o2o", "o2m_nms"):
            b, c, l = predict_batch(m, x, h, 0.0, 500)[0]
            assert len(b) == len(c) == len(l) <= 500 and (c[:-1] >= c[1:]).all()
        assert _raises(lambda: predict_batch(deployed_copy(m, "cpu"), x, "o2m_nms", 0., 500), ValueError)


def test_resume_is_exact():
    """2 epochs straight == 1 epoch + save + resume + 1 epoch (synthetic images, every RNG involved)."""
    import cv2
    import json
    from focusnano.engine.trainer import Trainer
    d = Path(tempfile.mkdtemp())
    rng = np.random.default_rng(0)
    images, anns = [], []
    for i in range(4):
        cv2.imwrite(str(d / f"{i}.png"), rng.integers(0, 255, (160, 160, 3), dtype=np.uint8))
        images.append({"id": i, "file_name": f"{i}.png", "width": 160, "height": 160})
        anns.append({"id": i + 1, "image_id": i, "category_id": i % 3, "bbox": [20, 20, 80, 80], "area": 6400,
                     "iscrowd": 0})
    (d / "a.json").write_text(json.dumps({"images": images, "annotations": anns, "info": {"image_root": "."}}))

    def trainer(out):
        return Trainer(load_config(None, [
            "model.size=n", f"data.train={d}/a.json", f"data.val={d}/a.json", "data.crop=128", "data.workers=0",
            "train.device=cpu", "train.epochs=2", "train.batch=2", f"train.out={d}/{out}", "train.eval_batch=1"]))
    a = trainer("a")
    a.fit()
    b = trainer("b")
    from focusnano.engine.loggers import MetricLogger
    b.logger = MetricLogger(b.out, {})
    b.train_epoch()
    b.epoch = 1
    b.save("last.pt")
    b.logger.close()
    random.seed(99), torch.manual_seed(99)
    c = trainer("b")
    c.load(d / "b/last.pt")
    c.fit()
    for k, v in a.model.state_dict().items():
        assert torch.allclose(v, c.model.state_dict()[k], atol=1e-6), k
    for k, v in a.ema.model.state_dict().items():
        assert torch.allclose(v, c.ema.model.state_dict()[k], atol=1e-6), k
    assert c.step == a.step and (d / "b/best.pt").exists()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
