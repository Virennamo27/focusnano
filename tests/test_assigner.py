"""Checks for the task-aligned assigner and the dual-head loss.

Run:  python -m pytest tests -q      (or)      python tests/test_assigner.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from focusnano.losses import DetectionLoss, HeadLoss, TaskAlignedAssigner  # noqa: E402
from focusnano.losses.boxes import elementwise_ciou  # noqa: E402
from focusnano.losses.detection import dfl_loss  # noqa: E402
from focusnano.models import FocusNanoConfig, FocusNanoDet  # noqa: E402


def _grid(n=8, s=8):
    g = (torch.arange(n) + 0.5) * s
    yy, xx = torch.meshgrid(g, g, indexing="ij")
    return torch.stack([xx, yy], -1).reshape(-1, 2)


def _around(c, half):
    return torch.cat([c - half, c + half], -1)


def _empty():
    return {"boxes": torch.zeros(0, 4), "labels": torch.zeros(0, dtype=torch.long),
            "ignore": torch.zeros(0, 4)}


def test_topk10_and_top1():
    c = _grid()
    gt = torch.tensor([[0., 0., 32., 32.]])                       # 16 centers inside
    boxes = gt.expand(64, 4).clone()                              # every anchor predicts it perfectly
    scores = torch.zeros(64, 2)
    scores[:, 1] = 0.01
    inside = [r * 8 + k for r in range(4) for k in range(4)]
    for rank, a in enumerate(inside):
        scores[a, 1] = 0.9 - 0.05 * rank
    scores[63] = 1.0                                              # best score, but outside the GT
    for k in (10, 1):
        a = TaskAlignedAssigner(k)(scores, boxes, c, gt, torch.tensor([1]))
        assert (a.gt_index >= 0).nonzero().flatten().tolist() == inside[:k]
        assert torch.isclose(a.soft_score.max(), torch.tensor(1.0), atol=1e-5)
        assert a.soft_score[a.gt_index < 0].sum() == 0


def test_metric_value_and_normalization():
    c = torch.tensor([[4., 4.], [12., 4.]])
    gt = torch.tensor([[0., 0., 16., 8.]])
    boxes = torch.tensor([[0., 0., 16., 8.], [0., 0., 8., 8.]])   # IoU 1.0 and 0.5
    a = TaskAlignedAssigner(10)(torch.tensor([[0.25], [1.0]]), boxes, c, gt, torch.tensor([0]))
    # metrics: 0.25^.5 * 1 = .5 ; 1 * .5^6 = .015625 ; normalized by max metric x max IoU
    assert torch.allclose(a.soft_score, torch.tensor([1.0, 0.03125]), atol=1e-5)


def test_conflict_keeps_highest_iou():
    c = torch.tensor([[12., 12.]])
    gts = torch.tensor([[0., 0., 24., 24.], [4., 4., 20., 20.]])
    pred = torch.tensor([[4., 4., 20., 20.]])
    for k in (1, 10):
        a = TaskAlignedAssigner(k)(torch.tensor([[0.9, 0.1]]), pred, c, gts, torch.tensor([0, 1]))
        assert a.gt_index.tolist() == [1]


def test_zero_iou_candidate_still_assigned():
    a = TaskAlignedAssigner(1)(torch.tensor([[0.5]]), torch.tensor([[90., 90., 99., 99.]]),
                               torch.tensor([[4., 4.]]), torch.tensor([[0., 0., 8., 8.]]),
                               torch.tensor([0]))
    assert a.gt_index.tolist() == [0] and a.soft_score.item() == 0


def test_center_on_border_is_outside():
    c = torch.tensor([[4., 4.], [12., 4.]])
    gt = torch.tensor([[4., 0., 20., 8.]])
    a = TaskAlignedAssigner(10)(torch.ones(2, 1), gt.expand(2, 4), c, gt, torch.tensor([0]))
    assert a.gt_index.tolist() == [-1, 0]


def test_level_borders():
    """Candidates come from every level; top-1 goes to the level whose box fits."""
    cs = [(_grid(8, 8), 8), (_grid(4, 16), 16), (_grid(2, 32), 32)]
    c = torch.cat([x for x, _ in cs])
    boxes = torch.cat([_around(x, s) for x, s in cs])             # each anchor predicts a 2*stride box
    gt = torch.tensor([[8., 8., 40., 40.]])                       # 32 px box: exactly a stride-16 anchor
    a1 = TaskAlignedAssigner(1)(torch.full((84, 1), .5), boxes, c, gt, torch.tensor([0]))
    assert (a1.gt_index >= 0).nonzero().flatten().tolist() == [64 + 1 * 4 + 1]   # center (24,24), s16
    a10 = TaskAlignedAssigner(50)(torch.full((84, 1), .5), boxes, c, gt, torch.tensor([0]))
    idx = (a10.gt_index >= 0).nonzero().flatten()
    # s16 centers 8 and 40 lie exactly on the GT border -> outside; only 24 is inside on each axis
    assert (idx < 64).sum() == 16 and ((idx >= 64) & (idx < 80)).sum() == 1 and (idx >= 80).sum() == 1


def _toy_out(cfg, val=0.0):
    strides, sizes = [8, 16, 32], [8, 4, 2]
    mk = lambda ch: [torch.full((1, ch, n, n), val, requires_grad=True) for n in sizes]  # noqa: E731
    return {"cls": mk(cfg.num_super + cfg.num_classes), "reg": mk(4 * (cfg.reg_max + 1))}, strides


def test_ignore_region_has_no_cls_loss():
    cfg = FocusNanoConfig()
    out, st = _toy_out(cfg)
    t = _empty()
    t["ignore"] = torch.tensor([[0., 0., 32., 64.]])              # left half
    HeadLoss(cfg, 10)(out, st, [t])["cls"].backward()
    g = out["cls"][0].grad[0]
    assert g[:, :, :4].abs().sum() == 0 and (g[:, :, 4:].abs() > 0).all()
    # a positive sitting in an ignore region gets no cls loss either, but keeps its box loss
    out, st = _toy_out(cfg)
    t = {"boxes": torch.tensor([[2., 2., 30., 30.]]), "labels": torch.tensor([2]),
         "ignore": torch.tensor([[0., 0., 64., 64.]])}
    parts = HeadLoss(cfg, 10)(out, st, [t])
    assert parts["cls"] == 0 and parts["box"] > 0


def test_hierarchical_targets():
    """A 'ring' GT raises its fine channel and the 'parasite' channel, and nothing else."""
    cfg = FocusNanoConfig()
    out, st = _toy_out(cfg, 0.0)
    with torch.no_grad():
        for r in out["reg"]:                                      # predict ~2 strides each side
            r.reshape(1, 4, cfg.reg_max + 1, -1)[:, :, 2] = 20.0
    t = {**_empty(), "boxes": torch.tensor([[12., 12., 44., 44.]]), "labels": torch.tensor([2])}
    HeadLoss(cfg, 1)(out, st, [t])["cls"].backward()
    g = torch.cat([x.grad.flatten(2) for x in out["cls"]], -1)[0]
    raised = sorted(set((g < 0).nonzero()[:, 0].tolist()))
    assert raised == [1, cfg.num_super + 2]


def test_dfl_and_ciou_values():
    logits = torch.full((1, 4, 8), -50.0)
    logits[..., 2] = logits[..., 3] = 0.0                         # 50/50 on bins 2, 3 -> 2.5
    assert abs(dfl_loss(logits, torch.full((1, 4), 2.5), 7).item() - 0.6931) < 1e-3
    assert torch.isfinite(dfl_loss(torch.zeros(1, 4, 8), torch.full((1, 4), 99.0), 7)).all()
    b = torch.tensor([[0., 0., 10., 20.]])
    assert abs(elementwise_ciou(b, b).item() - 1) < 1e-5
    assert elementwise_ciou(b, b + 100).item() < 0


def test_empty_images_finite_loss():
    m = FocusNanoDet(FocusNanoConfig.preset("n")).train()
    crit = DetectionLoss(m.cfg)
    mixed = {**_empty(), "boxes": torch.tensor([[10., 10., 70., 70.]]), "labels": torch.tensor([0])}
    for targets in ([_empty(), _empty()], [_empty(), mixed]):
        m.zero_grad()
        loss, logs = crit(m(torch.rand(2, 3, 128, 128)), targets, torch.zeros(2, 1, 128, 128))
        loss.backward()
        assert torch.isfinite(loss) and all(torch.isfinite(v) for v in logs.values())
        assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)


def test_decode_matches_model():
    """The loss must place boxes exactly where model.decode() does."""
    cfg = FocusNanoConfig()
    m = FocusNanoDet(cfg)
    cls = [torch.randn(1, 8, n, n) for n in (8, 4, 2)]
    reg = [torch.randn(1, 32, n, n) for n in (8, 4, 2)]
    want, scores = m.decode(cls, reg)
    hl, seen = HeadLoss(cfg, 1), {}

    def spy(s, b, *rest):
        seen.update(s=s, b=b)
        return TaskAlignedAssigner(1)(s, b, *rest)
    hl.assigner = spy
    hl({"cls": cls, "reg": reg}, [8, 16, 32], [_empty()])
    assert torch.allclose(seen["b"], want[0], atol=1e-4) and torch.allclose(seen["s"], scores[0], atol=1e-6)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
