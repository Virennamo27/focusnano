"""Checks: parameter budget, reparameterization equivalence, ONNX export parity.

Run:  python -m pytest tests -q      (or)      python tests/test_model.py
"""
import copy
import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from focusnano.models import FocusNanoConfig, FocusNanoDet, count_params  # noqa: E402

BUDGET = 3_000_000


def _randomize_bn(model):
    """Give BNs non-trivial statistics so the fusion test is meaningful."""
    g = torch.Generator().manual_seed(0)
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.running_mean.copy_(torch.randn(m.num_features, generator=g) * 0.1)
            m.running_var.copy_(torch.rand(m.num_features, generator=g) + 0.5)
            m.weight.data.copy_(torch.rand(m.num_features, generator=g) + 0.5)
            m.bias.data.copy_(torch.randn(m.num_features, generator=g) * 0.1)


def _build(size):
    torch.manual_seed(0)
    m = FocusNanoDet(FocusNanoConfig.preset(size))
    _randomize_bn(m)
    # make FiLM non-identity and class scores diverse so the checks exercise everything
    for film in m.film:
        torch.nn.init.normal_(film.net[-1].weight, std=0.01)
    for head in (m.head, m.head_o2o):
        torch.nn.init.normal_(head.cls_out.weight, std=0.05)
    return m.eval()


def test_param_budget():
    for size in ("n", "s"):
        d = _build(size).deploy()
        n = count_params(d)
        print(f"[{size}] deployed params: {n:,}")
        assert n < BUDGET, f"{size}: {n} >= {BUDGET}"


def test_reparam_equivalence():
    m = _build("s")
    x = torch.randn(2, 3, 320, 320)
    with torch.no_grad():
        b0, s0 = m.predict_dense(x)
        d = copy.deepcopy(m).deploy()
        b1, s1 = d.predict_dense(x)
    assert d.head is None, "one-to-many head should be dropped at deploy"
    db, ds = (b0 - b1).abs().max().item(), (s0 - s1).abs().max().item()
    print(f"reparam max |diff| boxes={db:.2e} scores={ds:.2e}")
    assert db < 1e-2 and ds < 1e-4


def test_train_outputs_and_backward():
    m = FocusNanoDet(FocusNanoConfig.preset("n")).train()
    out = m(torch.randn(2, 3, 256, 256))
    cfg = m.cfg
    for branch in ("o2m", "o2o"):
        for c, r, s in zip(out[branch]["cls"], out[branch]["reg"], out["strides"]):
            assert c.shape == (2, cfg.num_super + cfg.num_classes, 256 // s, 256 // s)
            assert r.shape == (2, 4 * (cfg.reg_max + 1), 256 // s, 256 // s)
    assert out["focus_logit"].shape == (2, 1, 32, 32)
    loss = sum(t.mean() for b in ("o2m", "o2o") for t in out[b]["cls"] + out[b]["reg"])
    (loss + out["focus_logit"].mean()).backward()
    # o2o features are detached: its loss alone must not reach the backbone
    m.zero_grad()
    out = m(torch.randn(1, 3, 256, 256))
    sum(t.mean() for t in out["o2o"]["cls"]).backward()
    assert all(p.grad is None or p.grad.abs().sum() == 0 for p in m.backbone.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.head_o2o.parameters())


def _export(model, x, names):
    path = os.path.join(tempfile.mkdtemp(), "m.onnx")
    torch.onnx.export(model, (x,), path, input_names=["images"], output_names=names,
                      opset_version=17, dynamo=False)
    import onnxruntime as ort
    return ort.InferenceSession(path, providers=["CPUExecutionProvider"]), path


def test_onnx_parity_dense():
    import numpy as np
    d = _build("s").deploy()
    d.cfg.max_det = 0                       # dense outputs
    x = torch.randn(1, 3, 640, 640)
    with torch.no_grad():
        b_t, s_t = d(x)
    sess, path = _export(d, x, ["boxes", "scores"])
    b_o, s_o = sess.run(None, {"images": x.numpy()})
    db, ds = np.abs(b_o - b_t.numpy()).max(), np.abs(s_o - s_t.numpy()).max()
    print(f"onnx dense max |diff| boxes={db:.2e} scores={ds:.2e}; {os.path.getsize(path)/1e6:.1f} MB")
    assert db < 1e-2 and ds < 1e-4


def test_onnx_nms_free_topk():
    import numpy as np
    d = _build("s").deploy()
    x = torch.randn(1, 3, 640, 640)
    with torch.no_grad():
        b_t, c_t, l_t = d(x)
    sess, _ = _export(d, x, ["boxes", "conf", "labels"])
    b_o, c_o, l_o = sess.run(None, {"images": x.numpy()})
    assert b_o.shape == (1, d.cfg.max_det, 4) and c_o.shape == (1, d.cfg.max_det)
    dc = np.abs(np.sort(c_o, 1) - np.sort(c_t.numpy(), 1)).max()   # order-robust to ties
    print(f"onnx top-{d.cfg.max_det} max |diff| conf={dc:.2e}")
    assert dc < 1e-4


if __name__ == "__main__":
    for fn in [test_param_budget, test_reparam_equivalence, test_train_outputs_and_backward,
               test_onnx_parity_dense, test_onnx_nms_free_topk]:
        fn()
        print("PASS", fn.__name__)
