"""Checks for the physics-based signed defocus simulator.

Run:  python -m pytest tests -q      (or)      python tests/test_defocus.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from focusnano.data.defocus import (DefocusAugment, OpticsConfig, focus_loss,  # noqa: E402
                                    gaussian_stack, propagate_stack)
from focusnano.data.synthetic import synthetic_smear  # noqa: E402
from focusnano.models import FocusNanoConfig, FocusNanoDet  # noqa: E402


def _corr(a, b):
    return torch.corrcoef(torch.stack([a.flatten(), b.flatten()]))[0, 1].item()


def test_identity_at_focus():
    img = synthetic_smear()
    st = propagate_stack(img, [0.0, 2.0], OpticsConfig(), phase_ratio=1.5)[0]
    e0, e2 = (st[0] - img[0]).abs().mean().item(), (st[1] - img[0]).abs().mean().item()
    print(f"mean |I(z)-I|: z=0 {e0:.4f}, z=2um {e2:.4f}")
    assert e0 < 0.005 and e2 > 5 * e0


def test_signed_vs_symmetric():
    img = synthetic_smear()
    st = propagate_stack(img, [-0.5, 0.0, 0.5], OpticsConfig(), phase_ratio=1.5)[0]
    c_phys = _corr(st[2] - st[1], st[0] - st[1])
    gs = gaussian_stack(img, [-0.5, 0.0, 0.5])[0]
    c_gauss = _corr(gs[2] - gs[1], gs[0] - gs[1])
    print(f"corr(change above, change below): physics {c_phys:+.2f}, gaussian {c_gauss:+.2f}")
    assert c_phys < -0.5, "physics model should invert contrast through focus"
    assert c_gauss > 0.99, "gaussian baseline is symmetric by construction"


def test_augment_and_training_step():
    torch.manual_seed(0)
    imgs = torch.cat([synthetic_smear(256, 256, seed=s) for s in range(2)])
    aug = DefocusAugment(p=1.0, z_max_um=3.0)
    out, target = aug(imgs, generator=torch.Generator().manual_seed(1))
    assert out.shape == imgs.shape and target.shape == (2, 1, 256, 256)
    assert target.abs().max() <= 1 and target.abs().mean() > 0.05
    assert (out - imgs).abs().mean() > 1e-3
    m = FocusNanoDet(FocusNanoConfig.preset("n")).train()
    res = m(out, focus_map=target)                 # teacher-forced FiLM
    loss = focus_loss(res["focus_logit"], target, signed=True)
    loss.backward()
    assert m.focus.net[-1].weight.grad.abs().sum() > 0
    print(f"focus loss (untrained) {loss.item():.3f}")


if __name__ == "__main__":
    for fn in [test_identity_at_focus, test_signed_vs_symmetric, test_augment_and_training_step]:
        fn()
        print("PASS", fn.__name__)
