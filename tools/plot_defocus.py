"""Render through-focus comparison (physics vs Gaussian) and a spatially varying defocus example."""
import os, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from focusnano.data.defocus import DefocusAugment, OpticsConfig, gaussian_stack, propagate_stack
from focusnano.data.synthetic import synthetic_smear

out = sys.argv[1] if len(sys.argv) > 1 else "docs/defocus_physics_vs_gaussian.png"
img = synthetic_smear(256, 256, n=10, seed=3)
zs = [-3.0, -1.5, 0.0, 1.5, 3.0]
phys = propagate_stack(img, zs, OpticsConfig(), phase_ratio=1.5)[0]
gaus = gaussian_stack(img, zs)[0]
aug_img, target = DefocusAugment(p=1.0, z_max_um=3.0)(img.repeat(1, 1, 1, 1), generator=torch.Generator().manual_seed(4))

fig, ax = plt.subplots(3, 5, figsize=(15, 9.6))
crop = (slice(40, 216), slice(40, 216))
for j, z in enumerate(zs):
    ax[0, j].imshow(phys[j].permute(1, 2, 0)[crop].numpy()); ax[0, j].set_title(f"physics  z = {z:+.1f} µm")
    ax[1, j].imshow(gaus[j].permute(1, 2, 0)[crop].numpy()); ax[1, j].set_title(f"gaussian  z = {z:+.1f} µm")
for a in ax[:2].flat: a.axis("off")
ax[0, 0].set_ylabel("physics")
ax[2, 0].imshow(img[0].permute(1, 2, 0).numpy()); ax[2, 0].set_title("original")
ax[2, 1].imshow(aug_img[0].permute(1, 2, 0).numpy()); ax[2, 1].set_title("spatially varying defocus")
im = ax[2, 2].imshow(target[0, 0].numpy(), cmap="coolwarm", vmin=-1, vmax=1); ax[2, 2].set_title("signed target (− below, + above)")
fig.colorbar(im, ax=ax[2, 2], fraction=0.046)
d_above = (phys[3] - phys[2]).mean(0).numpy(); d_below = (phys[1] - phys[2]).mean(0).numpy()
lim = max(abs(d_above).max(), abs(d_below).max())
ax[2, 3].imshow(d_below, cmap="coolwarm", vmin=-lim, vmax=lim); ax[2, 3].set_title("change at −1.5 µm (physics)")
ax[2, 4].imshow(d_above, cmap="coolwarm", vmin=-lim, vmax=lim); ax[2, 4].set_title("change at +1.5 µm (physics)")
for a in ax[2].flat: a.axis("off")
fig.suptitle("Bright-field defocus is signed: contrast inverts through focus (physics), Gaussian blur cannot", fontsize=13)
plt.tight_layout(); plt.savefig(out, dpi=110); print("saved", out)
