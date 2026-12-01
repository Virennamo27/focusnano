import torch, math
def synthetic_smear(h=256, w=256, n=14, seed=0):
    """RBC-like biconcave cells on a bright background; pinkish absorption (more in G/B)."""
    g = torch.Generator().manual_seed(seed)
    yy, xx = torch.meshgrid(torch.arange(h).float(), torch.arange(w).float(), indexing="ij")
    t = torch.zeros(h, w)
    for _ in range(n):
        cy, cx = torch.rand(2, generator=g) * torch.tensor([h, w])
        R = 30 + 6 * torch.rand(1, generator=g).item()           # ~7 um diameter at 0.1 um/px... (radius 30 px = 3 um)
        r = ((yy - cy) ** 2 + (xx - cx) ** 2).sqrt() / R
        prof = torch.where(r < 1, (1 - r ** 2).clamp_min(0).sqrt() * (0.55 + 0.45 * r ** 2 * 2.2).clamp(max=1.0), torch.zeros_like(r))
        t = torch.maximum(t, prof)
    mu = torch.tensor([0.25, 0.55, 0.45]).reshape(3, 1, 1)
    img = 0.92 * torch.exp(-mu * t)
    return img.unsqueeze(0).clamp(0, 1)
