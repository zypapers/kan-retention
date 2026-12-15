"""
Proposition 1 in the paper (margin staircase) — machine-precision check. Filename keeps the internal prop3 label.

Depth-1 [1,1], base+scale frozen, plain SGD, frozen grid: only the spline-OVERLAP sub-channel
(i-a) is open. Place task-1 inputs in one grid cell and task-2 inputs `m` empty cells away; sweep
the margin m and spline order k. Measure:
  - shared basis count |A_1 ∩ A_2|  (basis-granular overlap),
  - functional drift D_1 = E[(f_after - f_before)^2] on task-1 inputs.

Predictions to verify:
  - D_1 = 0 EXACTLY (machine precision) for m ≥ k;
  - for m < k, shared count = k - m and D_1 > 0, decreasing with m (∝ shared-basis mass).

The staircase either lands at machine precision or it doesn't; no smoothing.

Run:  .venv/bin/python src/theory_checks/prop3_margin.py
"""
import os, sys
import torch
torch.set_default_dtype(torch.float64)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "kans"))
from interface import KANModel, make_optimizer


def cell_pts(c, G, rng=(-1.0, 1.0), n=5, frac=0.6):
    """n points inside grid cell index c (centered, spanning `frac` of the cell)."""
    h = (rng[1] - rng[0]) / G
    lo = rng[0] + (c + 0.5 - frac / 2) * h
    hi = rng[0] + (c + 0.5 + frac / 2) * h
    return torch.linspace(lo, hi, n).unsqueeze(1)


def run(k, m, G=20, seed=0, ci=6, steps=500, lr=5e-2):
    x1 = cell_pts(ci, G)
    x2 = cell_pts(ci + m + 1, G)                 # m empty cells between cell ci and cell ci+m+1
    g = torch.Generator().manual_seed(seed)
    y1 = torch.sin(8 * x1) + 0.1 * torch.randn(x1.shape, generator=g)
    y2 = torch.cos(7 * x2) + 0.1 * torch.randn(x2.shape, generator=g)

    mdl = KANModel("pykan", width=[1, 1], grid=G, k=k, grid_range=(-1, 1), seed=seed)
    mdl.freeze("base", "spline_scale")           # close base (ii) and scale (i-b)
    shared = mdl.support_overlap(mdl.basis_support(x1), mdl.basis_support(x2))[0]

    def fit(x, y):
        opt = make_optimizer(mdl, "sgd", lr=lr, weight_decay=0.0)  # plain SGD, frozen grid
        for _ in range(steps):
            opt.zero_grad(); (mdl(x) - y).pow(2).mean().backward(); opt.step()

    fit(x1, y1)
    with torch.no_grad():
        f_before = mdl(x1).clone()
    fit(x2, y2)
    with torch.no_grad():
        F1 = (mdl(x1) - f_before).pow(2).mean().item()
    return shared, F1


if __name__ == "__main__":
    print("Margin staircase: base+scale frozen, plain SGD, frozen grid (only spline-overlap open).")
    print("shared = |A_1 ∩ A_2| (basis-granular overlap);  D_1 = functional drift on task-1 inputs.\n")
    for k in (1, 2, 3):
        print(f"order k = {k}   (predict: shared = max(k-m,0); D_1 = 0 exactly for m >= k)")
        for m in range(0, k + 3):
            shared, F1 = run(k, m)
            flag = "  <-- lands at 0" if (F1 == 0.0 and m == k) else ""
            print(f"   margin m={m}:  shared={shared}   D_1={F1:.3e}{flag}")
        print()
