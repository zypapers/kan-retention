"""
Proposition 2(b) in the paper — grid reprojection as an interference channel not controlled by overlap alone. Filename keeps the internal prop4 label.

A single grid re-anchoring (pykan update_grid_from_samples / efficient-kan update_grid) on task-2
data, with NO gradient step, damages task-1's function -- because the knots move to task-2's range
and the coefficients are re-projected to preserve the curve only at task-2's samples, leaving
task-1's region unconstrained. This grid reprojection is not controlled by spline overlap: "disjoint
support" does not survive it. We show D_1 > 0 from the refit ALONE; its shift profile is
implementation-dependent (pykan rises toward the full-erasure reference, efficient-kan can exceed it).

Depth-1 [1,1]. All gradient channels closed; the ONLY operation is one update_grid call.

Run:  .venv/bin/python src/theory_checks/prop4_grid.py
"""
import os, sys
import torch
torch.set_default_dtype(torch.float64)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "kans"))
from interface import KANModel, make_optimizer


def fit(m, x, y, steps=500, lr=5e-2):
    opt = make_optimizer(m, "sgd", lr=lr, weight_decay=0.0)
    for _ in range(steps):
        opt.zero_grad(); (m(x) - y).pow(2).mean().backward(); opt.step()


def run(shift, impl="pykan", seed=0, G=10, k=3):
    g = torch.Generator().manual_seed(seed)
    x1 = torch.linspace(-0.9, -0.6, 40).unsqueeze(1)          # task-1 region (fixed)
    c2 = -0.75 + shift                                        # task-2 region center = task-1 center + shift
    x2 = torch.linspace(c2 - 0.15, c2 + 0.15, 40).unsqueeze(1)
    y1 = torch.sin(6 * x1) + 0.1 * torch.randn(x1.shape, generator=g)

    m = KANModel(impl, width=[1, 1], grid=G, k=k, grid_range=(-1, 1), seed=seed)
    fit(m, x1, y1)                                            # learn task 1
    with torch.no_grad():
        f1_before = m(x1).clone()
        coef_before = m.channel_parameters()["spline"][0].detach().clone()
    m.update_grid(x2)                                         # single re-anchoring on task-2 data, NO gradient
    with torch.no_grad():
        f1_after = m(x1)
        coef_after = m.channel_parameters()["spline"][0].detach()
    F1 = (f1_after - f1_before).pow(2).mean().item()
    dcoef = (coef_after - coef_before).abs().max().item()
    return F1, dcoef


if __name__ == "__main__":
    print("Grid-adaptation channel: ONE update_grid on task-2 data, NO gradient step.")
    print("D_1 = task-1 damage from the grid reprojection alone; shift = task-2 center - task-1 center.\n")
    for impl in ("pykan", "efficient_kan"):
        print(f"[{impl}]")
        for shift in (0.0, 0.3, 0.6, 0.9, 1.2):
            F1, dcoef = run(shift, impl=impl)
            print(f"   shift={shift:>4}:  D_1={F1:.3e}   max|Δcoef|={dcoef:.3e}")
        print()
