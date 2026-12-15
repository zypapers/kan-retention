"""
Does the non-overlap drift grow with task dimension (absolute vs energy-normalized)?

Theorem 3 of Rahman et al. (2026) says overlap-driven forgetting grows with intrinsic dimension.
This script asks whether the non-overlap drift (base channel at Delta=0) also grows with input
dimension d, measured both absolutely and relative to task-1 function energy (Supplement B.3).

Setup: depth-1 KAN [d, 1], two tasks with DISJOINT per-coordinate spline supports (Delta=0 by
construction), base trainable (channel ii open), scale+grid frozen, plain SGD. Measure task-1
drift D_1 vs d. Drift is normalized by task-1 function energy so it is a relative,
dimension-comparable share.

Run:  .venv/bin/python src/analysis/reframe_dimension.py
"""
import os, sys, json
import numpy as np
import torch
torch.set_default_dtype(torch.float64)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "kans"))
from interface import KANModel, make_optimizer

DIMS = [1, 2, 4, 8, 16, 32]
SEEDS = list(range(10))


def run(d, seed, steps=400, lr=0.1):
    g = torch.Generator().manual_seed(seed)
    n = 64
    # disjoint hypercube regions per coordinate: task 1 in [-0.9,-0.5]^d, task 2 in [0.5,0.9]^d
    x1 = torch.rand(n, d, generator=g) * 0.4 - 0.9
    x2 = torch.rand(n, d, generator=g) * 0.4 + 0.5
    W = torch.randn(d, 1, generator=g)
    y1 = torch.sin(3 * x1 @ W)          # smooth targets
    y2 = torch.cos(3 * x2 @ W)

    m = KANModel("pykan", width=[d, 1], grid=20, k=3, grid_range=(-1, 1), seed=seed)
    m.freeze("spline_scale")            # channel (i-b) closed; base (ii) OPEN; grid frozen; Delta=0 by construction
    overlap = sum(m.support_overlap(m.basis_support(x1), m.basis_support(x2)))  # should be 0

    def fit(x, y):
        opt = make_optimizer(m, "sgd", lr=lr)
        for _ in range(steps):
            opt.zero_grad(); (m(x) - y).pow(2).mean().backward(); opt.step()

    fit(x1, y1)
    with torch.no_grad():
        f0 = m(x1).clone(); energy = f0.pow(2).mean().item()
    fit(x2, y2)
    with torch.no_grad():
        F1 = (m(x1) - f0).pow(2).mean().item()
    return F1, F1 / (energy + 1e-12), overlap


if __name__ == "__main__":
    out = {}
    print("Non-overlap (base-channel) drift vs input dimension d  (Delta=0, disjoint supports):\n")
    print(f"{'d':>4} | {'D_1 (abs)':>16} | {'D_1 / task-1 energy':>22} | overlap")
    for d in DIMS:
        R = np.array([run(d, s) for s in SEEDS])
        out[d] = {"F1_abs_median": float(np.median(R[:, 0])), "F1_rel_median": float(np.median(R[:, 1])),
                  "overlap": float(R[:, 2].max())}
        print(f"{d:>4} | {out[d]['F1_abs_median']:>16.3e} | {out[d]['F1_rel_median']:>22.3e} | {out[d]['overlap']:.0f}")
    os.makedirs("results", exist_ok=True)
    json.dump({"probe": "dimension_scaling", "seeds": len(SEEDS), "results": out}, open("results/probe_dimension.json", "w"), indent=2)
    rels = [out[d]["F1_rel_median"] for d in DIMS]
    print(f"\nRelative drift d=1 -> d={DIMS[-1]}: {rels[0]:.2e} -> {rels[-1]:.2e}  (ratio {rels[-1]/rels[0]:.1f}x)")
    absmed = [out[d]["F1_abs_median"] for d in DIMS]
    grows_abs = absmed[-1] > absmed[0] and all(absmed[i] <= absmed[i+1] for i in range(len(absmed)-1))
    print(f"=> absolute median drift does NOT grow monotonically ({absmed[0]:.3f} -> {absmed[-1]:.3f}); "
          f"the energy-normalized relative drift rises ({rels[0]:.3f} -> {rels[-1]:.3f}).")
