"""
Margin-staircase sweep + figure.

Functional drift D_1 vs margin m, for spline order k in {1,2,3} and grid size G in {5,10,20}.
Base + spline-scale frozen, plain SGD, frozen grid (only spline-overlap open). Two single-cell
tasks m empty cells apart. Prediction (Proposition 1): D_1 = 0 exactly for m >= k (grid-size-independent),
> 0 for m < k. 10 seeds. Saves results JSON + a colorblind-safe staircase figure (PDF+PNG).

Run:  .venv/bin/python src/analysis/margin_staircase.py
"""
import os, sys, json
import numpy as np
import torch
torch.set_default_dtype(torch.float64)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "kans"))
from interface import KANModel, make_optimizer

SEEDS = list(range(10))
GRIDS = [5, 10, 20]
KS = [1, 2, 3]
RNG = (-1.0, 1.0)


def cell_pts(c, G, n=5, frac=0.6):
    h = (RNG[1] - RNG[0]) / G
    lo = RNG[0] + (c + 0.5 - frac / 2) * h
    hi = RNG[0] + (c + 0.5 + frac / 2) * h
    return torch.linspace(lo, hi, n).unsqueeze(1)


def run(k, m, G, seed):
    x1 = cell_pts(0, G)             # task 1 at cell 0
    x2 = cell_pts(m + 1, G)         # task 2 at cell m+1  (m empty cells between)
    g = torch.Generator().manual_seed(seed)
    y1 = torch.sin(8 * x1) + 0.1 * torch.randn(x1.shape, generator=g)
    y2 = torch.cos(7 * x2) + 0.1 * torch.randn(x2.shape, generator=g)
    mdl = KANModel("pykan", width=[1, 1], grid=G, k=k, grid_range=RNG, seed=seed)
    mdl.freeze("base", "spline_scale")
    shared = mdl.support_overlap(mdl.basis_support(x1), mdl.basis_support(x2))[0]

    def fit(x, y, steps=500, lr=5e-2):
        opt = make_optimizer(mdl, "sgd", lr=lr)
        for _ in range(steps):
            opt.zero_grad(); (mdl(x) - y).pow(2).mean().backward(); opt.step()

    fit(x1, y1)
    with torch.no_grad():
        f0 = mdl(x1).clone()
    fit(x2, y2)
    with torch.no_grad():
        D1 = (mdl(x1) - f0).pow(2).mean().item()   # functional drift D_1 on task-1 inputs
    return shared, D1


def sweep():
    out = {}
    for G in GRIDS:
        for k in KS:
            for m in range(0, k + 3):
                if m + 1 > G - 1:      # task-2 cell must fit in [0, G-1]
                    continue
                F, sh = [], None
                for s in SEEDS:
                    shared, f1 = run(k, m, G, s)
                    F.append(f1); sh = shared
                out[f"G{G}_k{k}_m{m}"] = {"G": G, "k": k, "m": m, "shared": sh,
                                          "D1_mean": float(np.mean(F)), "D1_std": float(np.std(F)),
                                          "D1_max": float(np.max(F))}
    return out


def figure(out):
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42  # TrueType, not Type 3 (AAAI requirement)
    import matplotlib.pyplot as plt
    WONG = {5: "#0072B2", 10: "#E69F00", 20: "#009E73"}   # colorblind-safe
    # All grid sizes land at exactly 0 at m>=k (grid-independent, the result); below the
    # boundary their magnitudes differ. Nest marker sizes big-to-small for visibility at the zeros.
    STYLE = {5: dict(marker="o", ms=5.5, lw=2.2), 10: dict(marker="s", ms=3.8, lw=1.3),
             20: dict(marker="^", ms=2.4, lw=0.7)}
    FLOOR = 1e-17
    # single-column figure: three panels stacked vertically, shared x-axis
    fig, axes = plt.subplots(3, 1, figsize=(3.3, 1.85), sharex=True)
    for ax, k in zip(axes, KS):
        for G in GRIDS:                                   # big-to-small draw order
            pts = sorted([v for v in out.values() if v["k"] == k and v["G"] == G], key=lambda v: v["m"])
            if not pts:
                continue
            ms = [v["m"] for v in pts]
            ys = [max(v["D1_max"], FLOOR) for v in pts]   # D1_max so an exact 0 plots at the floor
            s = STYLE[G]
            ax.plot(ms, ys, "-", marker=s["marker"], ms=s["ms"], lw=s["lw"],
                    color=WONG[G], label=f"G={G}")
        ax.axvline(k, color="0.5", ls="--", lw=0.8)
        ax.set_yscale("log")
        ax.set_ylim(FLOOR / 10, 10)
        ax.text(0.03, 0.10, f"k={k}", fontsize=7, transform=ax.transAxes, ha="left", va="bottom")
        ax.tick_params(labelsize=6)
        ax.text(k + 0.07, FLOOR * 20, "m=k", fontsize=6, color="0.4")
    axes[-1].set_xlabel("margin m (empty cells)", fontsize=6)
    axes[1].set_ylabel("functional drift $D_1$", fontsize=6)
    axes[0].legend(fontsize=6, frameon=False, ncol=3, loc="upper right",
                   bbox_to_anchor=(1.0, 1.0), handlelength=1.4, columnspacing=0.8)
    fig.tight_layout(h_pad=0.3)
    os.makedirs("figures", exist_ok=True)
    fig.savefig("figures/margin_staircase.pdf", bbox_inches="tight")
    fig.savefig("figures/margin_staircase.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    out = sweep()
    # verification: exact-zero at m>=k, positive at m<k, for every (G,k)
    ok = all((v["D1_max"] == 0.0) if v["m"] >= v["k"] else (v["D1_max"] > 1e-9) for v in out.values())
    os.makedirs("results", exist_ok=True)
    import importlib.metadata as _ilm
    prov = {"impl": "pykan", "env": {p: _ilm.version(p) for p in ("pykan", "torch", "numpy")},
            "config": {"opt": "SGD lr=5e-2 steps=500", "dtype": "float64",
                       "frozen": ["base", "spline_scale", "grid"]}}
    json.dump({"task": "margin_staircase", "seeds": len(SEEDS), "lands_exactly": ok,
               "provenance": prov, "grid": out},
              open("results/margin_staircase.json", "w"), indent=2)
    figure(out)
    print("Margin staircase sweep (D1_max over 10 seeds):")
    for G in GRIDS:
        for k in KS:
            row = [(v["m"], v["D1_max"]) for v in sorted(out.values(), key=lambda v: v["m"])
                   if v["G"] == G and v["k"] == k]
            s = "  ".join(f"m{m}:{'0' if f==0 else f'{f:.1e}'}" for m, f in row)
            print(f"  G={G:2d} k={k}:  {s}")
    print(f"\nLands at machine precision for all m>=k across every (G,k): {ok}")
    print("figures -> figures/margin_staircase.{pdf,png};  results -> results/margin_staircase.json")
