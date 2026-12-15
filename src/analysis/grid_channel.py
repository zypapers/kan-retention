"""
Grid-adaptation channel magnitude.

(A) Task-1 damage from a SINGLE grid refit vs the task-1/task-2 distribution shift (no gradient).
    In pykan the damage rises with shift toward the full-erasure reference E[spline^2] (the whole
    spline branch destroyed; the grid-independent base branch is preserved — Proposition 2(b)).
    The profile is implementation-dependent: efficient-kan can exceed that reference.
(B) Channel-magnitude ordering on the five-peak toy (single-channel F_0 above the small-overlap baseline, from the channel_grid
    grid): grid dominates > base > scale > decay >> the all-non-overlap-closed baseline.

Figures: figures/grid_vs_shift.{pdf,png}, figures/channel_ordering.{pdf,png}.

Run:  .venv/bin/python src/analysis/grid_channel.py
"""
import os, sys, json
import numpy as np
import torch
torch.set_default_dtype(torch.float64)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "kans"))
from interface import KANModel, make_optimizer

SEEDS = list(range(10))
SHIFTS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8, 1.2]


def _fit(m, x, y, steps=500, lr=5e-2):
    opt = make_optimizer(m, "sgd", lr=lr)
    for _ in range(steps):
        opt.zero_grad(); (m(x) - y).pow(2).mean().backward(); opt.step()


def _spline_energy(m, x):
    """E[spline_branch(x)^2] on x, via zeroing the base branch on a temporary copy."""
    cp = m.channel_parameters()
    saved = cp["base"][0].detach().clone()
    with torch.no_grad():
        cp["base"][0].zero_(); s = m(x).clone(); cp["base"][0].copy_(saved)
    return s.pow(2).mean().item()


def grid_shift(shift, impl, seed):
    g = torch.Generator().manual_seed(seed)
    x1 = torch.linspace(-0.9, -0.6, 40).unsqueeze(1)
    c2 = -0.75 + shift
    x2 = torch.linspace(c2 - 0.15, c2 + 0.15, 40).unsqueeze(1)
    y1 = torch.sin(6 * x1) + 0.1 * torch.randn(x1.shape, generator=g)
    m = KANModel(impl, width=[1, 1], grid=10, k=3, grid_range=(-1, 1), seed=seed)
    _fit(m, x1, y1)
    with torch.no_grad():
        f0 = m(x1).clone()
    Esp = _spline_energy(m, x1)
    m.update_grid(x2)                       # single refit on task-2 data, NO gradient
    with torch.no_grad():
        F1 = (m(x1) - f0).pow(2).mean().item()
    return F1, Esp


def part_a():
    out = {}
    for impl in ("pykan", "efficient_kan"):
        rows = []
        for sh in SHIFTS:
            fs = np.array([grid_shift(sh, impl, s) for s in SEEDS])
            rows.append({"shift": sh, "F1_mean": float(fs[:, 0].mean()), "F1_std": float(fs[:, 0].std()),
                         "Espline_mean": float(fs[:, 1].mean())})
        out[impl] = rows
    return out


def part_b():
    d = json.load(open("results/channel_grid.json"))["grid"]
    return {"closed": d["base=none,sp=F,opt=sgd,grid=froz"]["F0_mean"],
            "base (ii)": d["base=trainable,sp=F,opt=sgd,grid=froz"]["F0_mean"],
            "scale (i-b)": d["base=none,sp=T,opt=sgd,grid=froz"]["F0_mean"],
            "decay (iii)": d["base=none,sp=F,opt=adamw,grid=froz"]["F0_mean"],
            "grid (iv)": d["base=none,sp=F,opt=sgd,grid=upd"]["F0_mean"]}


def figures(A, B):
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42  # TrueType, not Type 3 (AAAI requirement)
    import matplotlib.pyplot as plt
    WONG = {"pykan": "#0072B2", "efficient_kan": "#E69F00"}

    fig, ax = plt.subplots(figsize=(3.6, 1.9))
    NAME = {"pykan": "pykan", "efficient_kan": "efficient-kan"}
    for impl in A:
        sh = [r["shift"] for r in A[impl]]; F = [r["F1_mean"] for r in A[impl]]
        Fsd = [r.get("F1_std", 0.0) for r in A[impl]]
        ax.errorbar(sh, F, yerr=Fsd, fmt="o-", ms=4, lw=1.2, capsize=2,
                    color=WONG[impl], label=NAME[impl])   # error bars = std over seeds
    Esp = np.mean([r["Espline_mean"] for r in A["pykan"]])
    ax.axhline(Esp, ls="--", lw=0.9, color="0.5",
               label="$E[\\mathrm{spline}^2]$ (full erasure)")
    ax.set_xlabel("task-1 / task-2 distribution shift", fontsize=7)
    ax.set_ylabel("task-1 drift $D_1$", fontsize=7)
    ax.tick_params(labelsize=6)
    ax.legend(fontsize=6, frameon=False, loc="upper right",
              handlelength=1.4, labelspacing=0.2, borderaxespad=0.2)
    fig.tight_layout()
    fig.savefig("figures/grid_vs_shift.pdf", bbox_inches="tight")
    fig.savefig("figures/grid_vs_shift.png", dpi=150, bbox_inches="tight")

    # per-phase forgetting trajectories (F_0 after each continual phase), one channel open at a time
    dcell = json.load(open("results/channel_grid.json"))["grid"]
    TRAJ = [("grid (iv)", "base=none,sp=F,opt=sgd,grid=upd", "#0072B2", "-"),
            ("base (ii)", "base=trainable,sp=F,opt=sgd,grid=froz", "#E69F00", "-"),
            ("scale (i-b)", "base=none,sp=T,opt=sgd,grid=froz", "#009E73", "-"),
            ("decay (iii)", "base=none,sp=F,opt=adamw,grid=froz", "#CC79A7", "-"),
            ("all non-overlap closed", "base=none,sp=F,opt=sgd,grid=froz", "0.6", ":")]
    FLOOR = 1e-11
    fig, ax = plt.subplots(figsize=(3.4, 1.8))
    phases = list(range(1, 6))
    for name, key, col, ls in TRAJ:
        y = [max(v, FLOOR) for v in dcell[key]["F0_traj_mean"]]
        ax.plot(phases, y, ls, marker="o", ms=3.5, lw=1.2, color=col, label=name)
    ax.set_yscale("log"); ax.set_xticks(phases)
    ax.set_xlabel("continual phase", fontsize=7)
    ax.set_ylabel("$F_0$ (peak-0 forgetting)", fontsize=7)
    ax.tick_params(labelsize=6); ax.legend(fontsize=6, frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig("figures/channel_ordering.pdf", bbox_inches="tight")
    fig.savefig("figures/channel_ordering.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    A = part_a(); B = part_b()
    os.makedirs("results", exist_ok=True)
    json.dump({"task": "grid_channel", "part_a_damage_vs_shift": A, "part_b_channel_ordering": B},
              open("results/grid_channel.json", "w"), indent=2)
    figures(A, B)
    print("(A) grid damage vs distribution shift (pykan):")
    for r in A["pykan"]:
        print(f"    shift={r['shift']:>4}:  D_1={r['F1_mean']:.3e} ± {r['F1_std']:.0e}   (E[spline^2]={r['Espline_mean']:.3f})")
    print("\n(B) channel-magnitude ordering on the 5-peak toy (single channel open, F_0):")
    for k, v in sorted(B.items(), key=lambda kv: -kv[1]):
        print(f"    {k:>14}: {v:.2e}")
    print("\nfigures -> figures/grid_vs_shift.{pdf,png}, figures/channel_ordering.{pdf,png}")
