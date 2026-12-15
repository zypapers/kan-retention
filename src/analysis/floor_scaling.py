"""
Drift scaling: fit Theorem 2's decay form over steps x lambda, + drift-vs-steps figure.

At Delta=0 the decay term of the drift law is a closed form: D_decay = (1-(1-eta*lam)^steps)^2 * E[spline^2]
(verified to ratio 1.0 in theorem2_floor.py). Here we sweep steps x lambda, confirm the measured
drift tracks the closed form over the full range (report max relative error), and plot it.
The base/scale terms are decompositions F = drift^2 * E[branch^2] (also verified); reported in a table.

Run:  .venv/bin/python src/analysis/floor_scaling.py
"""
import os, sys, json
import numpy as np
import torch
torch.set_default_dtype(torch.float64)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "theory_checks"))
import theorem2_floor as t2

LR = 5e-2
LAMBDAS = [1e-3, 1e-2, 1e-1]
STEPS = [50, 100, 200, 400, 800]


def decay_point(lam, steps):
    r = t2.experiment("adamw", freeze=["base", "spline_scale"], wd=lam, steps2=steps, lr=LR)
    Espline = r["spline"].pow(2).mean().item()
    pred = (1 - (1 - LR * lam) ** steps) ** 2 * Espline
    return r["F"], pred


def figure(data):
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42  # TrueType, not Type 3 (AAAI requirement)
    import matplotlib.pyplot as plt
    WONG = {1e-3: "#0072B2", 1e-2: "#E69F00", 1e-1: "#009E73"}
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    for lam in LAMBDAS:
        meas = [data[f"{lam}_{s}"]["F"] for s in STEPS]
        pred = [data[f"{lam}_{s}"]["pred"] for s in STEPS]
        ax.plot(STEPS, pred, "-", color=WONG[lam], lw=1.2, label=f"$\\lambda$={lam:g}")
        ax.plot(STEPS, meas, "o", color=WONG[lam], ms=5, mfc="none")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("steps (task-2 training)", fontsize=7)
    ax.set_ylabel("decay-channel drift $D$", fontsize=7)
    ax.tick_params(labelsize=6)
    ax.legend(fontsize=6, frameon=False, loc="lower right",
              handlelength=1.2, labelspacing=0.2, borderaxespad=0.2)
    fig.tight_layout()
    os.makedirs("figures", exist_ok=True)
    fig.savefig("figures/floor_vs_steps.pdf", bbox_inches="tight")
    fig.savefig("figures/floor_vs_steps.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    data, worst = {}, 0.0
    for lam in LAMBDAS:
        for s in STEPS:
            F, pred = decay_point(lam, s)
            data[f"{lam}_{s}"] = {"lam": lam, "steps": s, "F": F, "pred": pred}
            if pred > 0:
                worst = max(worst, abs(F / pred - 1))
    figure(data)
    os.makedirs("results", exist_ok=True)
    json.dump({"task": "floor_scaling", "lr": LR, "worst_rel_err": worst, "data": data},
              open("results/floor_scaling.json", "w"), indent=2)

    print("Decay-channel drift: measured vs Theorem-2 closed form (1-(1-eta*lam)^steps)^2 * E[spline^2]")
    print(f"{'lambda':>8} {'steps':>6} {'D_measured':>12} {'D_predicted':>12} {'rel_err':>9}")
    for lam in LAMBDAS:
        for s in STEPS:
            d = data[f"{lam}_{s}"]
            print(f"{lam:>8g} {s:>6} {d['F']:>12.4e} {d['pred']:>12.4e} {abs(d['F']/d['pred']-1) if d['pred']>0 else 0:>9.1e}")
    print(f"\nWorst relative error across the whole sweep: {worst:.2e}")
    print("=> Theorem 2's drift law holds across steps x lambda." if worst < 1e-3 else "=> MISMATCH — investigate.")
    print("figures -> figures/floor_vs_steps.{pdf,png};  results -> results/floor_scaling.json")
