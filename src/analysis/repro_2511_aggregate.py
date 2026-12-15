"""
Aggregate + robustness for the decimal-addition reproduction of Rahman et al. (2026; arXiv 2511.12828).

Writes, into a single results JSON, the numbers that Section 8.6 of the paper cites:
  (a) F range, Delta range, and F/Delta coefficient-of-variation across the 12 pairwise cells
      (read from the faithful repro JSON results/repro_2511_decimal.json),
  (b) epoch-robustness: grid-10 pair (1,2) F at epochs in {100, 300, 1000},
  (c) lr-robustness:    grid-10 pair (1,2) F at lr in {1e-3, 3e-3, 1e-2, 3e-2},
  (d) cumulative-over-all-tasks: grid-10, one optimizer across tasks 1..5, task-1 forgetting.

Runs THEIR released code (efficient-kan, github.com/marufur-cs/AAAI26 @ 78d8394), same stubbing
as src/benchmarks/repro_2511_decimal.py. Deterministic (torch.manual_seed(0)). CPU, minutes-scale.
F follows the same convention as repro_2511_decimal.py (the loss when learned is the value their
train() returns, the mean online training loss over the final epoch).
It does not overwrite results/repro_2511_decimal.json; it writes a separate aggregate JSON.

Run:  .venv/bin/python src/analysis/repro_2511_aggregate.py [path-to-their-Synthetic_addition-dir]
"""
import os, sys, json, types, contextlib, io, importlib.machinery, importlib.metadata as ilm
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

THEIR_DIR = sys.argv[1] if len(sys.argv) > 1 else \
    os.environ.get("AAAI26_DIR", "external/AAAI26/Synthetic_addition")  # clone github.com/marufur-cs/AAAI26 here
COMMIT = "78d8394a800a9f33e49e61834b10cd951027331e"
RAW_JSON = "results/repro_2511_decimal.json"


def _stub(name):
    m = types.ModuleType(name)
    m.__spec__ = importlib.machinery.ModuleSpec(name, loader=None)
    sys.modules[name] = m
    return m


_stub("torchvision").transforms = _stub("torchvision.transforms")
sys.path.insert(0, THEIR_DIR)
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    import decimal_addition as D
D.tqdm = lambda it, *a, **k: it


def _F_pair(grid, Task, epochs, lr, ex=5):
    """Their pairwise forgetting: loss(task i after training i+1) - loss(task i when learned)."""
    F = []
    for _ in range(ex):
        model = D.KAN([2, 3, 2], grid_size=grid)
        opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        crit = nn.MSELoss()
        with contextlib.redirect_stdout(io.StringIO()):
            tl1 = D.train(model, epochs, opt, crit, Task)
            D.train(model, epochs, opt, crit, Task + 1)          # same optimizer, no reset
            prev = D.evaluate(model, epochs, opt, crit, Task)
        F.append(prev - tl1)
    return float(np.mean(F)), float(np.std(F))


def _F_cumulative(grid, epochs, lr=1e-3, ex=5):
    """Task-1 forgetting after sequentially training tasks 1..5 with ONE optimizer (no reset)."""
    F = []
    for _ in range(ex):
        model = D.KAN([2, 3, 2], grid_size=grid)
        opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        crit = nn.MSELoss()
        with contextlib.redirect_stdout(io.StringIO()):
            tl1 = D.train(model, epochs, opt, crit, 1)
            for T in (2, 3, 4, 5):
                D.train(model, epochs, opt, crit, T)
            prev = D.evaluate(model, epochs, opt, crit, 1)
        F.append(prev - tl1)
    return float(np.mean(F)), float(np.std(F))


if __name__ == "__main__":
    torch.manual_seed(0)

    # (a) aggregate the faithful pairwise repro JSON
    raw = json.load(open(RAW_JSON))["results"]
    Fm = np.array([c["F_mean"] for c in raw.values()])
    Dm = np.array([c["Delta_mean"] for c in raw.values()])
    FoD = np.array([c["F_over_Delta_mean"] for c in raw.values()])
    agg = {
        "n_cells": len(raw),
        "F_min": float(Fm.min()), "F_max": float(Fm.max()),
        "Delta_min": float(Dm.min()), "Delta_max": float(Dm.max()),
        "F_over_Delta_mean": float(FoD.mean()),
        "F_over_Delta_cv": float(FoD.std() / FoD.mean()),
    }

    # (b) epoch robustness, (c) lr robustness, (d) cumulative
    epochs_robust = {str(e): dict(zip(("F_mean", "F_std"), _F_pair(10, 1, e, 1e-3)))
                     for e in (100, 300, 1000)}
    lr_robust = {f"{lr:g}": dict(zip(("F_mean", "F_std"), _F_pair(10, 1, 100, lr)))
                 for lr in (1e-3, 3e-3, 1e-2, 3e-2)}
    cum_mean, cum_std = _F_cumulative(10, 100)

    env = {p: ilm.version(p) for p in ("pykan", "torch", "numpy")}
    out = {
        "task": "repro_2511_aggregate",
        "provenance": {"their_repo": "github.com/marufur-cs/AAAI26", "their_commit": COMMIT,
                       "their_script": "Synthetic_addition/decimal_addition.py",
                       "reads": RAW_JSON, "env": env},
        "config": {"model": "KAN[2,3,2] (efficient-kan)", "opt": "AdamW wd=1e-4",
                   "ex": 5, "seed": 0, "cell": "grid10 pair(1,2) for robustness"},
        "pairwise_aggregate": agg,
        "epoch_robustness_grid10_pair12": epochs_robust,
        "lr_robustness_grid10_pair12": lr_robust,
        "cumulative_grid10_task1_after_all5": {"F_mean": cum_mean, "F_std": cum_std},
    }
    os.makedirs("results", exist_ok=True)
    json.dump(out, open("results/repro_2511_aggregate.json", "w"), indent=2)

    print("2511.12828 decimal reproduction — aggregate + robustness (their code @ 78d8394):")
    print(f"  pairwise: F in [{agg['F_min']:.3f}, {agg['F_max']:.3f}], "
          f"Delta in [{agg['Delta_min']:.3f}, {agg['Delta_max']:.3f}], "
          f"F/Delta CV = {agg['F_over_Delta_cv']:.2f}")
    print("  epoch robustness (grid10 pair(1,2), F mean+/-std):")
    for e, v in epochs_robust.items():
        print(f"    {e:>4} epochs: {v['F_mean']:.3f} +/- {v['F_std']:.3f}")
    print("  lr robustness (grid10 pair(1,2), 100 epochs):")
    for lr, v in lr_robust.items():
        print(f"    lr={lr:>6}: {v['F_mean']:.3f} +/- {v['F_std']:.3f}")
    print(f"  cumulative (grid10, task-1 after all 5 tasks): {cum_mean:.3f} +/- {cum_std:.3f}")
    print(f"  env: {env}")
    print("  results -> results/repro_2511_aggregate.json")
