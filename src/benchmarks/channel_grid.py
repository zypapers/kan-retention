"""
Channel-existence grid on the original 5-peak toy (grid=200, k=3).

The five peaks touch at their boundaries (margin m=0), so adjacent tasks share a small
boundary overlap: measure_overlap() records the active-basis and shared-basis counts, which
this script stores in the result JSON. The overlap is benign (the shared boundary carries a
near-zero target both tasks agree on), so the all-non-overlap-closed baseline still retains
to a numerically negligible floor, and the factorial measures the drift each non-overlap channel adds
above that small-overlap baseline. Strict zero-overlap validation lives in the separated-task
checks (theorem1_conditions.py, theorem2_floor.py, margin_staircase.py).

Factorial design (not one-at-a-time), so optimizer effects are separable from base effects:
    base ∈ {none, trainable} × spline-scale ∈ {frozen, trainable}
        × optimizer ∈ {sgd, adam, adamw(wd=0.01), lbfgs} × grid ∈ {frozen, updates}
10 seeds each. Headline metric: F_0 = forgetting of the earliest peak after all 5 phases
(mean ± std). Optimizers use a fresh instance per phase (matching the original .fit-per-phase);
this tests weight-decay (AdamW) but NOT cross-task momentum carryover (that needs a single
optimizer across tasks — studied separately in momentum_study.py).

Standard budgets, fixed across all cells and chosen in advance (not tuned to this test):
    lbfgs: lr=1.0 steps=50 ;  sgd: lr=0.5 steps=500 ;  adam/adamw: lr=0.02 steps=500 ; wd(adamw)=0.01

Run:  .venv/bin/python src/benchmarks/channel_grid.py
"""
import os, sys, json, itertools
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "kans"))
from toy_5peak import run_cell, _peak, N_PEAK
from interface import KANModel


def measure_overlap(t=1e-2):
    """Active-basis count per peak and shared-basis count between adjacent peaks, at grid=200, k=3.
    Adjacent peaks touch (margin m=0), so Proposition 1 predicts max(k-m,0)=3 shared bases."""
    m = KANModel("pykan", width=[1, 1], grid=200, k=3, grid_range=(-1, 1), seed=0)
    active = [set(np.where(m.basis_support(_peak(i)[0], t=t)[0].numpy().reshape(-1))[0].tolist())
              for i in range(N_PEAK)]
    return {"support_threshold": t,
            "active_bases_per_peak": [len(a) for a in active],
            "adjacent_shared_bases": [len(active[i] & active[i + 1]) for i in range(N_PEAK - 1)]}

SEEDS = list(range(10))
OPT = {"sgd": dict(lr=0.5, steps=500, wd=0.0),
       "adam": dict(lr=0.02, steps=500, wd=0.0),
       "adamw": dict(lr=0.02, steps=500, wd=0.01),
       "lbfgs": dict(lr=1.0, steps=50, wd=0.0)}


def cfg_key(base, sp, opt, grid):
    return f"base={base},sp={'T' if sp else 'F'},opt={opt},grid={'upd' if grid else 'froz'}"


def run_config(base, sp, opt, grid):
    o = OPT[opt]
    F0, traj = [], []
    for s in SEEDS:
        r = run_cell(base_mode=base, sp_trainable=sp, opt=opt, grid_update=grid,
                     wd=o["wd"], lr=o["lr"], steps=o["steps"], seed=s)
        F0.append(r["F0"]); traj.append(r["F0_traj"])
    F0 = np.array(F0); traj = np.array(traj)
    return {"F0_mean": float(F0.mean()), "F0_std": float(F0.std()),
            "F0_traj_mean": traj.mean(0).tolist()}


if __name__ == "__main__":
    grid = {}
    for base, sp, opt, gu in itertools.product(["none", "trainable"], [False, True],
                                               ["sgd", "adam", "adamw", "lbfgs"], [False, True]):
        grid[cfg_key(base, sp, opt, gu)] = run_config(base, sp, opt, gu)

    overlap = measure_overlap()
    os.makedirs("results", exist_ok=True)
    with open("results/channel_grid.json", "w") as f:
        json.dump({"task": "channel_existence_grid", "seeds": len(SEEDS), "opt_budgets": OPT,
                   "metric": "F_0 = peak-0 forgetting after 5 phases (mean±std over seeds)",
                   "five_peak_overlap": overlap,
                   "grid": grid}, f, indent=2)
    print(f"five-peak overlap (grid=200,k=3): {overlap['active_bases_per_peak'][0]} active bases/peak, "
          f"adjacent shared = {overlap['adjacent_shared_bases']} (m=0 boundary overlap)")

    def g(k): return grid[k]["F0_mean"], grid[k]["F0_std"]
    base_closed = cfg_key("none", False, "sgd", False)
    print(f"\n=== channel-existence grid ({len(SEEDS)} seeds) ===")
    print(f"All non-overlap channels closed [{base_closed}]:  F_0 = {g(base_closed)[0]:.2e} ± {g(base_closed)[1]:.1e}\n")
    print("One additional non-overlap channel opened:")
    for name, k in [("base (ii)      ", cfg_key("trainable", False, "sgd", False)),
                    ("scale (i-b)    ", cfg_key("none", True, "sgd", False)),
                    ("optimizer-Adam ", cfg_key("none", False, "adam", False)),
                    ("optimizer-AdamW", cfg_key("none", False, "adamw", False)),
                    ("optimizer-LBFGS", cfg_key("none", False, "lbfgs", False)),
                    ("grid (iv)      ", cfg_key("none", False, "sgd", True))]:
        m, s = g(k); print(f"   {name}: F_0 = {m:.2e} ± {s:.1e}   traj={[f'{v:.1e}' for v in grid[k]['F0_traj_mean']]}")
    all_open = cfg_key("trainable", True, "adamw", True)
    print(f"\nALL open [{all_open}]:  F_0 = {g(all_open)[0]:.2e} ± {g(all_open)[1]:.1e}")

    print("\nFull grid sorted by F_0 (mean):")
    for k, v in sorted(grid.items(), key=lambda kv: -kv[1]["F0_mean"]):
        print(f"   F_0={v['F0_mean']:.2e} ± {v['F0_std']:.1e}   {k}")
    print("\nresults -> results/channel_grid.json")
