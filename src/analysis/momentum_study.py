"""
Optimizer momentum sub-channel (carried optimizer state).

The channel-existence grid used a fresh optimizer per phase, so the optimizer forgetting there
was weight decay only (Adam/LBFGS gave ≈0 with reset state). Here we test the other optimizer sub-channel:
cross-task momentum/history carryover, by using ONE optimizer across all 5 tasks (reset=False), with
NO weight decay (wd=0), everything else closed (base off, scale frozen, grid frozen). This runs on the
five-peak toy (small boundary overlap, not strict Delta=0; the strict-Delta=0 decay check is theorem2_floor.py). If a
carried momentum buffer / LBFGS history drifts the earlier-peak coefficients above the common small-overlap baseline, F_0 > 0.

Contrast: reset=True (per-phase, fresh state) vs reset=False (one optimizer across tasks). Honest
outcome either way — if the toy shows no momentum forgetting, channel (iii) rests on decay here.

Run:  .venv/bin/python src/analysis/momentum_study.py
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "benchmarks"))
from toy_5peak import run_cell

SEEDS = list(range(10))
# (label, opt, lr, steps, momentum) — wd=0 throughout to isolate momentum from decay
CFGS = [("sgd (mom=0)", "sgd", 0.5, 500, 0.0),
        ("sgd (mom=0.9)", "sgd", 0.5, 500, 0.9),
        ("adam", "adam", 0.02, 500, 0.0),
        ("lbfgs", "lbfgs", 1.0, 50, 0.0)]


def cell(opt, lr, steps, momentum, reset):
    F = np.array([run_cell(base_mode="none", sp_trainable=False, opt=opt, grid_update=False,
                           wd=0.0, lr=lr, steps=steps, momentum=momentum, reset=reset, seed=s)["F0"]
                  for s in SEEDS])
    return {"median": float(np.median(F)), "max": float(F.max()), "per_seed": F.tolist()}


if __name__ == "__main__":
    out = {}
    print("Optimizer momentum sub-channel (five-peak toy, wd=0, base off, scale+grid frozen). F_0 median [max] over 10 seeds:")
    print(f"{'optimizer':>16} | {'reset (per-phase)':>22} | {'no-reset (carry)':>22}")
    for label, opt, lr, steps, mom in CFGS:
        r = cell(opt, lr, steps, mom, reset=True)
        c = cell(opt, lr, steps, mom, reset=False)
        out[label] = {"reset": r, "carry": c}
        print(f"{label:>16} | {r['median']:>10.1e} [max {r['max']:.0e}] | {c['median']:>10.1e} [max {c['max']:.0e}]")

    os.makedirs("results", exist_ok=True)
    json.dump({"task": "momentum_study", "seeds": len(SEEDS),
               "note": "wd=0 throughout; reset=True per-phase optimizer, reset=False one optimizer across tasks",
               "results": out}, open("results/momentum_study.json", "w"), indent=2)

    # Summary (Supplement B.1). F_0 is peak-0 LOSS forgetting; the residual e_i is not measured here.
    print("\nCarried state: median F_0, and every seed whose F_0 exceeds 1e-3:")
    for k in out:
        c = out[k]["carry"]["per_seed"]
        big = sorted(x for x in c if x > 1e-3)
        extra = f"; {len(big)} of {len(c)} seeds exceed 1e-3 ({', '.join(f'{x:.1f}' for x in big)})" if big else ""
        print(f"  {k:>16}: median {out[k]['carry']['median']:.1e}{extra}")
    print("results -> results/momentum_study.json")
