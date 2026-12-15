"""
Theorem 1(2) sufficiency through one optimizer property.

Property: a coordinate whose gradient is zero throughout task j and whose optimizer state is zero
at the task boundary receives no update. The sufficiency proof of Theorem 1(2) uses only this.
Plain SGD has it; so do Adam (its moments stay zero) and LBFGS with fresh history (the curvature
pairs s, y are zero on that coordinate, so the two-loop direction is zero there).

Check: depth-1 pykan KAN, frozen grid, task supports disjoint with margin >> k, base and spline scale
frozen (the same construction as theorem1_conditions.py). Task 1 is trained, then task 2 with:
  fresh SGD, fresh Adam, fresh LBFGS                     -> D_1 must be exactly 0.0
and with the property broken:
  SGD momentum carried from task 1 (nonzero state)       -> D_1 > 0
  Adam carried from task 1 (nonzero moments)              -> D_1 > 0
  AdamW with decoupled decay (update without gradient)    -> D_1 > 0
  Adam with coupled L2 decay (nonzero gradient)           -> D_1 > 0

Run:  .venv/bin/python src/theory_checks/theorem1_optimizers.py
"""
import os, sys, json
import numpy, torch
torch.set_default_dtype(torch.float64)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "kans"))
sys.path.insert(0, os.path.dirname(__file__))
import kan
from interface import KANModel
from theorem1_conditions import make_tasks

SEEDS = range(10)


def make_opt(m, kind):
    ps = [p for p in m.parameters() if p.requires_grad]
    if kind == "sgd":
        return torch.optim.SGD(ps, lr=5e-2)
    if kind == "sgd_momentum":
        return torch.optim.SGD(ps, lr=5e-2, momentum=0.9)
    if kind == "adam":
        return torch.optim.Adam(ps, lr=2e-2)
    if kind == "adam_l2":
        return torch.optim.Adam(ps, lr=2e-2, weight_decay=1e-2)
    if kind == "adamw":
        return torch.optim.AdamW(ps, lr=2e-2, weight_decay=1e-2)
    if kind == "lbfgs":
        return torch.optim.LBFGS(ps, lr=1.0, history_size=10, line_search_fn="strong_wolfe")
    raise ValueError(kind)


def train(m, opt, x, y, steps):
    for _ in range(steps):
        def closure():
            opt.zero_grad()
            loss = (m(x) - y).pow(2).mean()
            loss.backward()
            return loss
        opt.step(closure)


def run(task2_opt, carry=False, seed=0):
    (x1, y1), (x2, y2) = make_tasks(seed)
    m = KANModel("pykan", width=[1, 1], grid=10, k=3, grid_range=(-1, 1), seed=seed)
    overlap = m.support_overlap(m.basis_support(x1, 1e-2), m.basis_support(x2, 1e-2))[0]
    exact_overlap = int(((kan.spline.B_batch(x1, m.layers[0].grid, k=3) != 0).any(0)
                         & (kan.spline.B_batch(x2, m.layers[0].grid, k=3) != 0).any(0)).sum())
    m.freeze("base", "spline_scale")                 # Theorem 1(2): both scalars frozen
    opt1 = make_opt(m, task2_opt if carry else "sgd")
    steps = 50 if task2_opt == "lbfgs" else 400
    train(m, opt1, x1, y1, steps)                   # task 1
    with torch.no_grad():
        f1 = m(x1).clone()
    opt2 = opt1 if carry else make_opt(m, task2_opt)   # carried state, or fresh at the boundary
    train(m, opt2, x2, y2, steps)                   # task 2
    with torch.no_grad():
        D1 = (m(x1) - f1).pow(2).mean().item()
    return dict(D1=D1, overlap_threshold=overlap, overlap_exact=exact_overlap)


CASES = [("sgd", False, "fresh SGD", True), ("adam", False, "fresh Adam", True),
         ("lbfgs", False, "fresh LBFGS", True),
         ("sgd_momentum", True, "SGD momentum carried", False), ("adam", True, "Adam carried", False),
         ("adamw", False, "fresh AdamW, decoupled decay 1e-2", False),
         ("adam_l2", False, "fresh Adam, coupled L2 1e-2", False)]

if __name__ == "__main__":
    out, ok = {}, True
    print("Depth-1, frozen grid, disjoint supports (margin >> k), base and scale frozen.")
    print("D_1 over 10 seeds (task-1 output drift after task 2):\n")
    for kind, carry, label, expect_zero in CASES:
        rs = [run(kind, carry, s) for s in SEEDS]
        D = [r["D1"] for r in rs]
        assert all(r["overlap_exact"] == 0 for r in rs), "supports must be exactly disjoint"
        passed = all(d == 0.0 for d in D) if expect_zero else all(d > 0.0 for d in D)
        ok &= passed
        out[label] = dict(D1=D, expect_literal_zero=expect_zero, passed=passed)
        print(f"  [{'PASS' if passed else 'FAIL'}] {label:36s} max D_1={max(D):.2e}  min D_1={min(D):.2e}"
              f"  ({'exactly 0.0 expected' if expect_zero else '> 0 expected'})")
    print(f"\nall pass: {ok}")
    json.dump({"check": "theorem1_optimizers", "seeds": len(SEEDS), "all_pass": ok, "cases": out,
               "provenance": {"impl": "pykan", "env": {"pykan": getattr(kan, "__version__", "0.2.8"),
                                                        "torch": torch.__version__, "numpy": numpy.__version__},
                              "config": {"width": [1, 1], "grid": 10, "k": 3, "dtype": "float64",
                                         "frozen": ["base", "spline_scale", "grid"],
                                         "steps": "400 (LBFGS 50 outer steps)"}}},
              open("results/theorem1_optimizers.json", "w"), indent=2)
    print("results -> results/theorem1_optimizers.json")
