"""
Reproduce the decimal-addition F/Delta table (Table 1) of Rahman et al. (2026; arXiv 2511.12828)
with the original authors' released code (efficient-kan).

Runs the loop of their Synthetic_addition/Theorem_1.py (KAN([2,3,2]), grid in {10,15,20}, task pairs
(1,2)..(4,5), AdamW lr=1e-3 wd=1e-4, MSE, epochs=100, ex=5 repetitions, one optimizer across the two
tasks = no reset, support threshold t=0.0), with one difference: the original rounds each F/Delta
ratio to two decimals; this wrapper keeps full precision.

Their forgetting is F = loss(task i after training task i+1) - loss(task i when learned), with the
conventions of their code: "loss when learned" is the value their train() returns, the mean online
training loss over the final epoch (weights update between samples), and the later loss is their
evaluate() on the finished model. Their Delta = max over layers of the shared-active-B-spline fraction.

Provenance: github.com/marufur-cs/AAAI26 @ 78d8394; Synthetic_addition/{decimal_addition,Theorem_1}.py.
torchvision (imported but unused) is stubbed; tqdm disabled. CPU.

Run:  .venv/bin/python src/benchmarks/repro_2511_decimal.py <path-to-their-Synthetic_addition-dir>
"""
import os, sys, json, types, contextlib, io, importlib.machinery
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

THEIR_DIR = sys.argv[1] if len(sys.argv) > 1 else \
    os.environ.get("AAAI26_DIR", "external/AAAI26/Synthetic_addition")  # clone github.com/marufur-cs/AAAI26 here
COMMIT = "78d8394a800a9f33e49e61834b10cd951027331e"

# stub the unused torchvision imports (with a valid __spec__ so torch._dynamo can introspect it)
def _stub(name):
    m = types.ModuleType(name)
    m.__spec__ = importlib.machinery.ModuleSpec(name, loader=None)
    sys.modules[name] = m
    return m
_stub("torchvision").transforms = _stub("torchvision.transforms")

sys.path.insert(0, THEIR_DIR)
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    import decimal_addition as D   # sets up their global `tasks`, defines KAN/train/evaluate/overlap
D.tqdm = lambda it, *a, **k: it    # tqdm is installed (pykan dep); silence the progress bars

torch.manual_seed(0)


def reproduce(grids=(10, 15, 20), tasks_range=range(1, 5), ex=5, epochs=100):
    out = {}
    for grid in grids:
        for Task in tasks_range:
            F, R, OV = [], [], []
            for _ in range(ex):
                model = D.KAN([2, 3, 2], grid_size=grid)
                optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
                criterion = nn.MSELoss()
                with contextlib.redirect_stdout(io.StringIO()):
                    taskLoss1 = D.train(model, epochs, optimizer, criterion, Task)
                    s = D.compute_support_overlap(model, D.tasks[Task-1][0], D.tasks[Task][0], t=0.0)
                    D.train(model, epochs, optimizer, criterion, Task + 1)   # SAME optimizer (no reset)
                    prevTaskLoss = D.evaluate(model, epochs, optimizer, criterion, Task)
                f = prevTaskLoss - taskLoss1
                delta = float(np.max(s))
                F.append(f); OV.append(delta); R.append(f / delta if delta > 0 else float("nan"))
            out[f"grid{grid}_pair{Task}-{Task+1}"] = {
                "grid": grid, "pair": [Task, Task + 1],
                "F_mean": float(np.mean(F)), "F_std": float(np.std(F)),
                "Delta_mean": float(np.mean(OV)),
                "F_over_Delta_mean": float(np.nanmean(R)), "F_over_Delta_std": float(np.nanstd(R))}
    return out


if __name__ == "__main__":
    res = reproduce()
    os.makedirs("results", exist_ok=True)
    json.dump({"task": "repro_2511_decimal", "provenance": {"repo": "github.com/marufur-cs/AAAI26",
               "commit": COMMIT, "script": "Synthetic_addition/Theorem_1.py"},
               "config": {"model": "KAN[2,3,2] (efficient-kan)", "opt": "AdamW lr=1e-3 wd=1e-4",
                          "epochs": 100, "ex": 5, "support_threshold_t": 0.0, "optimizer_reset": False},
               "results": res}, open("results/repro_2511_decimal.json", "w"), indent=2)

    print("Reproduction of 2511.12828 Table 1 (decimal addition), their code @ 78d8394:")
    print(f"{'grid':>5} {'pair':>6} | {'F (mean±std)':>16} | {'Delta':>7} | {'F/Delta (mean±std)':>20}")
    fod = []
    for k, v in res.items():
        print(f"{v['grid']:>5} {str(v['pair']):>6} | {v['F_mean']:>7.3f} ± {v['F_std']:.3f} | "
              f"{v['Delta_mean']:>7.3f} | {v['F_over_Delta_mean']:>10.3f} ± {v['F_over_Delta_std']:.3f}")
        fod.append(v["F_over_Delta_mean"])
    fod = np.array(fod)
    print(f"\nF/Delta across all cells: mean={np.nanmean(fod):.3f}, cv(std/mean)={np.nanstd(fod)/np.nanmean(fod):.2f}")
    print("Their paper Table 1: F ~ 0.3-0.5, F/Delta ~ 0.6-0.77 (nearly constant).")
    print("results -> results/repro_2511_decimal.json")
