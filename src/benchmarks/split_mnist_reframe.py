"""
Task-incremental split-MNIST: non-overlap channel share of task-1 forgetting.

Task-incremental evaluation uses separate task-specific heads. Shared efficient-kan
backbone [784, H]; 5 tasks (0/1, 2/3, 4/5, 6/7, 8/9). Channel configurations at the
same optimizer budget:
  CLOSED      = base off, spline-scale frozen, grid frozen  -> only spline-overlap open
  OPEN-STATIC = base on,  spline-scale on,     grid frozen
  OPEN        = base on,  spline-scale on,     grid updates
Metric: task-1 accuracy drop on the task's HELD-OUT official test subset (after all
5 tasks vs right after task 1). Training samples come from the official train split;
evaluation uses the full official test subset of the task's classes, identical across
seeds and configurations. Non-overlap share = (open_drop - closed_drop) / open_drop.

CPU. Run:  .venv/bin/python src/benchmarks/split_mnist_reframe.py
"""
import os, sys, json, time
import numpy as np
import torch
torch.set_default_dtype(torch.float32)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "kans"))
sys.path.insert(0, os.path.dirname(__file__))
from interface import KANModel, make_optimizer
from mnist_data import load_tasks

H, PER_TASK, EPOCHS, BS = 32, 2000, 15, 256
TASKS = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]


def accuracy(backbone, head, x, y):
    with torch.no_grad():
        return (head(backbone(x)).argmax(1) == y).float().mean().item()


def run(config, tasks, seed=0):
    m = KANModel("efficient_kan", width=[784, H], grid=5, k=3, seed=seed).to(torch.float32)
    cp = m.channel_parameters()
    if config == "closed":                               # only spline-overlap open
        with torch.no_grad():
            cp["base"][0].zero_()
        cp["base"][0].requires_grad_(False); cp["spline_scale"][0].requires_grad_(False)
    heads = [torch.nn.Linear(H, 2) for _ in TASKS]
    ce = torch.nn.CrossEntropyLoss()
    x1te, y1te = tasks[0][2], tasks[0][3]                # held-out task-1 test set
    acc1_after_task1 = None
    for t, (xt, yt, _, _) in enumerate(tasks):
        if config == "open":
            m.update_grid(xt[:256])                      # grid channel (only in the grid-on config)
        params = [p for p in m.parameters() if p.requires_grad] + list(heads[t].parameters())
        opt = torch.optim.Adam(params, lr=1e-3)
        for _ in range(EPOCHS):
            perm = torch.randperm(len(xt))
            for i in range(0, len(xt), BS):
                b = perm[i:i+BS]
                opt.zero_grad(); ce(heads[t](m(xt[b])), yt[b]).backward(); opt.step()
        if t == 0:
            acc1_after_task1 = accuracy(m, heads[0], x1te, y1te)
    acc1_final = accuracy(m, heads[0], x1te, y1te)
    return {"acc1_after_task1": acc1_after_task1, "acc1_final": acc1_final,
            "drop": acc1_after_task1 - acc1_final}


if __name__ == "__main__":
    t0 = time.time()
    res = {}
    for seed in range(5):
        tasks = load_tasks(TASKS, PER_TASK, seed)
        for cfg in ("closed", "open_static", "open"):
            r = run(cfg, tasks, seed)
            res.setdefault(cfg, []).append(r)
            print(f"seed {seed} [{cfg:12}]: task-1 test acc {r['acc1_after_task1']:.3f} -> {r['acc1_final']:.3f}  drop={r['drop']:.3f}")
    d = {c: np.array([r["drop"] for r in res[c]]) for c in res}
    def share(cfg):
        return (d[cfg].mean() - d["closed"].mean()) / d[cfg].mean() if d[cfg].mean() > 1e-6 else float("nan")
    share_static, share_grid = share("open_static"), share("open")
    os.makedirs("results", exist_ok=True)
    json.dump({"probe": "split_mnist_reframe_heldout", "H": H, "per_task": PER_TASK, "epochs": EPOCHS,
               "eval": "official MNIST test split, full per-class subset, fixed across seeds/configs",
               "seeds": len(res["closed"]),
               "drops": {c: [float(d[c].mean()), float(d[c].std())] for c in d},
               "non_overlap_share_in_regime_static_grid": float(share_static),
               "non_overlap_share_grid_on": float(share_grid), "raw": res},
              open("results/probe_split_mnist_heldout.json", "w"), indent=2)
    print(f"\ntask-1 held-out acc drop, mean±std/{len(res['closed'])} seeds:")
    print(f"  CLOSED (spline-overlap only)        : {d['closed'].mean():.4f} ± {d['closed'].std():.4f}")
    print(f"  OPEN-STATIC (base+scale, grid FROZEN): {d['open_static'].mean():.4f} ± {d['open_static'].std():.4f}")
    print(f"  OPEN (base+scale+grid updates)      : {d['open'].mean():.4f} ± {d['open'].std():.4f}")
    print(f"\nnon-overlap share (static grid) = {share_static:.2f}")
    print(f"non-overlap share (grid on)     = {share_grid:.2f}   [{time.time()-t0:.0f}s]")
