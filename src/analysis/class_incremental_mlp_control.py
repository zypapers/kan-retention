"""
MLP control for the class-incremental protocol: is the large forgetting KAN-specific?

Runs the same class-incremental split-MNIST protocol as
src/benchmarks/class_incremental_mnist.py with a plain MLP backbone (same width)
and a shared 10-way head. A comparable collapse shows the large class-incremental
drop is not unique to KANs under this protocol. It does not by itself attribute
the drop to the head: the protocol differs from task-incremental in label space
and loss competition as well as the output layer.

Metric: task-1 accuracy on the HELD-OUT official test subset (training samples
from the official train split), matching the KAN runs.

Run:  .venv/bin/python src/analysis/class_incremental_mlp_control.py
"""
import os, sys, json, time
import numpy as np
import torch
torch.set_default_dtype(torch.float32)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "benchmarks"))
from mnist_data import load_tasks

H, PER_TASK, EPOCHS, BS = 32, 2000, 15, 256
TASKS = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]


def acc_task1(backbone, head, x, y):
    with torch.no_grad():
        return (head(backbone(x)).argmax(1) == y).float().mean().item()


def run(tasks, seed=0):
    torch.manual_seed(seed)
    backbone = torch.nn.Sequential(torch.nn.Linear(784, H), torch.nn.SiLU())   # MLP backbone, same width
    head = torch.nn.Linear(H, 10)                                              # shared 10-way head
    ce = torch.nn.CrossEntropyLoss()
    x1te, y1te = tasks[0][2], tasks[0][3]
    a_init = None
    for t, (xt, yt, _, _) in enumerate(tasks):
        opt = torch.optim.Adam(list(backbone.parameters()) + list(head.parameters()), lr=1e-3)
        for _ in range(EPOCHS):
            perm = torch.randperm(len(xt))
            for i in range(0, len(xt), BS):
                b = perm[i:i+BS]; opt.zero_grad(); ce(head(backbone(xt[b])), yt[b]).backward(); opt.step()
        if t == 0:
            a_init = acc_task1(backbone, head, x1te, y1te)
    return a_init - acc_task1(backbone, head, x1te, y1te)


if __name__ == "__main__":
    t0 = time.time(); F = []
    for seed in range(5):
        f = run(load_tasks(TASKS, PER_TASK, seed, ten_way=True), seed); F.append(f)
        print(f"seed {seed}: MLP class-incremental task-1 held-out forgetting = {f:.3f}")
    F = np.array(F)
    out = {"probe": "class_incremental_mlp_control_heldout", "backbone": "MLP [784,32] SiLU",
           "head": "shared 10-way", "seeds": len(F),
           "eval": "official MNIST test split, full per-class subset, fixed across seeds",
           "forgetting_mean": float(F.mean()), "forgetting_std": float(F.std()),
           "note": "same protocol as probe_class_incremental_mnist_heldout with an MLP backbone. A comparable collapse shows the large class-incremental drop is not unique to KANs under this protocol.",
           "env": {p: __import__("importlib.metadata", fromlist=["version"]).version(p) for p in ("torch", "numpy")}}
    os.makedirs("results", exist_ok=True)
    json.dump(out, open("results/probe_class_incremental_mlp_heldout.json", "w"), indent=2)
    print(f"\nMLP class-incremental task-1 held-out forgetting: {F.mean():.4f} ± {F.std():.4f}")
    print(f"[{time.time()-t0:.0f}s]  results -> results/probe_class_incremental_mlp_heldout.json")
