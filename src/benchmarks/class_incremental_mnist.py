"""
Class-incremental split-MNIST: forgetting magnitude under a shared 10-way head.

Five tasks (classes {0,1},{2,3},...,{8,9}) trained sequentially with one shared
10-way head. Configurations: closed = backbone channels off (spline-overlap
interference and shared-head loss competition remain active); open-static adds
base+scale; open adds grid updates. The closed row is a baseline, not an isolation
of the head: the protocol switch from task-incremental changes the label space and
loss competition along with the output layer. Because the accuracy metric is nearly
saturated here, these runs do not quantify the channels' incremental functional
contribution.

Metric: accuracy on task-1's classes {0,1} (argmax over all 10) on the HELD-OUT
official test subset, after all 5 tasks vs right after task 1. Training samples
come from the official train split.

Run:  .venv/bin/python src/benchmarks/class_incremental_mnist.py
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


def acc_task1(backbone, head, x, y):
    with torch.no_grad():
        return (head(backbone(x)).argmax(1) == y).float().mean().item()


def run(config, tasks, seed=0):
    m = KANModel("efficient_kan", width=[784, H], grid=5, k=3, seed=seed).to(torch.float32)
    cp = m.channel_parameters()
    if config == "closed":
        with torch.no_grad():
            cp["base"][0].zero_()
        cp["base"][0].requires_grad_(False); cp["spline_scale"][0].requires_grad_(False)
    head = torch.nn.Linear(H, 10)                     # shared 10-way head (class-incremental)
    ce = torch.nn.CrossEntropyLoss()
    x1te, y1te = tasks[0][2], tasks[0][3]             # held-out task-1 test set
    a_init = None
    for t, (xt, yt, _, _) in enumerate(tasks):
        if config == "open":
            m.update_grid(xt[:256])
        params = [p for p in m.parameters() if p.requires_grad] + list(head.parameters())
        opt = torch.optim.Adam(params, lr=1e-3)
        for _ in range(EPOCHS):
            perm = torch.randperm(len(xt))
            for i in range(0, len(xt), BS):
                b = perm[i:i+BS]; opt.zero_grad(); ce(head(m(xt[b])), yt[b]).backward(); opt.step()
        if t == 0:
            a_init = acc_task1(m, head, x1te, y1te)
    return a_init - acc_task1(m, head, x1te, y1te)


if __name__ == "__main__":
    t0 = time.time(); res = {}
    for seed in range(5):
        tasks = load_tasks(TASKS, PER_TASK, seed, ten_way=True)
        for cfg in ("closed", "open_static", "open"):
            res.setdefault(cfg, []).append(run(cfg, tasks, seed))
            print(f"seed {seed} [{cfg:12}] task-1 held-out forgetting = {res[cfg][-1]:.3f}")
    d = {c: np.array(res[c]) for c in res}
    sh = lambda c: (d[c].mean() - d["closed"].mean()) / d[c].mean() if d[c].mean() > 1e-6 else float("nan")
    json.dump({"probe": "class_incremental_mnist_heldout", "seeds": len(res["closed"]),
               "eval": "official MNIST test split, full per-class subset, fixed across seeds/configs",
               "drops": {c: [float(d[c].mean()), float(d[c].std())] for c in d},
               "backbone_nonoverlap_share_static": float(sh("open_static")),
               "backbone_nonoverlap_share_grid": float(sh("open")),
               "note": "near-complete class-incremental accuracy forgetting occurs under the shared-head protocol even with the studied non-overlap channels closed; the saturated accuracy metric cannot attribute the channels' incremental contribution here."},
              open("results/probe_class_incremental_mnist_heldout.json", "w"), indent=2)
    print(f"\nclass-incremental task-1 held-out forgetting, mean±std/{len(res['closed'])}:")
    for c in d:
        print(f"  {c:12}: {d[c].mean():.4f} ± {d[c].std():.4f}")
    print(f"(non-overlap share: static {sh('open_static'):.2f}, grid {sh('open'):.2f})   [{time.time()-t0:.0f}s]")
