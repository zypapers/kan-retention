"""
Plasticity cost of the retention recipe.

The recipe (freeze base + scale + grid) reduces measured accuracy forgetting (see recipe.py). What does it cost
in plasticity, the accuracy on each new task when it is first learned? Compare, on
split-MNIST task-incremental, the RECIPE config (base off, scale+grid frozen) vs the
DEFAULT config (base on, scale on, grid updates), at equal budgets:
  - plasticity = mean HELD-OUT accuracy on each task right after it is learned,
  - forgetting = task-1 HELD-OUT accuracy drop after all tasks.
Training samples come from the official train split; every evaluation uses the full
official test subset of the task's classes, fixed across seeds and configurations.

Run:  .venv/bin/python src/analysis/plasticity.py
"""
import os, sys, json
import numpy as np
import torch
torch.set_default_dtype(torch.float32)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "kans"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "benchmarks"))
from interface import KANModel
from mnist_data import load_tasks

H, PER_TASK, EPOCHS, BS = 32, 2000, 15, 256
TASKS = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]


def acc(m, head, x, y):
    with torch.no_grad():
        return (head(m(x)).argmax(1) == y).float().mean().item()


def run(config, tasks, seed):
    m = KANModel("efficient_kan", width=[784, H], grid=5, k=3, seed=seed).to(torch.float32)
    cp = m.channel_parameters()
    if config == "recipe":
        with torch.no_grad():
            cp["base"][0].zero_()
        cp["base"][0].requires_grad_(False); cp["spline_scale"][0].requires_grad_(False)
    heads = [torch.nn.Linear(H, 2) for _ in TASKS]
    ce = torch.nn.CrossEntropyLoss()
    learned_acc, a1_init = [], None
    for t, (xt, yt, xte, yte) in enumerate(tasks):
        if config == "default":
            m.update_grid(xt[:256])
        params = [p for p in m.parameters() if p.requires_grad] + list(heads[t].parameters())
        opt = torch.optim.Adam(params, lr=1e-3)
        for _ in range(EPOCHS):
            perm = torch.randperm(len(xt))
            for i in range(0, len(xt), BS):
                b = perm[i:i+BS]; opt.zero_grad(); ce(heads[t](m(xt[b])), yt[b]).backward(); opt.step()
        learned_acc.append(acc(m, heads[t], xte, yte))     # plasticity: held-out acc when learned
        if t == 0:
            a1_init = learned_acc[0]
    forgetting = a1_init - acc(m, heads[0], tasks[0][2], tasks[0][3])   # held-out accuracy forgetting
    return {"plasticity": float(np.mean(learned_acc)), "forgetting": forgetting}


if __name__ == "__main__":
    res = {}
    for seed in range(5):
        tasks = load_tasks(TASKS, PER_TASK, seed)
        for cfg in ("recipe", "default"):
            res.setdefault(cfg, []).append(run(cfg, tasks, seed))
    out = {}
    for cfg in res:
        P = np.array([r["plasticity"] for r in res[cfg]]); F = np.array([r["forgetting"] for r in res[cfg]])
        out[cfg] = {"plasticity_mean": float(P.mean()), "plasticity_std": float(P.std()),
                    "forgetting_mean": float(F.mean()), "forgetting_std": float(F.std())}
    os.makedirs("results", exist_ok=True)
    json.dump({"task": "plasticity_heldout", "seeds": len(res["recipe"]),
               "eval": "official MNIST test split, full per-class subset, fixed across seeds/configs",
               "results": out},
              open("results/plasticity_heldout.json", "w"), indent=2)
    print(f"Recipe vs default (split-MNIST task-incremental, held-out), mean±std/{len(res['recipe'])} seeds:\n")
    print(f"{'config':>9} | {'plasticity (new-task acc)':>26} | {'forgetting (task-1 drop)':>26}")
    for cfg in ("recipe", "default"):
        o = out[cfg]
        print(f"{cfg:>9} | {o['plasticity_mean']:>18.4f} ± {o['plasticity_std']:.4f} | {o['forgetting_mean']:>18.4f} ± {o['forgetting_std']:.4f}")
    dp = out["default"]["plasticity_mean"] - out["recipe"]["plasticity_mean"]
    dr = out["default"]["forgetting_mean"] - out["recipe"]["forgetting_mean"]
    print(f"\nRecipe trades {dp:+.4f} plasticity for {dr:+.4f} less forgetting.")
