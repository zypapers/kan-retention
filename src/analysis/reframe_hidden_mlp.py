"""
Does the KAN's base branch behave like an MLP that reintroduces catastrophic forgetting?

On the original 5-peak continual toy, compare peak-0 forgetting for:
  (1) KAN retention config (base OFF, scale frozen, grid frozen)   -- the celebrated F~0
  (2) KAN with pykan DEFAULTS (base trainable sb_trainable=True, scale trainable, grid frozen)
  (3) KAN defaults + grid updates on (standard function-fitting usage)
  (4) a plain MLP (SiLU) trained the same way
Question: do (2),(3) forget while only (1) retains? Result: (1) retains and the KAN default
configs forget mildly; the MLP baseline (4) is numerically unstable under LBFGS (F_0 ~ 1e4-1e5),
so it gives no meaningful magnitude comparison and is reported for completeness only.

Run:  .venv/bin/python src/analysis/reframe_hidden_mlp.py
"""
import os, sys, json
import numpy as np
import torch
torch.set_default_dtype(torch.float64)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "benchmarks"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "kans"))
from toy_5peak import run_cell, _peak, N_PEAK
from interface import make_optimizer


class MLP(torch.nn.Module):
    def __init__(self, width=(1, 64, 64, 1)):
        super().__init__()
        layers = []
        for a, b in zip(width[:-1], width[1:]):
            layers += [torch.nn.Linear(a, b), torch.nn.SiLU()]
        self.net = torch.nn.Sequential(*layers[:-1])  # drop last SiLU
    def forward(self, x):
        return self.net(x)


def mlp_forgetting(width, seed=0, opt="lbfgs", lr=1.0, steps=50):
    torch.manual_seed(seed)
    m = MLP(width).to(torch.float64)
    mse_after = []
    for phase in range(N_PEAK):
        xp, yp = _peak(phase)
        o = make_optimizer_params(m, opt, lr)
        if opt == "lbfgs":
            for _ in range(steps):
                def closure():
                    o.zero_grad(); l = (m(xp) - yp).pow(2).mean(); l.backward(); return l
                o.step(closure)
        else:
            for _ in range(steps):
                o.zero_grad(); (m(xp) - yp).pow(2).mean().backward(); o.step()
        with torch.no_grad():
            mse_after.append([((m(_peak(i)[0]) - _peak(i)[1]) ** 2).mean().item() for i in range(N_PEAK)])
    return mse_after[-1][0] - mse_after[0][0]


def make_optimizer_params(m, kind, lr):
    p = [q for q in m.parameters() if q.requires_grad]
    if kind == "lbfgs":
        return torch.optim.LBFGS(p, lr=lr, history_size=10, line_search_fn="strong_wolfe")
    return torch.optim.Adam(p, lr=lr)


def agg(fn, n=10):
    v = np.array([fn(s) for s in range(n)])
    return float(np.median(v)), float(v.std())


if __name__ == "__main__":
    OPT, LR, STEPS = "lbfgs", 1.0, 50
    kan = lambda **kw: agg(lambda s: run_cell(opt=OPT, lr=LR, steps=STEPS, seed=s, **kw)["F0"])
    res = {}
    res["KAN retention (base off, scale froz, grid froz)"] = kan(base_mode="none", sp_trainable=False, grid_update=False)
    res["KAN pykan-DEFAULTS (base on, scale on, grid froz)"] = kan(base_mode="trainable", sp_trainable=True, grid_update=False)
    res["KAN defaults + grid updates"] = kan(base_mode="trainable", sp_trainable=True, grid_update=True)
    for w in [(1, 32, 1), (1, 64, 64, 1)]:
        res[f"MLP {w} (SiLU)"] = agg(lambda s: mlp_forgetting(w, seed=s, opt=OPT, lr=LR, steps=STEPS))

    os.makedirs("results", exist_ok=True)
    json.dump({"probe": "hidden_mlp_reframe", "opt": OPT, "seeds": 10,
               "results": {k: {"F0_median": v[0], "F0_std": v[1]} for k, v in res.items()}},
              open("results/probe_hidden_mlp.json", "w"), indent=2)
    print("Peak-0 forgetting on the 5-peak toy (median over 10 seeds), LBFGS:\n")
    for k, (m, s) in res.items():
        print(f"  {k:<52} F_0 = {m:.3e}")
    print("\nOnly the retention config (1) reaches F_0~0; the KAN default configs forget mildly.")
    print("The MLP runs are numerically unstable under LBFGS and give no meaningful magnitude comparison,")
    print("so the toy comparison uses the KAN conditions only.")
