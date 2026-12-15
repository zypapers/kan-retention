"""
Theorem 2 (zero-overlap drift law) — closed-form check per channel.

Depth-1, [1,1], disjoint supports (overlap=0), frozen grid. The spline-overlap sub-channel (i-a)
is closed; the remaining leaks form the drift law. We isolate each and check its ratio-free
closed form on task-1 inputs, where the functional drift is D_1 = E[(f_after - f_before)^2]
(equal to forgetting only at zero residual):

  base term  (w_b trainable, SGD)        D_1 = dw_b^2 * E[u^2]        [u = SiLU feature]
  scale term (w_s trainable, SGD)        D_1 = dw_s^2 * E[sigma^2]    [sigma = unscaled spline]
  decay term (base+scale frozen, AdamW)  D_1 = (1-(1-eta*lam)^steps)^2 * E[spline_comp^2]

Features u, sigma are measured directly (unit base / unit scale with the other branch zeroed),
so every prediction is defined even at zero initial scalars. Drifts (dw_b, dw_s, coefficient
decay factor rho) are read from the params. Predicted vs measured D_1 should match.

Run:  .venv/bin/python src/theory_checks/theorem2_floor.py
"""
import os, sys
import torch
torch.set_default_dtype(torch.float64)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "kans"))
from interface import KANModel, make_optimizer


def make_tasks(seed=0):
    g = torch.Generator().manual_seed(seed)
    x1 = torch.linspace(-0.9, -0.6, 24).unsqueeze(1)
    x2 = torch.linspace(0.6, 0.9, 24).unsqueeze(1)
    y1 = torch.sin(6 * x1) + 0.2 * torch.randn(x1.shape, generator=g)
    y2 = torch.cos(5 * x2) + 0.2 * torch.randn(x2.shape, generator=g)
    return (x1, y1), (x2, y2)


def fit(model, x, y, kind, lr, wd, steps):
    opt = make_optimizer(model, kind, lr=lr, weight_decay=wd)
    for _ in range(steps):
        opt.zero_grad(); (model(x) - y).pow(2).mean().backward(); opt.step()


def features(model, x):
    """Ratio-free features on x: u (unit base, spline off) and sigma (unit scale, base off)."""
    cp = model.channel_parameters()
    keys = ("base", "spline", "spline_scale")
    with torch.no_grad():
        saved = [(p, p.detach().clone()) for k in keys for p in cp[k]]
        for p in cp["spline"]: p.data.zero_()
        for p in cp["spline_scale"]: p.data.zero_()
        for p in cp["base"]: p.data.fill_(1.0)
        u = model(x).clone()
        for p, v in saved: p.data.copy_(v)
        for p in cp["base"]: p.data.zero_()
        for p in cp["spline_scale"]: p.data.fill_(1.0)
        sigma = model(x).clone()
        for p, v in saved: p.data.copy_(v)
    return u, sigma


def branch_components(model, x):
    """Return (base_comp, spline_comp) on x by zeroing the other branch's params (then restoring)."""
    cp = model.channel_parameters()
    def snap(keys): return [(p, p.detach().clone()) for k in keys for p in cp[k]]
    def zero(keys):
        for k in keys:
            for p in cp[k]:
                p.data.zero_()
    with torch.no_grad():
        saved = snap(["base", "spline", "spline_scale"])
        zero(["spline", "spline_scale"]); base = model(x).clone()          # base branch only
        for p, v in saved: p.data.copy_(v)
        zero(["base"]); spline = model(x).clone()                          # spline branch only
        for p, v in saved: p.data.copy_(v)
    return base, spline


def experiment(kind_task2, freeze, wd, steps2, lr=5e-2, seed=0, impl="pykan"):
    (x1, y1), (x2, y2) = make_tasks(seed)
    m = KANModel(impl, width=[1, 1], grid=10, k=3, grid_range=(-1, 1), seed=seed)
    overlap = m.support_overlap(m.basis_support(x1), m.basis_support(x2))[0]
    for ch in freeze:
        m.freeze(ch)
    fit(m, x1, y1, "sgd", lr, 0.0, 400)                       # learn task 1 (config fixed across tasks)
    base_c, spline_c = branch_components(m, x1)
    u, sigma = features(m, x1)
    with torch.no_grad():
        f_before = m(x1).clone()
        cp = m.channel_parameters()
        wb0 = cp["base"][0].detach().clone(); ws0 = cp["spline_scale"][0].detach().clone()
        coef0 = cp["spline"][0].detach().clone()
    fit(m, x2, y2, kind_task2, lr, wd, steps2)                # learn task 2
    with torch.no_grad():
        f_after = m(x1)
        wb1 = cp["base"][0]; ws1 = cp["spline_scale"][0]; coef1 = cp["spline"][0]
    F_meas = (f_after - f_before).pow(2).mean().item()
    return dict(overlap=overlap, F=F_meas,
                base=base_c, spline=spline_c, u=u, sigma=sigma,
                dwb=(wb1 - wb0), wb0=wb0, dws=(ws1 - ws0), ws0=ws0, coef0=coef0, coef1=coef1)


def report():
    print("Depth-1 [1,1], Delta=0 (overlap=0), frozen grid.  D_1 = E[(f_after-f_before)^2] on task-1 inputs.\n")

    # --- base term: w_b trainable, scale frozen, plain SGD (no decay) ---
    r = experiment(kind_task2="sgd", freeze=["spline_scale"], wd=0.0, steps2=400)
    E_u2 = r["u"].pow(2).mean().item()
    pred = r["dwb"].pow(2).mean().item() * E_u2                      # dw_b^2 * E[u^2], ratio-free
    print(f"[base ] overlap={r['overlap']}  D_1={r['F']:.4e}   pred=dwb^2*E[u^2]={pred:.4e}   ratio={r['F']/pred:.3f}")

    # --- scale term (i-b): w_s trainable, base frozen, plain SGD ---
    r = experiment(kind_task2="sgd", freeze=["base"], wd=0.0, steps2=400)
    E_sig2 = r["sigma"].pow(2).mean().item()
    pred = r["dws"].pow(2).mean().item() * E_sig2                    # dw_s^2 * E[sigma^2], ratio-free
    print(f"[scale] overlap={r['overlap']}  D_1={r['F']:.4e}   pred=dws^2*E[sigma^2]={pred:.4e}   ratio={r['F']/pred:.3f}")

    # --- decay term: base+scale frozen, AdamW(lambda); task-1 coeffs decay ---
    print("\n[decay] base+scale frozen, AdamW.  pred D_1 = (1-(1-eta*lam)^steps)^2 * E[spline^2]")
    lr = 5e-2
    for lam in (0.0, 1e-2, 1e-1, 1.0):
        for steps in (100, 400):
            r = experiment(kind_task2="adamw", freeze=["base", "spline_scale"], wd=lam, steps2=steps, lr=lr)
            E_sp2 = r["spline"].pow(2).mean().item()
            rho = 1.0 - (1.0 - lr * lam) ** steps
            pred = rho ** 2 * E_sp2
            ratio = (r["F"] / pred) if pred > 0 else float("nan")
            print(f"   lam={lam:<5} steps={steps:<4} D_1={r['F']:.4e}  pred={pred:.4e}  ratio={ratio:.3f}")


if __name__ == "__main__":
    report()
