"""
Full validation of Theorem 2's Eq. (3) at Delta=0 — ALL non-overlap channels open at once,
including the base-spline cross term (which the isolated-channel checks in theorem2_floor.py
do not exercise).

Depth-1 [1,1], overlap=0, frozen grid. Task 2 trained with base AND scale trainable AND AdamW
weight decay, so base drift, scale drift, and coefficient decay act together. We compare the
measured functional drift D_1 = E[(f_after - f_before)^2] on task-1 inputs to the theorem's
ratio-free closed form
    Delta f_i = dwb * u + beta * sigma_i,     beta = rho * ws_plus - ws_minus,
    D_1 = dwb^2 E[u^2] + beta^2 E[sigma^2] + 2 dwb beta E[u sigma],
with u the unit-base feature, sigma_i the unscaled pre-task-2 spline, and
rho = (1 - lr*lam)^steps. The form is well defined even at ws_minus = 0 or wb = 0.
The cross term is reported separately (its sign can go either way).

Run:  .venv/bin/python src/analysis/floor_full_eq3.py
"""
import os, sys, json
import numpy as np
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


def full_cell(lam, steps, lr=5e-2, seed=0):
    (x1, y1), (x2, y2) = make_tasks(seed)
    m = KANModel("pykan", width=[1, 1], grid=10, k=3, grid_range=(-1, 1), seed=seed)
    overlap = m.support_overlap(m.basis_support(x1), m.basis_support(x2))[0]
    # learn task 1 (no channel frozen: base + scale both trainable)
    opt = make_optimizer(m, "sgd", lr=lr, weight_decay=0.0)
    for _ in range(400):
        opt.zero_grad(); (m(x1) - y1).pow(2).mean().backward(); opt.step()
    u, sigma = features(m, x1)                      # pre-task-2 features (frozen grid)
    cp = m.channel_parameters()
    with torch.no_grad():
        f_before = m(x1).clone()
        wb0 = cp["base"][0].detach().clone().item()
        ws0 = cp["spline_scale"][0].detach().clone().item()
    # learn task 2 with ALL channels open: base+scale trainable, AdamW decay
    opt = make_optimizer(m, "adamw", lr=lr, weight_decay=lam)
    for _ in range(steps):
        opt.zero_grad(); (m(x2) - y2).pow(2).mean().backward(); opt.step()
    with torch.no_grad():
        f_after = m(x1)
        wb1 = cp["base"][0].item(); ws1 = cp["spline_scale"][0].item()
    D_meas = (f_after - f_before).pow(2).mean().item()
    rho = (1.0 - lr * lam) ** steps
    dwb = wb1 - wb0
    beta = rho * ws1 - ws0                          # ratio-free; defined even at ws0 = 0
    E_u2 = u.pow(2).mean().item(); E_s2 = sigma.pow(2).mean().item()
    E_us = (u * sigma).mean().item()
    t_base, t_scale, t_cross = dwb ** 2 * E_u2, beta ** 2 * E_s2, 2 * dwb * beta * E_us
    pred = t_base + t_scale + t_cross
    return {"lam": lam, "steps": steps, "overlap": int(overlap), "D_meas": D_meas, "D_pred": pred,
            "rel_err": abs(D_meas - pred) / pred if pred > 0 else float("nan"),
            "term_base": t_base, "term_scale": t_scale, "term_cross": t_cross,
            "beta": beta, "dwb": dwb, "rho": rho}


if __name__ == "__main__":
    cells = [full_cell(lam, steps) for lam in (1e-2, 1e-1) for steps in (100, 400)]
    worst = max(c["rel_err"] for c in cells)
    any_neg_cross = any(c["term_cross"] < 0 for c in cells)
    out = {"task": "floor_full_eq3_v2", "impl": "pykan", "dtype": "float64",
           "note": "full Theorem-2 Eq.(3) at Delta=0 in the theorem's ratio-free form (dwb, beta=rho*ws+ - ws-), all non-overlap channels open at once; includes the base-spline cross term. D_i is the functional drift; it equals forgetting only at zero residual.",
           "worst_rel_err": worst, "cross_term_can_be_negative": any_neg_cross, "cells": cells,
           "env": {p: __import__("importlib.metadata", fromlist=["version"]).version(p) for p in ("pykan", "torch", "numpy")}}
    os.makedirs("results", exist_ok=True)
    json.dump(out, open("results/floor_full_eq3_v2.json", "w"), indent=2)
    print("Full Eq.(3) validation at Delta=0 (ratio-free form, all channels open, pykan, float64):\n")
    print(f"{'lam':>6} {'steps':>6} | {'D_meas':>12} {'D_pred':>12} {'rel_err':>10} | {'base':>10} {'scale':>10} {'cross':>11}")
    for c in cells:
        print(f"{c['lam']:>6} {c['steps']:>6} | {c['D_meas']:>12.4e} {c['D_pred']:>12.4e} {c['rel_err']:>10.1e} | "
              f"{c['term_base']:>10.2e} {c['term_scale']:>10.2e} {c['term_cross']:>+11.2e}")
    print(f"\nworst relative error = {worst:.1e};  cross term goes negative in some cells = {any_neg_cross}")
    print("results -> results/floor_full_eq3_v2.json")
