"""
Theorem 1 (corrected iff) — channel-condition check: each closure clause verified in isolation.

Depth-1 KAN, plain SGD, frozen grid, task-1 and task-2 spline supports DISJOINT with margin >= k
by construction. Question: which parameter freezes are needed for exact retention (D_1 = 0) of
task 1 after training task 2?

A natural candidate condition is (a) disjoint supports + (b) base frozen. This script tests whether
that suffices, or whether the per-edge trainable spline SCALE w_s (pykan scale_sp) is an additional
coupling: a shared scalar that rescales task-1's spline even when coefficient supports are disjoint.

Prints D_1 for the 2x2 grid {base frozen/trainable} x {spline-scale frozen/trainable}.

Run:  .venv/bin/python src/theory_checks/theorem1_conditions.py
"""
import os, sys
import torch
torch.set_default_dtype(torch.float64)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "kans"))
from interface import KANModel, make_optimizer


def make_tasks(seed=0):
    g = torch.Generator().manual_seed(seed)
    # disjoint 1-D input regions, well separated (margin >> k) inside grid_range (-1,1)
    x1 = torch.linspace(-0.9, -0.6, 24).unsqueeze(1)
    x2 = torch.linspace(0.6, 0.9, 24).unsqueeze(1)
    y1 = torch.sin(6 * x1) + 0.3 * torch.randn(x1.shape, generator=g)
    y2 = torch.cos(5 * x2) + 0.3 * torch.randn(x2.shape, generator=g)
    return (x1, y1), (x2, y2)


def train(model, x, y, steps=400, lr=5e-2):
    opt = make_optimizer(model, "sgd", lr=lr, momentum=0.0, weight_decay=0.0)  # plain SGD
    for _ in range(steps):
        opt.zero_grad()
        loss = (model(x) - y).pow(2).mean()
        loss.backward()
        opt.step()   # frozen grid: we never call update_grid
    return loss.item()


def _spline_params(m):
    cp = m.channel_parameters()
    return cp["spline"][0], cp["spline_scale"][0], cp["base"][0]


def run(freeze_base, freeze_scale, impl="pykan", seed=0):
    (x1, y1), (x2, y2) = make_tasks(seed)
    m = KANModel(impl, width=[1, 1], grid=10, k=3, grid_range=(-1, 1), seed=seed)
    # sanity: supports must be disjoint for this to be a Theorem-1 instance
    s1, s2 = m.basis_support(x1, 1e-2), m.basis_support(x2, 1e-2)
    overlap = m.support_overlap(s1, s2)[0]
    A1 = s1[0].squeeze(0)                 # task-1 active basis mask (G+k,)
    if freeze_base:
        m.freeze("base")
    if freeze_scale:
        m.freeze("spline_scale")
    train(m, x1, y1)                      # learn task 1
    with torch.no_grad():
        f1_before = m(x1).clone()
        coef0, wsp0, wb0 = (p.detach().clone() for p in _spline_params(m))
    train(m, x2, y2)                      # learn task 2
    with torch.no_grad():
        f1_after = m(x1)
        coef1, wsp1, wb1 = (p.detach() for p in _spline_params(m))
    F1 = (f1_after - f1_before).pow(2).mean().item()
    # mechanistic isolation: did task-2 touch task-1's coefficients / the shared scalars?
    coef_shape = coef0.shape                       # pykan (in,out,G+k) ; eff (out,in,G+k)
    d_coefA1 = (coef1 - coef0).abs().reshape(-1, coef_shape[-1])[:, A1].max().item()
    return dict(F1=F1, overlap=overlap,
                dCoefA1=d_coefA1,                  # change in task-1's own coefficients (should be ~0)
                dScale=(wsp1 - wsp0).abs().max().item(),
                dBase=(wb1 - wb0).abs().max().item())


if __name__ == "__main__":
    print("Depth-1, plain SGD, frozen grid, DISJOINT supports (margin >> k).")
    print("Functional drift D_1 = mean (f_after - f_before)^2 on task-1 inputs:\n")
    print("dCoefA1 = max change in task-1's OWN spline coefficients (locality: should be ~0)")
    print("dScale/dBase = max change in the shared per-edge spline-scale / base weight\n")
    for impl in ("pykan", "efficient_kan"):
        print(f"[{impl}]  (support overlap should be 0)")
        for fb in (True, False):
            for fs in (True, False):
                r = run(freeze_base=fb, freeze_scale=fs, impl=impl)
                tag = f"base {'frozen' if fb else 'train'}, scale {'frozen' if fs else 'train'}"
                print(f"   {tag:28s} overlap={r['overlap']}  D_1={r['F1']:.2e}  "
                      f"dCoefA1={r['dCoefA1']:.1e}  dScale={r['dScale']:.1e}  dBase={r['dBase']:.1e}")
        print()
