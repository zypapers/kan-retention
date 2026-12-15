"""
Proposition 1 (margin staircase), the m < k clause: one plain-SGD step gives D_i > 0.

Setting of Proposition 1: depth-1 pykan KAN, base and spline scale frozen, frozen grid, only the
spline coefficients trainable. Task 1 occupies one grid cell, task 2 a cell m empty cells away.
One plain-SGD step (learning rate eta) on a single task-2 sample x' with squared-error loss
L = sum_q (f_q(x') - y'_q)^2 changes output q by the exact identity

    Delta f_q(x) = -eta * g_q * sum_p (w_s^{pq})^2 * sum_c B_c(x_p) B_c(x'_p),

with g_q = dL/df_q at x' before the step. Every product B_c(x_p) B_c(x'_p) is nonnegative and the
scales enter squared, so there is no cancellation across bases or edges: if w_s != 0, g_q != 0 and a
shared basis is positive at x' and on task-1's cell, then D_1 = E_x ||Delta f(x)||^2 > 0.

Checks:
  (1) the identity, against a real pykan SGD step (max |measured - predicted|);
  (2) D_1 > 0 for every tested m < k, and D_1 = 0.0 exactly at m = k (no shared basis);
  (3) controls at m < k: all scales zero -> D_1 = 0.0; zero loss derivative (y' = f(x')) -> D_1 = 0.0;
  (4) a two-input, two-output case with negative scales on some edges (no cancellation).

Run:  .venv/bin/python src/theory_checks/prop1_one_step.py
"""
import os, sys, json
import torch
torch.set_default_dtype(torch.float64)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "kans"))
from kan.spline import B_batch
from interface import KANModel

G, LR, CI, NPTS = 10, 0.1, 3, 7


def cell_pts(c, n=NPTS, frac=0.6, rng=(-1.0, 1.0)):
    """n points inside grid cell index c (centered, spanning `frac` of the cell)."""
    h = (rng[1] - rng[0]) / G
    lo, hi = rng[0] + (c + 0.5 - frac / 2) * h, rng[0] + (c + 0.5 + frac / 2) * h
    return torch.linspace(lo, hi, n)


def one_step(k, m, d=1, n_out=1, scales=None, zero_grad=False, seed=0):
    mdl = KANModel("pykan", width=[d, n_out], grid=G, k=k, grid_range=(-1, 1), seed=seed)
    mdl.freeze("base", "spline_scale")
    layer = mdl.layers[0]
    with torch.no_grad():
        layer.coef.normal_(0.0, 0.5, generator=torch.Generator().manual_seed(seed))  # generic coefficients
        if scales is not None:
            layer.scale_sp.copy_(torch.as_tensor(scales, dtype=torch.float64).reshape(d, n_out))
    x1 = cell_pts(CI).unsqueeze(1).repeat(1, d)                    # task-1 inputs: every coordinate in cell CI
    xp = torch.full((1, d), float(cell_pts(CI + m + 1, n=1)[0]))   # one task-2 sample, m empty cells away
    with torch.no_grad():
        f1_before, fp = mdl(x1).clone(), mdl(xp).clone()
        yp = fp.clone() if zero_grad else fp + torch.linspace(0.5, 1.0, n_out).unsqueeze(0)
    g = 2.0 * (fp - yp)                                            # dL/df_q at x' before the step
    opt = torch.optim.SGD([p for p in mdl.parameters() if p.requires_grad], lr=LR)
    opt.zero_grad(); (mdl(xp) - yp).pow(2).sum().backward(); opt.step()
    with torch.no_grad():
        measured = mdl(x1) - f1_before
        B1 = B_batch(x1, layer.grid, k=k)                          # (n, d, G+k)
        Bp = B_batch(xp, layer.grid, k=k)                          # (1, d, G+k)
        prod = (B1 * Bp).sum(-1)                                   # (n, d): sum_c B_c(x_p) B_c(x'_p)
        w2 = (layer.scale_sp * layer.mask) ** 2                    # (d, n_out)
        predicted = -LR * g * (prod @ w2)                          # (n, n_out)
        shared = int(((B1.abs().sum(0) > 0) & (Bp.abs().sum(0) > 0)).sum())
    D1 = measured.pow(2).sum(1).mean().item()
    return dict(k=k, m=m, d=d, n_out=n_out, shared=shared, D1=D1,
                max_abs_identity_err=float((measured - predicted).abs().max()),
                min_prod_over_shared_edges=float(prod.min()))


def main():
    rows, ok = [], True
    for k in (1, 2, 3):
        for m in sorted({0, k - 1, k}):
            r = one_step(k, m); r["case"] = "single edge"
            r["pass"] = (r["D1"] > 0.0) if m < k else (r["D1"] == 0.0 and r["shared"] == 0)
            rows.append(r)
    for k in (1, 3):                                               # controls at m = 0 (shared bases present)
        r = one_step(k, 0, scales=[0.0]); r["case"] = "control: scale zero"; r["pass"] = r["D1"] == 0.0; rows.append(r)
        r = one_step(k, 0, zero_grad=True); r["case"] = "control: zero loss derivative"; r["pass"] = r["D1"] == 0.0; rows.append(r)
    for k in (2, 3):                                               # two inputs, two outputs, mixed-sign scales
        r = one_step(k, k - 1, d=2, n_out=2, scales=[0.8, -1.3, -0.6, 1.1]); r["case"] = "2 inputs x 2 outputs, negative scales"
        r["pass"] = r["D1"] > 0.0; rows.append(r)
    worst = max(r["max_abs_identity_err"] for r in rows)
    ok = all(r["pass"] for r in rows) and worst < 1e-12
    for r in rows:
        print(f"  [{'PASS' if r['pass'] else 'FAIL'}] {r['case']:<40} k={r['k']} m={r['m']} shared={r['shared']}"
              f"  D_1={r['D1']:.3e}  identity err={r['max_abs_identity_err']:.1e}")
    print(f"\nworst identity error {worst:.1e};  all pass: {ok}")
    os.makedirs("results", exist_ok=True)
    json.dump({"check": "prop1_one_step", "grid": G, "lr": LR, "n_task1_points": NPTS,
               "worst_identity_err": worst, "all_pass": ok, "rows": rows,
               "provenance": {"impl": "pykan", "dtype": "float64", "loss": "sum_q (f_q(x') - y'_q)^2",
                              "frozen": ["base", "spline_scale", "grid"]}},
              open("results/prop1_one_step.json", "w"), indent=2)
    print("results -> results/prop1_one_step.json")
    return ok, worst, rows


if __name__ == "__main__":
    sys.exit(0 if main()[0] else 1)
