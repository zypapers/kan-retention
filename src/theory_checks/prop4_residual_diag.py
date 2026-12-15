"""
Diagnose the shared-frozen depth residual of Proposition 2(a): where does the <=5e-4 residual
in results/prop4_depth.json come from?

Setting (identical to prop4_dig.depth_run(seed, overlap_only=True, freeze_shared=True)):
depth-2 pykan KAN [1,2,1], tasks disjoint at the input, input layer frozen, layer-2 base and scale
frozen, plain SGD, frozen grid. The layer-2 coefficients that both tasks excite are frozen with a
gradient mask. In prop4_dig that "shared" set is the THRESHOLDED basis-granular support
(|B_c| > 1e-2, the fixed support threshold of model.basis_support), not the exact support
(B_c != 0).

Hypothesis: the residual comes only from coefficients whose basis is in the EXACT shared support
but not the thresholded one (one task excites them below the threshold, the other may excite them
strongly), so the mask leaves them trainable: task 2's sub-threshold gradient moves a basis task 1
reads strongly, or task 2's strong gradient moves a basis task 1 reads weakly.

Checks, per seed:
  (1) reproduce the stored residual with the thresholded mask (to float64 rounding: multithreaded
      CPU kernels need not be bitwise reproducible across runs);
  (2) list the leak set: exact-shared minus thresholded-shared coefficients, with each one's
      largest task-1 and task-2 basis values (the smaller of the two is <= threshold by construction);
  (3) recompute task 1's output change from the coefficient updates restricted to the leak set:
      it should equal the measured change to machine precision;
  (4) re-run with the EXACT shared support frozen: the residual should be exactly 0.0.
This is an analysis of the existing construction (no new configuration, threshold unchanged).

Run:  .venv/bin/python src/theory_checks/prop4_residual_diag.py
"""
import os, sys, json
import numpy, torch
torch.set_default_dtype(torch.float64)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "kans"))
sys.path.insert(0, os.path.dirname(__file__))
import kan
from kan.spline import B_batch
from interface import KANModel
from prop4_dig import depth_tasks, fit

THRESH = 1e-2          # the locked basis-support threshold (model.basis_support default); not tuned
SEEDS = range(8)       # the eight constructions of results/prop4_depth.json


def run(seed, mask_kind):
    """mask_kind: 'threshold' (as in prop4_dig) or 'exact'. Returns a dict of diagnostics."""
    x1, y1, x2, y2 = depth_tasks(seed)
    m = KANModel("pykan", width=[1, 2, 1], grid=10, k=3, grid_range=(-1, 1), seed=seed)
    fit(m, x1, y1)
    cp = m.channel_parameters()
    lay = m.layers[1]
    with torch.no_grad():
        h1 = m._forward(x1, capture=True)[1][1].clone()       # task-1 layer-2 inputs (fixed: layer 1 frozen)
        h2 = m._forward(x2, capture=True)[1][1].clone()
        B1 = B_batch(h1, lay.grid, k=m.k)                      # (batch, in=2, G+k)
        B2 = B_batch(h2, lay.grid, k=m.k)
    s1, s2 = (B1.abs() > THRESH).any(0), (B2.abs() > THRESH).any(0)   # thresholded supports
    e1, e2 = (B1 != 0).any(0), (B2 != 0).any(0)                       # exact supports
    shared_thr, shared_exact = s1 & s2, e1 & e2
    leak = shared_exact & ~shared_thr

    m.freeze_layer(0)
    cp["base"][1].requires_grad_(False); cp["spline_scale"][1].requires_grad_(False)
    shared = shared_thr if mask_kind == "threshold" else shared_exact
    coef = cp["spline"][1]                                     # (in=2, out=1, G+k)
    mask = (~shared).unsqueeze(1).to(coef.dtype)
    hook = coef.register_hook(lambda g: g * mask)
    with torch.no_grad():
        f1_before = m(x1).clone()
        c_before = coef.detach().clone()
    fit(m, x2, y2)
    hook.remove()
    with torch.no_grad():
        f1_after = m(x1)
        D1 = (f1_after - f1_before).pow(2).mean().item()
        dc = coef.detach() - c_before                          # (in, out, G+k)
        # task-1 output change rebuilt from the leak-set coefficient updates only
        # (layer-2 base and scale are frozen; pykan edge: mask * scale_sp * sum_c coef_c B_c)
        dc_leak = dc * leak.unsqueeze(1).to(dc.dtype)
        df_leak = torch.einsum("bic,ioc->bio", B1, dc_leak)
        df_leak = (lay.mask[None] * lay.scale_sp[None] * df_leak).sum(1)   # (batch, out)
        D1_leak = df_leak.pow(2).mean().item()
        rebuild_err = (df_leak - (f1_after - f1_before)).abs().max().item()
        moved_outside_leak_on_task1 = bool(((dc.abs().sum(1) > 0) & e1 & ~leak).any())
        leak_coefs = [dict(input=int(i), basis=int(c),
                           task1_max_basis=float(B1[:, i, c].abs().max()),
                           task2_max_basis=float(B2[:, i, c].abs().max()),
                           abs_coef_update=float(dc[i, :, c].abs().max()),
                           # task-1 drift from this coefficient's update alone
                           D1_this_coef=float(((lay.mask[None, i] * lay.scale_sp[None, i]
                                                * B1[:, i, c, None] * dc[None, i, :, c]).pow(2)).mean()))
                      for i, c in leak.nonzero().tolist()]
    return dict(seed=seed, mask=mask_kind, D1=D1, leak_coefs=leak_coefs,
                n_shared_threshold=int(shared_thr.sum()), n_shared_exact=int(shared_exact.sum()),
                n_leak=int(leak.sum()),
                D1_rebuilt_from_leak=D1_leak, rebuild_max_abs_err=rebuild_err,
                task1_excited_coef_moved_outside_leak=moved_outside_leak_on_task1)


if __name__ == "__main__":
    stored = json.load(open("results/prop4_depth.json"))["shared_frozen_residuals"]
    rows = []
    print("Shared-frozen depth residual: thresholded vs exact shared support (8 constructions)\n")
    for seed in SEEDS:
        thr, ex = run(seed, "threshold"), run(seed, "exact")
        rel = abs(thr["D1"] - stored[seed]) / max(abs(stored[seed]), 1e-300) if stored[seed] else abs(thr["D1"])
        rows.append(dict(threshold_mask=thr, exact_mask=ex, rel_diff_vs_stored=rel))
        lk = "; ".join(f"(t1 {c['task1_max_basis']:.1e}, t2 {c['task2_max_basis']:.1e}, D1 alone {c['D1_this_coef']:.1e})" for c in thr["leak_coefs"])
        print(f"seed {seed}: stored={stored[seed]:.3e} reproduced={thr['D1']:.3e} (rel diff {rel:.1e})  "
              f"exact-mask D1={ex['D1']!r}  leak-only rebuild err {thr['rebuild_max_abs_err']:.1e}\n"
              f"         leak coefs (max |B| on task 1, task 2): {lk or 'none'}")
    all_zero = all(r["exact_mask"]["D1"] == 0.0 for r in rows)
    max_rel = max(r["rel_diff_vs_stored"] for r in rows)
    all_match = max_rel < 1e-9
    max_err = max(r["threshold_mask"]["rebuild_max_abs_err"] for r in rows)
    no_other = not any(r["threshold_mask"]["task1_excited_coef_moved_outside_leak"] for r in rows)
    sub = max(min(c["task1_max_basis"], c["task2_max_basis"]) for r in rows for c in r["threshold_mask"]["leak_coefs"])
    print(f"\nreproduces stored residuals: max relative difference {max_rel:.1e}")
    print(f"every leak coefficient is sub-threshold for one task: max over leak of min(t1,t2) = {sub:.2e} <= {THRESH}")
    print(f"residual fully rebuilt from sub-threshold (leak-set) coefficients: max abs err {max_err:.1e}; "
          f"no other task-1-excited coefficient moved: {no_other}")
    print(f"exact shared support frozen -> D1 exactly 0.0 in all constructions: {all_zero}")
    out = {"check": "prop4_residual_diag", "n_seeds": len(rows), "threshold": THRESH,
           "reproduces_stored_rel_1e-9": all_match, "max_rel_diff_vs_stored": max_rel,
           "max_leak_min_basis": sub, "exact_mask_all_zero": all_zero,
           "max_rebuild_abs_err": max_err, "no_other_task1_coef_moved": no_other,
           "rows": rows,
           "provenance": {"impl": "pykan", "env": {"pykan": getattr(kan, "__version__", "0.2.8"),
                                                    "torch": torch.__version__, "numpy": numpy.__version__},
                          "config": {"width": [1, 2, 1], "grid": 10, "k": 3, "opt": "SGD lr=3e-2 steps=600",
                                     "dtype": "float64",
                                     "frozen": ["layer 1", "layer-2 base", "layer-2 spline_scale", "grid",
                                                "layer-2 shared coefficients (threshold or exact mask)"]}}}
    json.dump(out, open("results/prop4_residual_diag.json", "w"), indent=2)
    print("results -> results/prop4_residual_diag.json")
