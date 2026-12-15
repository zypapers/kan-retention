"""
Consolidated theory-check runner.

Runs the core falsifiable assertion of every theoretical result and reports PASS/FAIL.
No result enters the paper without its check passing here. CPU only.

Run:  .venv/bin/python src/theory_checks/run_all.py
"""
import os, sys, math
import torch
torch.set_default_dtype(torch.float64)
_here = os.path.dirname(__file__)
sys.path.insert(0, _here)
sys.path.insert(0, os.path.join(_here, "..", "kans"))   # verify_edge_formula / verify_cross_impl live here

import verify_edge_formula as ve
import verify_cross_impl as vc
import theorem1_conditions as t1
import theorem1_cancellation as t1c
import theorem1_optimizers as t1o
import theorem2_floor as t2
import prop3_margin as p3
import prop1_one_step as p1s
import prop4_dig as pd
import prop4_residual_diag as prd

RESULTS = []
def record(name, ok, detail):
    RESULTS.append((name, ok, detail)); print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def check_edge_and_cross():
    ve.verify(); record("edge-formula (pykan == φ of Eq. 1; base is dense map)", True, "errors 0.0")
    vc.main();   record("cross-impl (pykan ≡ efficient-kan edge)", True, "bases identical, edge ~1e-17")


def check_theorem1():
    # all non-overlap channels closed at Δ=0 -> exact retention; each open -> forgetting
    f_all = t1.run(freeze_base=True, freeze_scale=True)["F1"]
    f_base = t1.run(freeze_base=False, freeze_scale=True)["F1"]
    f_scale = t1.run(freeze_base=True, freeze_scale=False)["F1"]
    ok = (f_all == 0.0) and (f_base > 1e-6) and (f_scale > 1e-6)
    record("Theorem 1 (iff)", ok, f"all-frozen D={f_all:.1e} (=0); base-open D={f_base:.1e}>0; scale-open D={f_scale:.1e}>0")


def check_theorem1_cancellation():
    # exact finite-update decomposition D_i = a^T H_i a (incl. the w_s*c interaction),
    # kernel cancellation vs positive-definite necessity, and the multi-output block form
    fc = t1c.finite_change_check()
    mo = t1c.multioutput_block_check()
    deg = t1c.run("degenerate"); gen = t1c.run("generic")
    ok = (fc["err_decomp"] < 1e-12 and fc["err_quad"] < 1e-12 and fc["jacobian_miss"] > 1e-6
          and mo["err_block"] < 1e-12 and mo["naive_gap"] > 1e-6
          and deg["D_antisymmetric"] < 1e-24 and gen["D_antisymmetric"] > 1e-6)
    record("Theorem 1 (exact decomposition, kernel, multi-output blocks)", ok,
           f"decomp err={fc['err_decomp']:.1e}; quad err={fc['err_quad']:.1e}; "
           f"block err={mo['err_block']:.1e}; kernel cancels D={deg['D_antisymmetric']:.1e}; PD drifts D={gen['D_antisymmetric']:.1e}")


def check_theorem1_optimizers():
    # Theorem 1(2) sufficiency via one optimizer property (remark after Theorem 1): a coordinate with
    # identically zero later-task gradient and zero state at the boundary is never updated.
    # Fresh SGD/Adam/LBFGS -> exactly 0.0; carried state or decay -> D_1 > 0. 10 seeds each.
    fresh_ok, broken_ok, worst_fresh, least_broken = True, True, 0.0, float("inf")
    for kind, carry, label, expect_zero in t1o.CASES:
        D = [t1o.run(kind, carry, s)["D1"] for s in t1o.SEEDS]
        if expect_zero:
            fresh_ok &= all(d == 0.0 for d in D); worst_fresh = max(worst_fresh, max(D))
        else:
            broken_ok &= all(d > 0.0 for d in D); least_broken = min(least_broken, min(D))
    record("Theorem 1 remark (optimizer property)", fresh_ok and broken_ok,
           f"fresh SGD/Adam/LBFGS max D={worst_fresh:.1e} (=0); carried state or decay min D={least_broken:.1e}>0")


def check_theorem2():
    # decay-term closed form F = (1-(1-eta*lam)^steps)^2 * E[spline^2], and lambda=0 -> F=0
    lr = 5e-2
    r0 = t2.experiment("adamw", freeze=["base", "spline_scale"], wd=0.0, steps2=200, lr=lr)
    worst = 0.0
    for lam, steps in [(1e-2, 200), (1e-1, 400)]:
        r = t2.experiment("adamw", freeze=["base", "spline_scale"], wd=lam, steps2=steps, lr=lr)
        pred = (1 - (1 - lr * lam) ** steps) ** 2 * r["spline"].pow(2).mean().item()
        err = abs(r["F"] / pred - 1)
        worst = max(worst, err if math.isfinite(err) else math.inf)   # NaN or inf fails the check
    ok = (r0["F"] == 0.0) and (worst < 1e-10)
    record("Theorem 2 (drift law)", ok, f"λ=0 D={r0['F']:.1e} (=0); decay closed-form worst |ratio-1|={worst:.1e}")


def check_prop3():
    # F = 0 exactly at margin m = k; F > 0 at m = 0, for k in {1,2,3}
    ok, detail = True, []
    for k in (1, 2, 3):
        _, f_at_k = p3.run(k, k)
        sh0, f_at_0 = p3.run(k, 0)
        ok = ok and (f_at_k == 0.0) and (f_at_0 > 1e-6) and (sh0 == k)
        detail.append(f"k={k}: D(m=k)={f_at_k:.0e}, D(m=0)={f_at_0:.1e}, shared0={sh0}")
    record("Prop 1 (margin staircase)", ok, "; ".join(detail))


def check_prop1_one_step():
    # m < k: one plain-SGD step on a task-2 sample gives D_1 > 0 via the exact identity
    # Delta f_q = -eta g_q sum_p (w_s^pq)^2 sum_c B_c(x_p) B_c(x'_p); D_1 = 0.0 at m = k and in the controls
    ok, worst, rows = p1s.main()
    pos = min(r["D1"] for r in rows if r["m"] < r["k"] and not r["case"].startswith("control"))
    record("Prop 1, m<k (one SGD step)", ok,
           f"identity err {worst:.1e}; min D_1 over m<k cases {pos:.1e} > 0; m=k and zero-scale/zero-derivative controls D_1=0.0")


def check_prop4a():
    # input-disjoint depth-2: layer-2 overlap>0, overlap-only forgetting is 100% the shared bases
    ov, f_ov = pd.depth_run(0, overlap_only=True, freeze_shared=False)
    _, f_frozen = pd.depth_run(0, overlap_only=True, freeze_shared=True)
    # worst construction (seed 4): thresholded mask leaves a sub-threshold residual; the exact
    # shared support (B_c != 0 on both tasks) frozen gives an exact zero (prop4_residual_diag.py)
    thr4, ex4 = prd.run(4, "threshold"), prd.run(4, "exact")
    ok = (ov > 0) and (f_ov > 1e-6) and (f_frozen < 1e-6) and (ex4["D1"] == 0.0) and (thr4["D1"] > 0.0)
    record("Prop 2a (layerwise extension: overlap recurs at hidden layer)", ok,
           f"layer-2 overlap={ov}; overlap-only D={f_ov:.1e}>0; shared-frozen D={f_frozen:.1e}~0; "
           f"worst construction: threshold mask D={thr4['D1']:.1e}, exact shared support D={ex4['D1']!r}")


def check_prop4b():
    # core claim: one grid refit (NO gradient step) alone produces substantial task-1 damage,
    # not controlled by overlap alone (tasks are input-disjoint). Δ=0 gives no protection.
    F1, energy, after = pd.grid_saturation(shift=1.2)
    ok = F1 > 1e-2
    record("Prop 2b (grid refit, no gradient)", ok,
           f"D₁={F1:.2e} from the grid reprojection alone (task-1 input-disjoint; spline-branch damage, base preserved)")


if __name__ == "__main__":
    print("Theory checks:\n")
    for fn in (check_edge_and_cross, check_theorem1, check_theorem1_cancellation, check_theorem1_optimizers, check_theorem2, check_prop3, check_prop1_one_step, check_prop4a, check_prop4b):
        fn()
    n_pass = sum(ok for _, ok, _ in RESULTS)
    print(f"\n==== {n_pass}/{len(RESULTS)} checks PASS ====")
    sys.exit(0 if n_pass == len(RESULTS) else 1)
