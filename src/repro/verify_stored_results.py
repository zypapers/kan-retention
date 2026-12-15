"""
Stored-result verifier: asserts the paper's headline values against results/,
with the source JSON key for each. No experiment is run.

Run:  .venv/bin/python src/repro/verify_stored_results.py
"""
import json, math, os, sys

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
def load(name):
    return json.load(open(os.path.join(ROOT, "results", name)))

CHECKS = []
def check(desc, got, want, tol=0.0):
    ok = (got == want) if tol == 0.0 else (abs(got - want) <= tol)
    CHECKS.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {desc}: stored {got}, paper {want}")

def main():
    print("Theory identities:")
    st = load("margin_staircase.json")
    cells = st["grid"].values()
    check("staircase lands exactly (all m>=k exactly zero; m<k positive; shared = max(k-m,0))",
          st["lands_exactly"] and all(c["D1_max"] == 0.0 and c["D1_mean"] == 0.0 for c in cells if c["m"] >= c["k"])
          and all(c["D1_mean"] > 0.0 for c in cells if c["m"] < c["k"])
          and all(c["shared"] == max(c["k"] - c["m"], 0) for c in cells), True)
    fl = load("floor_scaling.json")
    check("decay-law worst rel err (2.3e-13, 2 s.f.)", float(f"{fl['worst_rel_err']:.1e}"), 2.3e-13)
    f3 = load("floor_full_eq3_v2.json")
    check("full three-term law worst rel err (6.3e-15)", round(f3["worst_rel_err"], 16), 6.3e-15, tol=1e-15)
    tc = load("theorem1_cancellation.json")["result"]
    check("multi-output block form exact", tc["verdict"]["multioutput_block_exact"], True)
    check("suite verdict all_pass", tc["verdict"]["all_pass"], True)

    print("Five-peak boundary overlap (Section 8.1):")
    ov = load("channel_grid.json")["five_peak_overlap"]
    check("active bases per peak == [43]*5", ov["active_bases_per_peak"], [43, 43, 43, 43, 43])
    check("adjacent shared bases == [3,3,3,3]", ov["adjacent_shared_bases"], [3, 3, 3, 3])

    print("Theorem 1 optimizer remark (Section 4):")
    to = load("theorem1_optimizers.json")
    fresh = [v for v in to["cases"].values() if v["expect_literal_zero"]]
    broken = [v for v in to["cases"].values() if not v["expect_literal_zero"]]
    check("fresh SGD, Adam, LBFGS: D_i exactly 0.0 in all 10 seeds", len(fresh) == 3 and to["seeds"] == 10 and all(len(v["D1"]) == 10 for v in fresh) and all(d == 0.0 for v in fresh for d in v["D1"]), True)
    check("carried state or decay: D_1 > 0 in all 10 seeds (4 cases)", len(broken) == 4 and all(len(v["D1"]) == 10 for v in broken) and all(d > 0.0 for v in broken for d in v["D1"]), True)

    print("Depth diagnostic (Prop 2, Section 7):")
    pd = load("prop4_depth.json")
    check("layer-2 overlap positive in all constructions", pd["layer2_overlap_positive"], pd["n_seeds"])
    check("max shared-frozen residual <= 5e-4", pd["max_shared_frozen_residual"] <= 5e-4, True)
    rd = load("prop4_residual_diag.json")
    check("exact shared support frozen -> D1 exactly 0.0 in all 8", rd["exact_mask_all_zero"] and rd["n_seeds"] == 8 and len(rd["rows"]) == 8 and all(r["exact_mask"]["D1"] == 0.0 for r in rd["rows"]), True)
    check("residual rebuilt from sub-threshold bases to machine precision", rd["max_rebuild_abs_err"] < 1e-15, True)
    check("every leaked basis is below the 1e-2 threshold for one task", rd["max_leak_min_basis"] <= rd["threshold"] == 1e-2, True)
    check("up to three leaked bases per construction", max(r["threshold_mask"]["n_leak"] for r in rd["rows"]), 3)
    lc = max((c for r in rd["rows"] for c in r["threshold_mask"]["leak_coefs"]), key=lambda c: c["D1_this_coef"])
    check("largest case: task-1 reads basis at 0.67", round(lc["task1_max_basis"], 2), 0.67)
    check("largest case: task-2 excites it at 9.7e-3", float(f"{lc['task2_max_basis']:.1e}"), 9.7e-3)
    check("largest case alone gives the 4.7e-4 residual", float(f"{lc['D1_this_coef']:.1e}"), 4.7e-4)

    print("Toy magnitudes (Table 2):")
    cg = load("channel_grid.json")["grid"]
    check("base-open F0 (0.091)", round(cg["base=trainable,sp=F,opt=sgd,grid=froz"]["F0_mean"], 3), 0.091)
    check("scale-open F0 (0.053)", round(cg["base=none,sp=T,opt=sgd,grid=froz"]["F0_mean"], 3), 0.053)
    check("decay F0 (0.020)", round(cg["base=none,sp=F,opt=adamw,grid=froz"]["F0_mean"], 3), 0.020)
    check("grid F0 (0.18)", round(cg["base=none,sp=F,opt=sgd,grid=upd"]["F0_mean"], 2), 0.18)

    print("Vision (Table 3, held-out):")
    sm = load("probe_split_mnist_heldout.json")
    check("task-IL closed drop (0.0002)", round(sm["drops"]["closed"][0], 4), 0.0002)
    check("task-IL +base+scale (0.0016)", round(sm["drops"]["open_static"][0], 4), 0.0016)
    check("task-IL +grid (0.0201)", round(sm["drops"]["open"][0], 4), 0.0201)
    check("task-IL share static (0.88)", round(sm["non_overlap_share_in_regime_static_grid"], 2), 0.88)
    ci = load("probe_class_incremental_mnist_heldout.json")
    check("class-IL closed (0.9912)", round(ci["drops"]["closed"][0], 4), 0.9912)
    check("class-IL +base+scale (0.9986)", round(ci["drops"]["open_static"][0], 4), 0.9986)
    check("class-IL share (0.007)", round(ci["backbone_nonoverlap_share_static"], 3), 0.007)
    mlp = load("probe_class_incremental_mlp_heldout.json")
    check("MLP control (0.9994)", round(mlp["forgetting_mean"], 4), 0.9994)
    pr = load("probe_split_mnist_paired_heldout.json")
    check("paired base+scale (+0.0014)", round(pr["base_scale_increment"]["mean"], 4), 0.0014)
    check("paired grid (+0.0185)", round(pr["grid_increment"]["mean"], 4), 0.0185)
    pl = load("plasticity_heldout.json")["results"]
    check("recipe plasticity (0.965)", round(pl["recipe"]["plasticity_mean"], 3), 0.965)
    check("default plasticity (0.987)", round(pl["default"]["plasticity_mean"], 3), 0.987)

    print("Overlap and reproduction:")
    r5 = load("recipe_v2.json")
    check("MNIST mean pairwise overlap (0.63)", round(r5["mean_pairwise_overlap"], 2), 0.63)
    check("fraction of active bases shared (0.99)", round(r5["fraction_of_active_bases_shared"], 2), 0.99)
    ag = load("repro_2511_aggregate.json")["pairwise_aggregate"]
    check("repro F min (0.017)", round(ag["F_min"], 3), 0.017)
    check("repro F max (0.045)", round(ag["F_max"], 3), 0.045)
    check("F/Delta cv (0.18)", round(ag["F_over_Delta_cv"], 2), 0.18)
    # 0.42 is the midpoint of the prior work's published Table-1 range (0.32-0.52),
    # an external paper value; our mean is derived from the shipped per-cell results.
    dec = load("repro_2511_decimal.json")["results"]
    Fs = [v["F"] if isinstance(v, dict) and "F" in v else v["F_mean"] for v in dec.values()]
    our_mean = sum(Fs) / len(Fs)
    check("13x gap (their Table-1 midpoint 0.42 / shipped 12-cell mean)", round(0.42 / our_mean), 13)

    n = sum(CHECKS)
    print(f"\n==== {n}/{len(CHECKS)} stored-result assertions PASS ====")
    sys.exit(0 if n == len(CHECKS) else 1)

if __name__ == "__main__":
    main()
