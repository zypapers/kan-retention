"""
Smoke test: fast end-to-end sanity for a fresh environment (~1 minute).

Covers imports, the edge-formula identity, the exact finite-update identity,
the margin boundary at k=1, and integrity of every stored result JSON.

Run:  .venv/bin/python src/repro/smoke.py
"""
import glob, json, os, sys
_here = os.path.dirname(__file__)
for p in ("theory_checks", "kans"):
    sys.path.insert(0, os.path.join(_here, "..", p))

def main():
    import torch
    torch.set_default_dtype(torch.float64)
    print("[1/5] imports:", "torch", torch.__version__)
    import verify_edge_formula as ve
    ve.verify(); print("[2/5] edge-formula identity: PASS")
    import theorem1_cancellation as t1c
    fc = t1c.finite_change_check(); mo = t1c.multioutput_block_check()
    assert fc["err_decomp"] < 1e-12 and fc["err_quad"] < 1e-12 and mo["err_block"] < 1e-12
    print(f"[3/5] exact finite-update identity: PASS (errs {fc['err_decomp']:.0e}, {mo['err_block']:.0e})")
    import prop3_margin as p3
    _, f_at_k = p3.run(1, 1); _, f_at_0 = p3.run(1, 0)
    assert f_at_k == 0.0 and f_at_0 > 1e-6
    print(f"[4/5] margin boundary k=1: PASS (D(m=k)={f_at_k}, D(m=0)={f_at_0:.1e})")
    root = os.path.join(_here, "..", "..")
    files = sorted(glob.glob(os.path.join(root, "results", "*.json")))
    for f in files:
        json.load(open(f))
    print(f"[5/5] stored JSONs parse: PASS ({len(files)} files)")
    print("\nSMOKE PASS")

if __name__ == "__main__":
    main()
