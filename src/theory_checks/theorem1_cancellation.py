"""
Theorem 1 (corrected iff) — MULTI-EDGE NO-CANCELLATION check.

A depth-1 KAN reads task i through the summed output f_q(x) = sum_p phi_pq(x_p).
The single-edge necessity argument ("release w_b on one edge, it moves, so f_i moves
by delta*SiLU(x_p)") is incomplete: a task-j update moves several shared edges at once,
and their functional changes can cancel identically on X_i. So "an open channel whose
parameter can move" does not by itself force forgetting.

This is exactly the kernel condition of Theorem 2, applied to the necessity direction:
stack the shared-edge base/spline features into one map J_i (Gram G_i = E[J_i^T J_i]).
A reachable update theta forgets iff J_i theta is not identically zero on X_i, i.e.
theta not in ker J_i = ker G_i. Hence necessity is clean exactly when G_i > 0.

We demonstrate both directions on the base channel (features u_p = SiLU(x_p)), which is
the term Lemma 1 omits:

  DEGENERATE (features linearly dependent on X_i): G_i is singular. The antisymmetric
  update theta = (delta, -delta) moves BOTH base scalars yet leaves f_i unchanged on X_i
  to machine precision -> cancellation; the single-edge argument would wrongly call this
  forgetting.

  GENERIC (features linearly independent): G_i > 0, ker G_i = {0}, so every nonzero
  reachable update produces nonzero drift -> necessity is clean.

Run:  .venv/bin/python src/theory_checks/theorem1_cancellation.py
"""
import os, sys, json
import numpy as np
import torch

torch.set_default_dtype(torch.float64)


def silu(z):
    return z * torch.sigmoid(z)


def gram(feats):
    # feats: (N, P) matrix of per-edge features on X_i; G_i = E_x[feat feat^T]
    return (feats.t() @ feats) / feats.shape[0]


def drift(feats, theta):
    # functional change on X_i from a base-scalar update theta (one entry per edge)
    df = feats @ theta                       # sum_p theta_p * u_p(x)
    return df.pow(2).mean().item(), df.abs().max().item()


def make_features(mode, n=512, seed=0):
    """Two shared input edges feeding one output; base features u_p = SiLU(x_p) on X_i."""
    g = torch.Generator().manual_seed(seed)
    if mode == "degenerate":
        # task-i data with x_1 == x_2: the two base features coincide on X_i
        x1 = torch.linspace(-0.9, -0.6, n).unsqueeze(1)
        x2 = x1.clone()
    else:
        # generic: independent draws -> linearly independent base features
        x1 = (-0.9 + 0.3 * torch.rand(n, 1, generator=g))
        x2 = (0.6 + 0.3 * torch.rand(n, 1, generator=g))
    return torch.cat([silu(x1), silu(x2)], dim=1)   # (n, 2)


def run(mode, delta=0.1, seed=0):
    feats = make_features(mode, seed=seed)
    G = gram(feats)
    evals = torch.linalg.eigvalsh(G)
    lam_min = evals.min().item()
    # antisymmetric update: move base scalar +delta on edge 1, -delta on edge 2
    theta_anti = torch.tensor([delta, -delta])
    D_anti, max_anti = drift(feats, theta_anti)
    # symmetric update (moves the readable sum): a generic reachable direction
    theta_sym = torch.tensor([delta, delta])
    D_sym, max_sym = drift(feats, theta_sym)
    # kernel of G_i restricted to nonzero updates: dim of ~0 eigenspace
    tol = 1e-10 * evals.max().item()
    ker_dim = int((evals < tol).sum().item())
    return dict(mode=mode, lam_min=lam_min, lam_max=evals.max().item(),
                ker_dim=ker_dim,
                D_antisymmetric=D_anti, maxabs_antisymmetric=max_anti,
                D_symmetric=D_sym, maxabs_symmetric=max_sym,
                both_scalars_moved=(delta != 0.0))


def finite_change_check(seed=0):
    """Exact finite-change decomposition D_i = a^T H_i a (covers the bilinear w_s*c edge).

    The edge phi = w_b u + w_s * sum_c c_c B_c is bilinear in (w_s, c), so a simultaneous
    (dw_s, dc) update has a second-order term dw_s*dc a first-order Jacobian misses. With the
    fixed features chi = (u, sigma^-, {B_c}) and the TRANSFORMED update a = (dw_b, dw_s,
    {w_s^+ dc_c}), the finite change is EXACTLY a . chi (the w_s^+ factor absorbs the
    interaction), so D_i = a^T H_i a with H_i = E[chi chi^T]. We verify this is exact, and
    that the Jacobian version (using w_s^- for the coefficient term) misses the dw_s*dc term.
    """
    rng = np.random.default_rng(seed)
    N, nc = 256, 5
    u = rng.standard_normal(N)                    # base feature SiLU(x_p)
    B = rng.standard_normal((N, nc))              # shared B-spline features on X_i
    c_minus = rng.standard_normal(nc)             # coefficients before task j
    wb, ws_minus = 0.7, 1.3
    sigma_minus = B @ c_minus                     # unscaled spline (before coeffs)
    dwb, dws = 0.11, 0.23
    dc = 0.17 * rng.standard_normal(nc)
    ws_plus = ws_minus + dws
    phi_before = wb * u + ws_minus * (B @ c_minus)
    phi_after = (wb + dwb) * u + ws_plus * (B @ (c_minus + dc))
    dphi_exact = phi_after - phi_before
    dphi_decomp = dwb * u + dws * sigma_minus + (B @ (ws_plus * dc))      # a . chi, exact
    dphi_jac = dwb * u + dws * sigma_minus + (B @ (ws_minus * dc))        # first-order, misses dws*dc
    chi = np.column_stack([u, sigma_minus, B])                            # (N, 2+nc) fixed features
    a = np.concatenate([[dwb, dws], ws_plus * dc])                        # transformed update
    H = chi.T @ chi / N
    return dict(
        err_decomp=float(np.abs(dphi_exact - dphi_decomp).max()),        # ~0: decomposition is exact
        jacobian_miss=float(np.abs(dphi_exact - dphi_jac).max()),        # >0: first-order misses dws*dc
        err_quad=float(abs(a @ H @ a - (dphi_exact ** 2).mean())),       # ~0: D_i = a^T H_i a
        D=float((dphi_exact ** 2).mean()))


def multioutput_block_check(seed=0):
    """Multi-output form of Theorem 1: D_i = a^T H_i a with H_i BLOCK-DIAGONAL per shared output.

    With several shared outputs, D_i = E||P_{O_i} Delta f||^2 = sum_q E[(a_q . chi_{i,q})^2]:
    the correct H_i is the direct sum of per-output Grams (distinct outputs share no
    parameter coordinates). Stacking one feature vector ACROSS outputs instead gives
    E[(sum_q Delta f_q)^2], which adds cross-output terms. Counterexample: antisymmetric
    base updates on two shared outputs reading the same input lie in ker of the
    across-output Gram yet produce D_i > 0.
    """
    rng = np.random.default_rng(seed)
    N, nc = 256, 4
    x = rng.uniform(-0.9, -0.6, N)                     # both outputs read the same input p
    u = x / (1 + np.exp(-x))                           # SiLU feature, shared by both edges
    B = rng.standard_normal((N, nc))
    per_q = []
    a_blocks = []
    for q in range(2):
        c_minus = rng.standard_normal(nc)
        ws_minus = 1.0 + 0.2 * q
        dwb, dws = (0.1, 0.05) if q == 0 else (-0.1, -0.05)   # antisymmetric across outputs
        dc = 0.03 * rng.standard_normal(nc)
        ws_plus = ws_minus + dws
        sigma_minus = B @ c_minus
        chi_q = np.column_stack([u, sigma_minus, B])          # (N, 2+nc)
        a_q = np.concatenate([[dwb, dws], ws_plus * dc])
        per_q.append((chi_q, a_q))
        a_blocks.append(a_q)
    dfq = [chi @ a for chi, a in per_q]                       # exact per-output finite change
    D_true = float(np.mean(dfq[0] ** 2 + dfq[1] ** 2))        # E||Delta f||^2 over both outputs
    # block-diagonal H (the corrected statement)
    D_block = float(sum((a @ ((chi.T @ chi) / N) @ a) for chi, a in per_q))
    # single vector stacked ACROSS outputs (the old notation)
    chi_cat = np.hstack([chi for chi, _ in per_q])            # (N, 2*(2+nc))
    a_cat = np.concatenate(a_blocks)
    H_cat = chi_cat.T @ chi_cat / N
    D_naive = float(a_cat @ H_cat @ a_cat)                    # = E[(df_0+df_1)^2], wrong object
    # kernel counterexample: pure antisymmetric base update (+d on q=0, -d on q=1)
    a0 = np.zeros_like(per_q[0][1]); a0[0] = 0.1
    a1 = np.zeros_like(per_q[1][1]); a1[0] = -0.1
    a_anti = np.concatenate([a0, a1])
    D_anti_naive = float(a_anti @ H_cat @ a_anti)             # ~0: in ker of the across-output Gram
    D_anti_true = float(np.mean((chi_cat[:, :2 + nc] @ a0) ** 2 + (chi_cat[:, 2 + nc:] @ a1) ** 2))
    return dict(err_block=abs(D_block - D_true), naive_gap=abs(D_naive - D_true),
                D_true=D_true, D_anti_true=D_anti_true, D_anti_naive=D_anti_naive)


if __name__ == "__main__":
    print("Theorem 1 necessity — multi-edge cancellation on the base channel.")
    print("Two shared edges, base features u_p = SiLU(x_p); update theta = (+d, -d) moves BOTH.\n")
    out = {}
    for mode in ("degenerate", "generic"):
        r = run(mode)
        out[mode] = r
        print(f"[{mode}]  lambda_min(G_i)={r['lam_min']:.3e}  ker(G_i) dim={r['ker_dim']}")
        print(f"   antisymmetric update (+d,-d): both scalars move, drift D_i = {r['D_antisymmetric']:.3e} "
              f"(max|df| = {r['maxabs_antisymmetric']:.3e})")
        print(f"   symmetric   update (+d,+d): drift D_i = {r['D_symmetric']:.3e} "
              f"(max|df| = {r['maxabs_symmetric']:.3e})\n")

    deg, gen = out["degenerate"], out["generic"]
    # The claim: degenerate G_i is singular AND the antisymmetric (in-kernel) update cancels;
    # generic G_i is PD (ker={0}) AND every nonzero update, incl. antisymmetric, drifts.
    ok_deg_singular = deg["lam_min"] < 1e-12 and deg["ker_dim"] >= 1
    ok_deg_cancels = deg["D_antisymmetric"] < 1e-24            # machine-precision cancellation
    ok_gen_pd = gen["lam_min"] > 1e-6 and gen["ker_dim"] == 0
    ok_gen_drifts = gen["D_antisymmetric"] > 1e-6             # no cancellation when PD
    ok = ok_deg_singular and ok_deg_cancels and ok_gen_pd and ok_gen_drifts
    out["verdict"] = dict(
        degenerate_singular=ok_deg_singular, degenerate_cancels=ok_deg_cancels,
        generic_pd=ok_gen_pd, generic_drifts=ok_gen_drifts, all_pass=ok)

    print("Degenerate: G_i singular, antisymmetric update cancels to machine precision "
          f"(D_i={deg['D_antisymmetric']:.1e}) despite both base scalars moving.")
    print("Generic:    G_i positive definite (ker = {0}), same update drifts "
          f"(D_i={gen['D_antisymmetric']:.3e}).")
    print("\n=> Necessity is clean exactly when G_i > 0 (ker G_i = {0}); "
          "under linear dependence a reachable update cancels in the summed output."
          if ok else "\n=> CHECK FAILED — investigate.")

    # Exact finite-change decomposition (bilinear scale x coefficient update)
    fc = finite_change_check()
    out["finite_change"] = fc
    ok_fc = fc["err_decomp"] < 1e-12 and fc["err_quad"] < 1e-12 and fc["jacobian_miss"] > 1e-6
    out["verdict"]["finite_change_exact"] = ok_fc
    out["verdict"]["all_pass"] = ok and ok_fc
    print("\nExact finite-change decomposition (simultaneous dw_b, dw_s, dc):")
    print(f"   ||dphi_exact - a.chi||_inf = {fc['err_decomp']:.1e}  (0 => decomposition is EXACT for finite updates)")
    print(f"   |a^T H_i a - D_i|          = {fc['err_quad']:.1e}  (0 => D_i = a^T H_i a)")
    print(f"   Jacobian (first-order) miss = {fc['jacobian_miss']:.3e}  (>0 => it drops the dw_s*dc interaction)")

    # Multi-output block form (corrected Theorem 1 statement)
    mo = multioutput_block_check()
    out["multioutput_block"] = mo
    ok_mo = (mo["err_block"] < 1e-12 and mo["naive_gap"] > 1e-6
             and mo["D_anti_naive"] < 1e-24 and mo["D_anti_true"] > 1e-6)
    out["verdict"]["multioutput_block_exact"] = ok_mo
    out["verdict"]["all_pass"] = out["verdict"]["all_pass"] and ok_mo
    print("\nMulti-output block form (two shared outputs, same input):")
    print(f"   |a^T H_block a - D_i|       = {mo['err_block']:.1e}  (0 => block-diagonal H_i is EXACT)")
    print(f"   |a^T H_naive a - D_i|       = {mo['naive_gap']:.3e}  (>0 => across-output stacking adds cross terms)")
    print(f"   antisymmetric base update: naive form {mo['D_anti_naive']:.1e} (in its kernel), "
          f"true D_i {mo['D_anti_true']:.3e} (forgets)")

    os.makedirs("results", exist_ok=True)
    json.dump({"check": "theorem1_cancellation", "delta": 0.1, "result": out},
              open("results/theorem1_cancellation.json", "w"), indent=2)
    print("results -> results/theorem1_cancellation.json")
