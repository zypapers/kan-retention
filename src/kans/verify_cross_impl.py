"""
Cross-verification: pykan (0.2.8) vs vendored efficient-kan compute the SAME edge.

Why it matters: we reproduce the toy in pykan and 2511.12828's
benchmarks in efficient-kan, and claims the theory (esp. Proposition 1's order-k margin law) transfers
because the edge formula is identical. That claim rests on the two B-spline bases being the same
function of the grid -- this script proves it numerically.

Checks (float64, CPU):
  (0) default extended knot grids are identical (knot-convention equivalence).
  (1) the two Cox-de Boor recursions agree on the SAME grid  -> identical basis matrices.
  (2) full edge outputs agree after mapping pykan params -> efficient-kan params:
        base_weight[j,i]           = scale_base[i,j]
        scaled_spline_weight[j,i,c]= scale_sp[i,j] * coef[i,j,c]
      (pykan mask assumed 1).

Run:  .venv/bin/python src/kans/verify_cross_impl.py
"""
import os, sys
import torch

torch.manual_seed(0)
torch.set_default_dtype(torch.float64)
sys.path.insert(0, os.path.dirname(__file__))

from kan.KANLayer import KANLayer                 # pykan 0.2.8
from kan.spline import B_batch, coef2curve
from efficient_kan import KANLinear               # vendored (2511.12828 / Blealtan)


def build(in_dim=2, out_dim=3, G=5, k=3, rng=(-1.0, 1.0)):
    pk = KANLayer(in_dim=in_dim, out_dim=out_dim, num=G, k=k,
                  base_fun=torch.nn.SiLU(), grid_range=list(rng), device="cpu").to(torch.float64)
    eff = KANLinear(in_dim, out_dim, grid_size=G, spline_order=k,
                    base_activation=torch.nn.SiLU, grid_range=list(rng)).to(torch.float64)
    return pk, eff


def main(in_dim=2, out_dim=3, G=5, k=3, batch=6, atol=1e-10):
    pk, eff = build(in_dim, out_dim, G, k)
    x = torch.rand(batch, in_dim, dtype=torch.float64) * 1.6 - 0.8   # inside grid range

    # (0) default extended grids
    g_pk, g_eff = pk.grid, eff.grid
    d_grid = (g_pk - g_eff).abs().max().item()
    print(f"(0) grids: pykan {tuple(g_pk.shape)} vs eff {tuple(g_eff.shape)}  max|Δ| = {d_grid:.2e}")

    # (1) same-knots basis equivalence: feed both recursions the SAME grid (pykan's)
    B_pk = B_batch(x, pk.grid, k=k)               # (batch, in, G+k)
    eff.grid.copy_(pk.grid)                        # put both on identical knots
    B_eff = eff.b_splines(x)                       # (batch, in, G+k)
    d_basis = (B_pk - B_eff).abs().max().item()
    print(f"(1) basis matrices on identical knots: {tuple(B_pk.shape)}  max|Δ| = {d_basis:.2e}")

    # order-k locality sanity: each basis function is nonzero on at most k+1 grid cells
    support_widths = (B_eff.abs() > 1e-12).any(dim=0).sum(dim=-1)   # per (in) count of active bases at these pts
    print(f"    (# basis functions = G+k = {G + k}; per-input active-on-batch counts = {support_widths.tolist()})")

    # (2) full edge: map pykan params -> efficient-kan params, compare outputs
    y_pk = pk(x)[0]                                # (batch, out)
    with torch.no_grad():
        eff.base_weight.copy_(pk.scale_base.T * pk.mask.T)                 # (out,in)
        eff.spline_scaler.fill_(1.0)                                       # disable extra scaling
        # scaled_spline_weight[j,i,c] = scale_sp[i,j]*mask[i,j]*coef[i,j,c]
        sw = (pk.scale_sp * pk.mask).T[:, :, None] * pk.coef.permute(1, 0, 2)   # (out,in,G+k)
        eff.spline_weight.copy_(sw)
    y_eff = eff(x)                                 # (batch, out)
    d_edge = (y_pk - y_eff).abs().max().item()
    print(f"(2) full edge output: {tuple(y_pk.shape)}  max|Δ| = {d_edge:.2e}")

    ok = d_grid < atol and d_basis < atol and d_edge < atol
    print("RESULT:", "PASS -- pykan and efficient-kan are the same edge" if ok else "FAIL")
    assert ok, "cross-implementation verification FAILED"
    return ok


if __name__ == "__main__":
    main()
