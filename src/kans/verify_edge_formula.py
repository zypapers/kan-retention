"""
Hand-verify the KAN edge formula against pykan's actual source.

The paper's edge formula follows pykan's reference semantics:
    phi(z) = w_b * SiLU(z) + w_s * sum_i c_i * B_i(z)
and we verify it by hand-computing one edge's output.

This script:
  (A) reproduces pykan's KANLayer forward from the documented per-term formula, to
      machine precision, confirming exactly what pykan computes;
  (B) shows pykan's base term is a DENSE linear map on SiLU(x) -- structurally the
      same object as efficient-kan's base_weight matrix (F.linear(SiLU(x), W)), NOT a
      lower-capacity per-edge scalar.

Implementation: pykan==0.2.8 (see requirements.txt). CPU only.

Run:  .venv/bin/python src/kans/verify_edge_formula.py
"""
import torch
import torch.nn.functional as F

torch.manual_seed(0)
torch.set_default_dtype(torch.float64)  # tight tolerance for an exactness check

from kan.KANLayer import KANLayer          # pykan 0.2.8
from kan.spline import coef2curve


def verify(in_dim=2, out_dim=3, num=5, k=3, batch=4, atol=1e-12):
    layer = KANLayer(in_dim=in_dim, out_dim=out_dim, num=num, k=k,
                     base_fun=torch.nn.SiLU(), device="cpu").to(torch.float64)
    x = torch.randn(batch, in_dim, dtype=torch.float64)

    y_pykan = layer(x)[0]  # KANLayer.forward returns (y, preacts, postacts, postspline)

    # (A) documented per-term formula:
    #     output_j = sum_i mask_ij * [ scale_base_ij * SiLU(x_i) + scale_sp_ij * spline_ij(x_i) ]
    sb, ssp, mask = layer.scale_base, layer.scale_sp, layer.mask     # each (in_dim, out_dim)
    silu = torch.nn.SiLU()(x)                                        # (batch, in_dim)
    spline = coef2curve(x, layer.grid, layer.coef, layer.k)         # (batch, in_dim, out_dim)
    per_edge = mask[None] * (sb[None] * silu[:, :, None] + ssp[None] * spline)
    y_manual = per_edge.sum(dim=1)
    err_formula = (y_pykan - y_manual).abs().max().item()

    # (B) base term is a dense linear map on SiLU(x): base_j = sum_i (mask*scale_base)_ij SiLU(x_i)
    W = (mask * sb).T                                               # (out_dim, in_dim), efficient-kan's base_weight analogue
    base_pykan = (mask * sb)[None] * silu[:, :, None]
    err_base = (base_pykan.sum(dim=1) - F.linear(silu, W)).abs().max().item()

    print(f"pykan==0.2.8  KANLayer(in={in_dim},out={out_dim},num={num},k={k})")
    print(f"  scale_base shape {tuple(sb.shape)}  trainable={sb.requires_grad}   (sb_trainable default True)")
    print(f"  scale_sp   shape {tuple(ssp.shape)}  trainable={ssp.requires_grad}   (sp_trainable default True)")
    print(f"  (A) max|pykan_forward - documented_formula| = {err_formula:.2e}")
    print(f"  (B) max|pykan_base - F.linear(SiLU(x), scale_base.T)| = {err_base:.2e}")
    ok = err_formula < atol and err_base < atol
    print("  RESULT:", "PASS" if ok else "FAIL")
    assert ok, "edge-formula verification FAILED"
    return ok


if __name__ == "__main__":
    verify()
