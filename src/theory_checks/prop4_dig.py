"""
Proposition 2 in the paper — deeper verification of the depth and grid parts. Filename keeps the internal prop4 label.

(1) MECHANISM: in the overlap-only depth scenario (input layer frozen, layer-2 base+scale frozen,
    only layer-2 spline coeffs trainable), is D_1 really driven by the SHARED layer-2 bases? Freeze
    exactly the shared coefficients (gradient mask on A_1 n A_2 at layer 2); D_1 should collapse to ~0.
(2) ROBUSTNESS: does the depth result hold across seeds, or is it one construction? Sweep seeds and
    report layer-2 overlap, D_1(input-frozen mixture), D_1(overlap-only).
(3) GRID SATURATION: does the saturated grid damage reach the task-1 SPLINE-BRANCH energy
    (full erasure of the spline branch; the grid-independent base branch is preserved)?
    Compare D_1_saturated to E[spline_branch^2].

Run:  .venv/bin/python src/theory_checks/prop4_dig.py
"""
import os, sys
import torch
torch.set_default_dtype(torch.float64)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "kans"))
from interface import KANModel, make_optimizer


def fit(m, x, y, steps=600, lr=3e-2):
    opt = make_optimizer(m, "sgd", lr=lr, weight_decay=0.0)
    for _ in range(steps):
        opt.zero_grad(); (m(x) - y).pow(2).mean().backward(); opt.step()


def depth_tasks(seed):
    g = torch.Generator().manual_seed(seed)
    x1 = torch.linspace(-0.9, -0.55, 40).unsqueeze(1)
    x2 = torch.linspace(0.55, 0.9, 40).unsqueeze(1)
    y1 = torch.sin(6 * x1) + 0.1 * torch.randn(x1.shape, generator=g)
    y2 = torch.cos(5 * x2) + 0.1 * torch.randn(x2.shape, generator=g)
    return x1, y1, x2, y2


def depth_run(seed, overlap_only=False, freeze_shared=False):
    x1, y1, x2, y2 = depth_tasks(seed)
    m = KANModel("pykan", width=[1, 2, 1], grid=10, k=3, grid_range=(-1, 1), seed=seed)
    fit(m, x1, y1)
    cp = m.channel_parameters()
    ovL2 = m.support_overlap(m.basis_support(x1), m.basis_support(x2))[1]
    m.freeze_layer(0)
    if overlap_only:
        cp["base"][1].requires_grad_(False); cp["spline_scale"][1].requires_grad_(False)
    hook = None
    if freeze_shared:
        # gradient mask: zero the gradient on layer-2 coefficients whose basis is shared (A_1 n A_2)
        s1 = m.basis_support(x1)[1]; s2 = m.basis_support(x2)[1]      # (in=2, G+k) each
        shared = (s1 & s2)                                           # (in=2, G+k)
        coef = cp["spline"][1]                                       # pykan layer-2 coef (in=2, out=1, G+k)
        mask = (~shared).unsqueeze(1).to(coef.dtype)                 # (in=2, 1, G+k), 0 where shared
        hook = coef.register_hook(lambda ggrad: ggrad * mask)
    with torch.no_grad():
        f1_before = m(x1).clone()
    fit(m, x2, y2)
    with torch.no_grad():
        F1 = (m(x1) - f1_before).pow(2).mean().item()
    if hook: hook.remove()
    return ovL2, F1


def grid_saturation(seed=0, shift=1.2):
    g = torch.Generator().manual_seed(seed)
    x1 = torch.linspace(-0.9, -0.6, 40).unsqueeze(1)
    c2 = -0.75 + shift
    x2 = torch.linspace(c2 - 0.15, c2 + 0.15, 40).unsqueeze(1)
    y1 = torch.sin(6 * x1) + 0.1 * torch.randn(x1.shape, generator=g)
    m = KANModel("pykan", width=[1, 1], grid=10, k=3, grid_range=(-1, 1), seed=seed)
    fit(m, x1, y1, steps=500, lr=5e-2)
    with torch.no_grad():
        f1_before = m(x1).clone()
        # spline-branch energy E[(s_i^-)^2] (base zeroed): the grid-independent base branch is
        # preserved by a refit, so the spline energy -- not the full edge output -- is the
        # full-erasure reference (matches grid_channel.py).
        cp = m.channel_parameters(); saved = cp["base"][0].detach().clone()
        cp["base"][0].zero_(); spline_energy = m(x1).pow(2).mean().item(); cp["base"][0].copy_(saved)
    m.update_grid(x2)
    with torch.no_grad():
        F1 = (m(x1) - f1_before).pow(2).mean().item()
        f1_after_energy = m(x1).pow(2).mean().item()
    return F1, spline_energy, f1_after_energy


if __name__ == "__main__":
    print("(1) MECHANISM — overlap-only depth drift, with vs without freezing the SHARED bases:")
    for seed in range(3):
        _, f_ov = depth_run(seed, overlap_only=True, freeze_shared=False)
        _, f_ov_fs = depth_run(seed, overlap_only=True, freeze_shared=True)
        print(f"   seed {seed}:  overlap-only D_1={f_ov:.3e}   shared-frozen D_1={f_ov_fs:.3e}   "
              f"=> shared bases explain {100*(1-f_ov_fs/f_ov):.1f}% of it")

    print("\n(2) ROBUSTNESS — across seeds (input-disjoint depth-2):")
    ovs, mix, ovo, sfr = [], [], [], []
    for seed in range(8):
        o, fm = depth_run(seed, overlap_only=False)
        _, fo = depth_run(seed, overlap_only=True)
        _, ffs = depth_run(seed, overlap_only=True, freeze_shared=True)   # shared hidden coeffs frozen
        ovs.append(o); mix.append(fm); ovo.append(fo); sfr.append(ffs)
        print(f"   seed {seed}:  layer-2 overlap={o}   D_1(mixture)={fm:.3e}   D_1(overlap-only)={fo:.3e}   shared-frozen={ffs:.2e}")
    n = len(ovs)
    print(f"   => layer-2 overlap>0 in {sum(o>0 for o in ovs)}/{n} seeds;  "
          f"D_1(mixture)>0 in {sum(f>1e-9 for f in mix)}/{n};  D_1(overlap-only)>0 in {sum(f>1e-9 for f in ovo)}/{n}")
    import json
    os.makedirs("results", exist_ok=True)
    json.dump({"check": "prop4_depth", "n_seeds": n,
               "layer2_overlap_positive": int(sum(o > 0 for o in ovs)),
               "shared_frozen_residuals": [float(r) for r in sfr],
               "max_shared_frozen_residual": float(max(sfr))},
              open("results/prop4_depth.json", "w"), indent=2)
    print(f"   results -> results/prop4_depth.json (overlap {sum(o>0 for o in ovs)}/{n}, max shared-frozen residual {max(sfr):.2e})")

    print("\n(3) GRID SATURATION — does the spline branch reach full erasure?")
    for shift in (0.6, 0.9, 1.2):
        D1, spline_energy, after = grid_saturation(shift=shift)
        print(f"   shift={shift}:  D_1={D1:.4e}   E[spline^2]={spline_energy:.4e}   E[f_after^2]={after:.4e}   "
              f"D_1/E[spline^2]={D1/spline_energy:.2f}")
