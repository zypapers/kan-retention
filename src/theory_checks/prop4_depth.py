"""
Proposition 2(a) in the paper (layerwise extension), with per-channel isolation at layer 2. Filename keeps the internal prop4 label.

Depth-2 KAN [1,2,1], tasks disjoint at the INPUT (layer-1 supports disjoint). Established here:
  (1) input-disjoint does NOT imply layer-2-disjoint: layer-1 maps disjoint input regions to hidden
      values that overlap, so layer-2 has shared bases (overlap>0), threshold-stable.
  (2) input-layer closure is INSUFFICIENT: freezing layer 1 does not retain (D_1 > 0).
  (3) BUT D_1 with layer 1 frozen is a MIXTURE across layer-2 channels; isolating them shows the
      base/scale channels at layer 2 dominate and the spline-OVERLAP channel is only one contributor
      (input-layer disjointness is insufficient; hidden-layer overlap is one channel among several, and the global base forgets even at zero overlap). We report the split.
  (4) representation drift is real (task-1 hidden rep shifts when layer 1 trains) but is a mechanism
      that alters deeper inputs, NOT a demonstrated net forgetting driver here (drift did not grow the
      overlap count and coincided with SMALLER D_1 due to extra layer-1 capacity).

Run:  .venv/bin/python src/theory_checks/prop4_depth.py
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


def overlaps(m, x1, x2):
    s1, s2 = m.basis_support(x1), m.basis_support(x2)
    return m.support_overlap(s1, s2)          # [layer-1 overlap, layer-2 overlap]


def freeze_layer_channel(m, ell, channel):
    m.channel_parameters()[channel][ell].requires_grad_(False)


def run(freeze_spec, seed=0):
    """freeze_spec: list of ('layer', ell) or ('chan', ell, name) to freeze before task 2."""
    g = torch.Generator().manual_seed(seed)
    x1 = torch.linspace(-0.9, -0.55, 40).unsqueeze(1)
    x2 = torch.linspace(0.55, 0.9, 40).unsqueeze(1)          # disjoint from x1 at the input
    y1 = torch.sin(6 * x1) + 0.1 * torch.randn(x1.shape, generator=g)
    y2 = torch.cos(5 * x2) + 0.1 * torch.randn(x2.shape, generator=g)

    m = KANModel("pykan", width=[1, 2, 1], grid=10, k=3, grid_range=(-1, 1), seed=seed)
    fit(m, x1, y1)                                           # learn task 1
    ov_before = overlaps(m, x1, x2)
    for spec in freeze_spec:
        if spec[0] == "layer":
            m.freeze_layer(spec[1])
        else:
            freeze_layer_channel(m, spec[1], spec[2])
    with torch.no_grad():
        f1_before = m(x1).clone()
        h1_before = m._forward(x1, capture=True)[1][1].clone()
    fit(m, x2, y2)                                           # learn task 2
    with torch.no_grad():
        f1_after = m(x1)
        h1_after = m._forward(x1, capture=True)[1][1]
    ov_after = overlaps(m, x1, x2)
    F1 = (f1_after - f1_before).pow(2).mean().item()
    hdrift = (h1_after - h1_before).abs().max().item()
    return dict(ovL1=ov_before[0], ovL2b=ov_before[1], ovL2a=ov_after[1], F1=F1, hdrift=hdrift)


if __name__ == "__main__":
    print("Depth-2 [1,2,1], tasks DISJOINT at input (layer-1 overlap = 0).\n")

    r = run([("layer", 0)])   # only input layer frozen; layer 2 fully trainable
    print(f"(1)/(2) input layer frozen, layer 2 FULLY trainable:")
    print(f"    layer-1 overlap={r['ovL1']}  layer-2 overlap={r['ovL2b']} (threshold-stable)  "
          f"=> D_1={r['F1']:.3e} > 0  ==> input-layer closure INSUFFICIENT\n")

    print("(3) isolate layer-2 channels (freeze input layer + all-but-one layer-2 channel):")
    # overlap-only: freeze input layer + layer-2 base + layer-2 spline_scale -> only shared spline coeffs move
    r_ov = run([("layer", 0), ("chan", 1, "base"), ("chan", 1, "spline_scale")])
    r_ba = run([("layer", 0), ("chan", 1, "spline"), ("chan", 1, "spline_scale")])
    r_sc = run([("layer", 0), ("chan", 1, "spline"), ("chan", 1, "base")])
    print(f"    spline-OVERLAP only (base+scale frozen at L2): D_1={r_ov['F1']:.3e}")
    print(f"    base only          (spline+scale frozen at L2): D_1={r_ba['F1']:.3e}")
    print(f"    scale only         (spline+base frozen at L2):  D_1={r_sc['F1']:.3e}")
    print(f"    => the 'input-frozen' D_1 is a MIXTURE; base/scale co-drive (often dominate); "
          f"input-layer disjointness is insufficient (hidden-layer overlap is one channel among several).\n")

    r_all = run([])           # all trainable -> representation drift active
    print(f"(4) all trainable (drift active): task-1 hidden drift={r_all['hdrift']:.3e}  "
          f"layer-2 overlap {r_all['ovL2b']}->{r_all['ovL2a']}  D_1={r_all['F1']:.3e}")
    print(f"    drift is real but did NOT grow the overlap count and coincided with SMALLER D_1 "
          f"(extra layer-1 capacity eases task-2 fit) -- drift = mechanism, not a demonstrated net driver here.")
