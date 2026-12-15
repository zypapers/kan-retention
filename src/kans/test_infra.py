"""
Unit tests for the bookkeeping infrastructure. Run:
    .venv/bin/python src/kans/test_infra.py
Covers both implementations (pykan, efficient_kan): edge-formula + cross-impl verification,
channel freezes, basis-granular support + overlap, grid-adaptation toggle, optimizer factory,
per-parameter update tracing, and an analytic gradient check (torch.autograd.gradcheck).
"""
import os, sys
import torch
torch.set_default_dtype(torch.float64)
sys.path.insert(0, os.path.dirname(__file__))

from interface import KANModel, make_optimizer, IMPLS
import verify_edge_formula
import verify_cross_impl

PASS, FAIL = "PASS", "FAIL"
results = []


def check(name, cond):
    results.append((name, bool(cond)))
    print(f"  [{PASS if cond else FAIL}] {name}")


def test_verifications():
    verify_edge_formula.verify()          # asserts internally
    verify_cross_impl.main()              # asserts internally
    check("edge-formula + cross-impl verification scripts pass", True)


def test_build_forward():
    for impl in IMPLS:
        m = KANModel(impl, width=[2, 3, 2], grid=5, k=3, seed=0)
        y = m(torch.randn(4, 2))
        check(f"{impl}: forward shape (4,2)", tuple(y.shape) == (4, 2))


def test_freeze_base():
    for impl in IMPLS:
        m = KANModel(impl, width=[2, 2], grid=5, k=3, seed=1)
        m.freeze("base")
        base_frozen = all(not p.requires_grad for p in m.channel_parameters()["base"])
        opt = make_optimizer(m, "adamw", lr=1e-2, weight_decay=1e-2)
        snap = m.snapshot()
        x = torch.randn(8, 2); tgt = torch.randn(8, 2)
        opt.zero_grad(); loss = (m(x) - tgt).pow(2).mean(); loss.backward(); opt.step()
        norms = m.update_norms(snap)
        check(f"{impl}: freeze('base') sets base.requires_grad=False", base_frozen)
        check(f"{impl}: frozen base has ~0 update (incl. no weight-decay)", norms["base"] < 1e-12)
        check(f"{impl}: spline still trains (update>0)", norms["spline"] > 0)


def test_freeze_layer():
    for impl in IMPLS:
        m = KANModel(impl, width=[2, 3, 2], grid=5, k=3, seed=2)
        m.freeze_layer(0)
        l0_frozen = all(not p.requires_grad for p in m.layers[0].parameters())
        l1_train = any(p.requires_grad for p in m.layers[1].parameters())
        check(f"{impl}: freeze_layer(0) freezes layer 0", l0_frozen and l1_train)


def test_basis_support_and_overlap():
    for impl in IMPLS:
        m = KANModel(impl, width=[1, 1], grid=10, k=3, grid_range=(-1, 1), seed=3)
        # order-k locality: a single interior point activates at most k+1 bases per input coord
        z = torch.tensor([[0.13]])
        mask = m.basis_support(z, t=1e-2)[0]              # (in=1, G+k)
        n_active = int(mask.sum().item())
        check(f"{impl}: single point activates 1..k+1 bases (got {n_active}, k+1={m.k+1})",
              1 <= n_active <= m.k + 1)
        # disjoint far-apart inputs -> zero basis overlap; identical inputs -> full overlap
        za = torch.tensor([[-0.9]]); zb = torch.tensor([[0.9]])
        ma, mb = m.basis_support(za, 1e-2), m.basis_support(zb, 1e-2)
        ov_disjoint = m.support_overlap(ma, mb)[0]
        ov_self = m.support_overlap(ma, ma)[0]
        check(f"{impl}: far-apart inputs have 0 basis overlap (got {ov_disjoint})", ov_disjoint == 0)
        check(f"{impl}: self-overlap > 0 (got {ov_self})", ov_self > 0)


def test_grid_update_toggle():
    for impl in IMPLS:
        m = KANModel(impl, width=[1, 1], grid=5, k=3, seed=4)
        g0 = m.grid_buffers()[0].clone()
        # static grid: forward/backward must not move the grid
        x = torch.rand(64, 1) * 6 - 3     # data outside [-1,1] so an update WOULD move the grid
        m(x).sum().backward()
        static_ok = torch.allclose(m.grid_buffers()[0], g0)
        # explicit grid update should move it
        m.update_grid(x)
        moved = not torch.allclose(m.grid_buffers()[0], g0)
        check(f"{impl}: grid static unless update_grid called", static_ok)
        check(f"{impl}: update_grid re-anchors the grid", moved)


def test_optimizer_factory():
    m = KANModel("pykan", width=[2, 2], grid=5, k=3, seed=5).freeze("base")
    for kind in ("sgd", "adam", "adamw", "lbfgs"):
        opt = make_optimizer(m, kind, lr=1e-3, weight_decay=1e-4)
        n_opt = sum(p.numel() for grp in opt.param_groups for p in grp["params"])
        n_trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
        check(f"optimizer '{kind}' built; excludes frozen params", n_opt == n_trainable)


def test_analytic_gradient():
    # gradcheck the forward wrt input (float64, interior points away from knots)
    for impl in IMPLS:
        m = KANModel(impl, width=[2, 2], grid=5, k=3, seed=6)
        for p in m.parameters():
            p.requires_grad_(False)                       # check spline/base wrt input only
        x = (torch.rand(3, 2, dtype=torch.float64) * 1.2 - 0.6).requires_grad_(True)
        ok = torch.autograd.gradcheck(lambda z: m(z), (x,), eps=1e-6, atol=1e-6, rtol=1e-4)
        check(f"{impl}: analytic gradient matches numerical (gradcheck)", ok)


if __name__ == "__main__":
    for t in [test_verifications, test_build_forward, test_freeze_base, test_freeze_layer,
              test_basis_support_and_overlap, test_grid_update_toggle, test_optimizer_factory,
              test_analytic_gradient]:
        print(f"\n{t.__name__}:")
        t()
    n_pass = sum(ok for _, ok in results)
    print(f"\n==== {n_pass}/{len(results)} checks passed ====")
    sys.exit(0 if n_pass == len(results) else 1)
