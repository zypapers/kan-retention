"""
5-peak continual-learning toy harness for the channel-existence grid.

Data is the original Example_8 5-peak Gaussian task. The KAN is our KANModel([1,1], grid=200, k=3)
(verified == pykan edge), which lets us open/close each channel uniformly and use any optimizer:

  channel                 open it by                         close it by (original retention config)
  (i-a) spline overlap    (small: adjacent peaks touch,      always present here; the 3 shared
                          m=0 => 3 shared bases by Prop 1)      boundary bases are benign)
  (i-b) spline scale w_s  sp_trainable=True                  sp_trainable=False
  (ii)  base w_b          base_mode='trainable'              base_mode='none' (zeroed+frozen)
  (iii) optimizer         opt in {adam,adamw,lbfgs}          opt='sgd', wd=0
  (iv)  grid              grid_update=True                   grid_update=False

Forgetting F_i = MSE on peak-i after phase 5 minus MSE on peak-i right after phase i (relative to
when-learned, so poor fit is not counted as forgetting). Headline = F_0 (earliest peak).
"""
import os, sys
import numpy as np
import torch
torch.set_default_dtype(torch.float64)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "kans"))
from interface import KANModel, make_optimizer

N_PEAK, N_PER = 5, 100
_centers = 2 / N_PEAK * (np.arange(N_PEAK) - N_PEAK / 2 + 0.5)
_x = torch.stack([torch.linspace(-1/N_PEAK, 1/N_PEAK, steps=N_PER, dtype=torch.float64) + c
                  for c in _centers]).reshape(-1,)
_y = torch.zeros_like(_x)
for _c in _centers:
    _y = _y + torch.exp(-(_x - _c) ** 2 * 300)


def _peak(i):
    return _x[i*N_PER:(i+1)*N_PER][:, None], _y[i*N_PER:(i+1)*N_PER][:, None]


def run_cell(base_mode="none", sp_trainable=False, opt="sgd", grid_update=False,
             wd=0.0, lr=1.0, steps=100, seed=0, reset=True, momentum=0.0):
    """One continual-learning run over the 5 peaks; returns dict of per-peak forgetting + F_0.
    reset=True: fresh optimizer per phase (matches original .fit-per-phase). reset=False: ONE
    optimizer across all phases (moments/history carry across tasks -> momentum sub-channel)."""
    m = KANModel("pykan", width=[1, 1], grid=200, k=3, grid_range=(-1, 1), seed=seed)
    cp = m.channel_parameters()
    # base channel
    if base_mode == "none":
        with torch.no_grad():
            cp["base"][0].zero_()
        cp["base"][0].requires_grad_(False)
    elif base_mode == "frozen":
        cp["base"][0].requires_grad_(False)
    # else 'trainable' -> leave base trainable
    # spline-scale sub-channel
    if not sp_trainable:
        cp["spline_scale"][0].requires_grad_(False)

    shared_opt = None if reset else make_optimizer(m, opt, lr=lr, weight_decay=wd, momentum=momentum)
    mse_after = []  # mse_after[phase][i]
    for phase in range(N_PEAK):
        xp, yp = _peak(phase)
        if grid_update:
            m.update_grid(xp)
        opt_obj = make_optimizer(m, opt, lr=lr, weight_decay=wd, momentum=momentum) if reset else shared_opt
        if opt == "lbfgs":
            for _ in range(steps):
                def closure():
                    opt_obj.zero_grad(); l = (m(xp) - yp).pow(2).mean(); l.backward(); return l
                opt_obj.step(closure)
        else:
            for _ in range(steps):
                opt_obj.zero_grad(); (m(xp) - yp).pow(2).mean().backward(); opt_obj.step()
        with torch.no_grad():
            mse_after.append([((m(_peak(i)[0]) - _peak(i)[1]) ** 2).mean().item() for i in range(N_PEAK)])
    forget = {i: mse_after[-1][i] - mse_after[i][i] for i in range(N_PEAK - 1)}
    # F_0 trajectory: forgetting of peak 0 measured after each phase p >= 0 (step/phase-growing check)
    f0_traj = [mse_after[p][0] - mse_after[0][0] for p in range(N_PEAK)]
    return {"F0": forget[0], "forget": forget, "F0_traj": f0_traj,
            "learned": {i: mse_after[i][i] for i in range(N_PEAK)},
            "final": {i: mse_after[-1][i] for i in range(N_PEAK)}}


if __name__ == "__main__":
    import time
    # validation: the CLOSED config should reproduce retention (F_0 ~ 0); time one cell
    for opt, lr, steps in [("lbfgs", 1.0, 50), ("sgd", 0.5, 300)]:
        t = time.time()
        r = run_cell(base_mode="none", sp_trainable=False, opt=opt, grid_update=False, lr=lr, steps=steps, seed=0)
        dt = time.time() - t
        print(f"CLOSED cell [{opt}]: F_0={r['F0']:.2e}  learned_peak0={r['learned'][0]:.2e}  "
              f"final_peak0={r['final'][0]:.2e}  ({dt:.1f}s)")
