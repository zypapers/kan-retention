"""
Reproduce the original KAN 1D 5-peak continual-learning demo, faithfully, BEFORE any
perturbation: the baseline must reproduce before any perturbation result is meaningful.

Config is verbatim from pykan's docs/Example/Example_8_continual_learning: KAN([1,1], grid=200, k=3,
noise_scale=0.1, sp_trainable=False, sb_trainable=False, base_fun='zero'), fit opt='LBFGS' steps=100
update_grid=False, over 5 sequential Gaussian peaks. Their own comment: "setting bias/sp/sb_trainable
=False is important, otherwise KAN will have random scaling and shift for samples in previous stages."

We reproduce and QUANTIFY per-peak forgetting (their figure is qualitative). Retention is expected
because this config closes the non-overlap channels (base off, scalars frozen, grid frozen, depth-1).
Adjacent peaks touch (margin m=0), so a small boundary overlap remains, but it is benign: the shared
boundary carries a near-zero target both tasks agree on. The strict Theorem 1 disjoint-support case is
the separated-task check in theorem1_conditions.py.

Run:  .venv/bin/python src/benchmarks/toy_5peak_repro.py
"""
import os, sys, json, subprocess
import numpy as np
import torch
torch.set_default_dtype(torch.float64)

SCRATCH = os.environ.get("KAN_SCRATCH", "/tmp/kan_scratch")  # pykan checkpoint dir
os.makedirs(SCRATCH, exist_ok=True)
from kan import KAN

# --- data: 5 Gaussian peaks, verbatim from Example_8 ---
n_peak, n_per = 5, 100
x_grid = torch.linspace(-1, 1, steps=n_peak * n_per, dtype=torch.float64)
x_centers = 2 / n_peak * (np.arange(n_peak) - n_peak / 2 + 0.5)
x_sample = torch.stack([torch.linspace(-1/n_peak, 1/n_peak, steps=n_per, dtype=torch.float64) + c
                        for c in x_centers]).reshape(-1,)
def target(x):
    y = torch.zeros_like(x)
    for c in x_centers:
        y = y + torch.exp(-(x - c) ** 2 * 300)
    return y
y_sample = target(x_sample)

def peak_slice(i):
    return slice(i * n_per, (i + 1) * n_per)

# --- model: verbatim config ---
model = KAN(width=[1, 1], grid=200, k=3, noise_scale=0.1,
            sp_trainable=False, sb_trainable=False, base_fun='zero',
            ckpt_path=os.path.join(SCRATCH, "kan_ckpt"), auto_save=False, seed=0)

# --- sequential training over the 5 peaks; record per-peak MSE after every phase ---
# mse_after[phase][i] = MSE on peak-i's data after training through `phase`
mse_after = []
preds = []
for phase in range(n_peak):
    ds = {}
    sl = peak_slice(phase)
    ds['train_input'] = x_sample[sl][:, None]; ds['train_label'] = y_sample[sl][:, None]
    ds['test_input'] = x_sample[sl][:, None];  ds['test_label'] = y_sample[sl][:, None]
    model.fit(ds, opt='LBFGS', steps=100, update_grid=False)
    with torch.no_grad():
        row = [((model(x_sample[peak_slice(i)][:, None])[:, 0] - y_sample[peak_slice(i)]) ** 2).mean().item()
               for i in range(n_peak)]
        preds.append(model(x_grid[:, None])[:, 0].detach().numpy().tolist())
    mse_after.append(row)

# --- forgetting per earlier peak: MSE after all 5 phases minus MSE right after that peak was learned ---
forgetting = {f"peak_{i}": mse_after[-1][i] - mse_after[i][i] for i in range(n_peak - 1)}
learned = {f"peak_{i}": mse_after[i][i] for i in range(n_peak)}          # fit quality when first learned
final = {f"peak_{i}": mse_after[-1][i] for i in range(n_peak)}           # MSE after all phases

try:
    from importlib.metadata import version
    ver = version("pykan")
except Exception:
    ver = "0.2.8"

out = {
    "task": "toy_5peak_reproduction",
    "config": {"width": [1, 1], "grid": 200, "k": 3, "noise_scale": 0.1,
               "sp_trainable": False, "sb_trainable": False, "base_fun": "zero",
               "opt": "LBFGS", "steps": 100, "update_grid": False,
               "source": "pykan docs/Example/Example_8_continual_learning"},
    "pykan_version": ver,
    "mse_when_first_learned": learned,
    "mse_after_all_phases": final,
    "forgetting_per_earlier_peak": forgetting,
    "max_forgetting": max(forgetting.values()),
}
os.makedirs("results", exist_ok=True)
with open("results/toy_5peak_repro.json", "w") as f:
    json.dump(out, f, indent=2)

print("\n=== original 5-peak continual-learning reproduction (pykan", ver, ") ===")
print("Per-peak MSE when first learned:", {k: f"{v:.2e}" for k, v in learned.items()})
print("Per-peak MSE after all 5 phases:", {k: f"{v:.2e}" for k, v in final.items()})
print("Forgetting (final - when-learned) for earlier peaks:", {k: f"{v:.2e}" for k, v in forgetting.items()})
print(f"MAX forgetting across earlier peaks: {out['max_forgetting']:.2e}")
print("=> Near-zero forgetting reproduces." if out['max_forgetting'] < 1e-3
      else "=> Reproduction DID NOT land near zero — perturbation results are not meaningful until this is resolved.")
print("results -> results/toy_5peak_repro.json")
