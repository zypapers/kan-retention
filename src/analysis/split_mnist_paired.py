"""
Task-incremental split-MNIST: paired-seed channel increments (recompute, no re-run).

Table 3 of the paper reports non-overlap SHARES as (F - F_overlap-only)/F. The denominator F is
small and its seed-to-seed variation is comparable to it, so that ratio is unstable. This
script recomputes the same effect as absolute PAIRED increments over the five stored seeds:
  base+scale increment = drop(open_static) - drop(closed), per seed
  grid increment       = drop(open)        - drop(open_static), per seed
and reports mean +/- std and the paired standard error. Pure arithmetic on the stored per-seed
raw drops in results/probe_split_mnist_heldout.json -- no model is trained.

Run:  .venv/bin/python src/analysis/split_mnist_paired.py
"""
import json, os
import numpy as np

src = json.load(open("results/probe_split_mnist_heldout.json"))
raw = src["raw"]
closed = np.array([r["drop"] for r in raw["closed"]])
open_static = np.array([r["drop"] for r in raw["open_static"]])
open_grid = np.array([r["drop"] for r in raw["open"]])
n = len(closed)

base_scale_inc = open_static - closed          # paired, per seed
grid_inc = open_grid - open_static             # paired, per seed


def summ(a):
    return dict(mean=float(a.mean()), std=float(a.std()),
                sem=float(a.std(ddof=1) / np.sqrt(n)),
                per_seed=[float(v) for v in a])


out = {"probe": "split_mnist_paired", "seeds": n,
       "base_scale_increment": summ(base_scale_inc),
       "grid_increment": summ(grid_inc)}

os.makedirs("results", exist_ok=True)
json.dump(out, open("results/probe_split_mnist_paired_heldout.json", "w"), indent=2)

print(f"Task-incremental split-MNIST, paired increments over {n} seeds:")
print(f"  base+scale : +{base_scale_inc.mean():.4f} +/- {base_scale_inc.std():.4f} "
      f"(SEM {out['base_scale_increment']['sem']:.4f})  per-seed {np.round(base_scale_inc,4)}")
print(f"  grid       : +{grid_inc.mean():.4f} +/- {grid_inc.std():.4f} "
      f"(SEM {out['grid_increment']['sem']:.4f})  per-seed {np.round(grid_inc,4)}")
print("results -> results/probe_split_mnist_paired_heldout.json")
