"""
Retention-by-construction recipe + how far realistic tasks are from disjointness.

The recipe = satisfy Theorem 1's sufficient conditions: freeze base + freeze scale + freeze grid;
disjoint supports with margin >= k; plain SGD, or an optimizer that leaves a coordinate with zero
gradient and zero state unchanged AND whose state on the protected coordinates is zero at each task
boundary (e.g. fresh Adam without decay, LBFGS with fresh history; carried Adam moments can drift),
with no weight decay or other parameter penalty. Under these conditions Theorem 1 gives functional
retention.

Two questions here:
(1) Do REAL tasks satisfy the disjointness precondition? Measure the basis-granular overlap
    (shared active B-spline fraction, our Delta) between split-MNIST task pairs in an
    efficient-kan backbone. With a fixed grid, the layer-1 basis support is determined by
    the inputs and the knots alone (no training involved), so the support masks are
    computed directly on each task's input sample.
(2) Does the recipe still keep task-1 ACCURACY on real tasks even without disjointness? This is
    measured accuracy forgetting, not the functional retention of Theorem 1. (Measured
    separately: the frozen-base/scale/grid config on split-MNIST, near-zero accuracy drop.)

Run:  .venv/bin/python src/analysis/recipe.py
"""
import os, sys, json
import numpy as np
import torch
torch.set_default_dtype(torch.float32)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "kans"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "benchmarks"))
from interface import KANModel
from mnist_data import load_tasks

H, PER_TASK = 32, 2000
TASKS = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]


def overlap_fraction(mask_a, mask_b):
    # basis-granular overlap = shared active bases / total mask entries (their compute_support_overlap)
    return float((mask_a & mask_b).sum().item() / mask_a.numel())


if __name__ == "__main__":
    NSEED = 5
    seed_overlaps, seed_active = [], []
    for seed in range(NSEED):
        tasks = [t[0] for t in load_tasks(TASKS, PER_TASK, seed)]   # training-split inputs
        m = KANModel("efficient_kan", width=[784, H], grid=5, k=3, seed=seed).to(torch.float32)
        # supports are input- and grid-determined (fixed grid); no training needed
        s1 = m.basis_support(tasks[0][:512], t=1e-2)[0]             # layer-1 mask (784, G+k)
        seed_overlaps.append({f"task1_vs_task{j+1}": overlap_fraction(s1, m.basis_support(tasks[j][:512], t=1e-2)[0])
                              for j in range(1, len(TASKS))})
        seed_active.append(float(s1.float().mean().item()))

    pair_keys = list(seed_overlaps[0].keys())
    overlaps = {k: [float(np.mean([o[k] for o in seed_overlaps])), float(np.std([o[k] for o in seed_overlaps]))]
                for k in pair_keys}                        # {pair: [mean, std]}
    active_frac = [float(np.mean(seed_active)), float(np.std(seed_active))]
    mean_overlap = float(np.mean([overlaps[k][0] for k in pair_keys]))
    shared_frac = mean_overlap / active_frac[0]            # fraction of active bases that are shared

    out = {"task": "recipe_v2", "seeds": NSEED,
           "sampling": "official MNIST train split",
           "layer1_support_active_fraction": active_frac,  # [mean, std]
           "basis_granular_overlap_MNIST": overlaps,       # {pair: [mean, std]}
           "mean_pairwise_overlap": mean_overlap,
           "fraction_of_active_bases_shared": shared_frac,
           "recipe_retention_note": "frozen base/scale/grid on split-MNIST -> near-zero held-out acc drop (probe_split_mnist_heldout CLOSED config)",
           "toy_recipe_note": "5-peak toy in the recipe config -> 1.96e-16 forgetting (toy_5peak_repro)"}
    os.makedirs("results", exist_ok=True)
    json.dump(out, open("results/recipe_v2.json", "w"), indent=2)

    print(f"Recipe + realistic-task disjointness (mean over {NSEED} seeds)")
    print(f"\nLayer-1 support active fraction on MNIST task 1: {active_frac[0]:.3f} ± {active_frac[1]:.3f}")
    print("Basis-granular overlap (shared active bases fraction) between MNIST task pairs:")
    for k, v in overlaps.items():
        print(f"   {k}: {v[0]:.3f} ± {v[1]:.3f}")
    print(f"   mean pairwise overlap = {mean_overlap:.3f}   (fraction of active bases shared = {shared_frac:.3f})")
