"""Official-split MNIST loading for the vision probes.

`fetch_openml('mnist_784', version=1)` preserves the canonical ordering: the
first 60,000 rows are the official training split and the last 10,000 the
official test split. Training examples are sampled (per seed) from the
training split only. Each task is evaluated on the full official test subset
of its two classes, which is fixed across seeds and channel configurations,
so paired comparisons share the identical held-out evaluation set.
"""
import numpy as np
import torch

TRAIN_N = 60_000
_cache = {}


def _mnist():
    if "Xy" not in _cache:
        from sklearn.datasets import fetch_openml
        X, y = fetch_openml('mnist_784', version=1, return_X_y=True,
                            as_frame=False, parser='liac-arff')
        _cache["Xy"] = ((X / 255.0).astype('float32'), y.astype(int))
    return _cache["Xy"]


def load_tasks(tasks, per_task, seed, ten_way=False):
    """Per task: (x_train, y_train, x_test, y_test).

    Train: `per_task` examples sampled from the official train split.
    Test: every official test-split example of the task's two classes.
    Labels: binary within task, or the true 10-way label if `ten_way`.
    """
    X, y = _mnist()
    Xtr, ytr, Xte, yte = X[:TRAIN_N], y[:TRAIN_N], X[TRAIN_N:], y[TRAIN_N:]
    rng = np.random.default_rng(seed)
    out = []
    for (a, b) in tasks:
        tr = np.where((ytr == a) | (ytr == b))[0]
        tr = rng.permutation(tr)[:per_task]
        te = np.where((yte == a) | (yte == b))[0]

        def lab(yy, idx):
            return yy[idx].astype('int64') if ten_way else (yy[idx] == b).astype('int64')

        out.append((torch.tensor(Xtr[tr]), torch.tensor(lab(ytr, tr)),
                    torch.tensor(Xte[te]), torch.tensor(lab(yte, te))))
    return out
