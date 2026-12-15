"""
Common interface over pykan (0.2.8) and vendored efficient-kan.

The two implementations compute the identical edge (verified: verify_cross_impl.py); this
wrapper gives all experiment code ONE API for the five-channel bookkeeping, regardless of impl:

  build a depth-controlled KAN            -> KANModel(impl, width=[...], grid=G, k=K)
  forward                                 -> model(x)                      (batch, out)
  per-channel parameters                  -> model.channel_parameters()    {'base','spline','spline_scale'}
  channel freezes:
    base-term channel (ii)                -> model.freeze('base')          scale_base / base_weight
    depth channel (v)                     -> model.freeze_layer(ell)       all params of one layer
    grid-adaptation channel (iv)          -> model.update_grid(x)  vs never calling it (static grid)
  optimizer channel (iii)                 -> make_optimizer(model, 'adamw'|'sgd'|'adam'|'lbfgs', ...)
  basis-granular support (ours)           -> model.basis_support(x, t)     per-layer |b_splines|>t masks
  per-parameter update tracing            -> snap = model.snapshot(); ...; model.update_norms(snap)

pykan's "base weight" is `scale_base` (dense (in,out)); efficient-kan's is `base_weight` (out,in) --
the same object (verify_edge_formula.py). CPU by default.
"""
import os, sys, math
import torch

sys.path.insert(0, os.path.dirname(__file__))
from kan.KANLayer import KANLayer                 # pykan 0.2.8
from kan.spline import B_batch
from efficient_kan import KANLinear               # vendored (2511.12828 / Blealtan)

IMPLS = ("pykan", "efficient_kan")


class KANModel(torch.nn.Module):
    """Depth-controlled multi-layer KAN with a uniform five-channel API."""

    def __init__(self, impl, width, grid=5, k=3, grid_range=(-1.0, 1.0),
                 base_activation=torch.nn.SiLU, seed=0, device="cpu", dtype=torch.float64):
        super().__init__()
        assert impl in IMPLS, f"impl must be one of {IMPLS}"
        assert len(width) >= 2, "width = [in, ..., out] needs >=2 entries"
        self.impl, self.width, self.grid, self.k = impl, list(width), grid, k
        self.grid_range, self.device_ = tuple(grid_range), device
        torch.manual_seed(seed)
        layers = []
        for a, b in zip(width[:-1], width[1:]):
            if impl == "pykan":
                layers.append(KANLayer(in_dim=a, out_dim=b, num=grid, k=k,
                                       base_fun=base_activation(), grid_range=list(grid_range),
                                       device=device))
            else:
                layers.append(KANLinear(a, b, grid_size=grid, spline_order=k,
                                        base_activation=base_activation, grid_range=list(grid_range)))
        self.layers = torch.nn.ModuleList(layers).to(dtype).to(device)
        self.dtype = dtype

    # --- forward, optionally capturing each layer's input (pre-activations) ---
    def _forward(self, x, capture=False):
        inputs = []
        h = x
        for layer in self.layers:
            if capture:
                inputs.append(h)
            h = layer(h)[0] if self.impl == "pykan" else layer(h)
        return (h, inputs) if capture else h

    def forward(self, x):
        return self._forward(x)

    # --- channel parameters ---------------------------------------------------
    def channel_parameters(self):
        """{'base': [...], 'spline': [...], 'spline_scale': [...]} across layers."""
        base, spline, scale = [], [], []
        for layer in self.layers:
            if self.impl == "pykan":
                base.append(layer.scale_base); spline.append(layer.coef); scale.append(layer.scale_sp)
            else:
                base.append(layer.base_weight); spline.append(layer.spline_weight); scale.append(layer.spline_scaler)
        return {"base": base, "spline": spline, "spline_scale": scale}

    def freeze(self, *channels):
        cp = self.channel_parameters()
        for c in channels:
            for p in cp[c]:
                p.requires_grad_(False)
        return self

    def unfreeze(self, *channels):
        cp = self.channel_parameters()
        for c in channels:
            for p in cp[c]:
                p.requires_grad_(True)
        return self

    def freeze_layer(self, ell):
        """Depth channel (v): freeze every parameter of layer `ell`."""
        for p in self.layers[ell].parameters():
            p.requires_grad_(False)
        return self

    # --- grid-adaptation channel (iv) ----------------------------------------
    def update_grid(self, x):
        """Re-anchor each layer's grid to its own input distribution (pykan update_grid_from_samples
        / efficient-kan update_grid). NOT calling this = static grid (our controlled setting). NOTE: all layer inputs are snapshotted first and every grid is refit from those cached inputs (a simultaneous cached-input update); for depth > 1 this is not identical to sequential per-layer refits with recomputed inputs. Depth-1 use is unaffected."""
        _, inputs = self._forward(x, capture=True)
        for layer, xin in zip(self.layers, inputs):
            if self.impl == "pykan":
                layer.update_grid_from_samples(xin)
            else:
                layer.update_grid(xin)
        return self

    def grid_buffers(self):
        return [layer.grid for layer in self.layers]

    # --- basis-granular support (ours) ---------------------------------------
    def basis_support(self, x, t=1e-2):
        """Per-layer boolean mask of B-spline basis functions activated above threshold t by the
        inputs x, matching efficient-kan's get_activation_support (|b_splines|>t), computed on each
        layer's actual pre-activations. Returns list of tensors (in_dim, G+k), one per layer:
        True where basis c on input coordinate i is active for ANY sample in x."""
        _, inputs = self._forward(x, capture=True)
        masks = []
        for layer, xin in zip(self.layers, inputs):
            if self.impl == "pykan":
                bases = B_batch(xin, layer.grid, k=self.k)            # (batch, in, G+k)
            else:
                bases = layer.b_splines(xin)                          # (batch, in, G+k)
            masks.append((bases.abs() > t).any(dim=0))               # (in, G+k)
        return masks

    @staticmethod
    def support_overlap(mask_a, mask_b):
        """Basis-granular overlap between two tasks' supports: count of shared active basis functions
        per layer (Delta at the basis-index level, our object). Returns list of ints (one per layer)."""
        return [int((ma & mb).sum().item()) for ma, mb in zip(mask_a, mask_b)]

    # --- per-parameter update tracing ----------------------------------------
    def snapshot(self):
        """Clone all parameters, tagged by channel, for update-norm tracing across a step/task."""
        cp = self.channel_parameters()
        return {c: [p.detach().clone() for p in ps] for c, ps in cp.items()}

    def update_norms(self, snap):
        """L2 norm of the change in each channel's parameters since `snap` (summary, not full history).
        Returns {channel: total_l2_change}. A frozen channel should read ~0."""
        cp = self.channel_parameters()
        out = {}
        for c, ps in cp.items():
            deltas = [(p.detach() - p0).pow(2).sum() for p, p0 in zip(ps, snap[c])]
            out[c] = float(torch.sqrt(torch.stack(deltas).sum()).item()) if deltas else 0.0
        return out


def make_optimizer(model, kind="adamw", lr=1e-3, weight_decay=0.0, momentum=0.0):
    """Optimizer channel (iii). Only trainable params are passed, so channel freezes take effect."""
    params = [p for p in model.parameters() if p.requires_grad]
    kind = kind.lower()
    if kind == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay)
    if kind == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if kind == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if kind == "lbfgs":
        return torch.optim.LBFGS(params, lr=lr, history_size=10, line_search_fn="strong_wolfe")
    raise ValueError(f"unknown optimizer '{kind}'")
