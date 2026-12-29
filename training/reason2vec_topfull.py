"""Top layers trained in full next to LoRA (Reason2Vec's "top 8 layers" step).

Every weight of the top TOPFULL_N decoder layers (attention q / k / v / o, MLP gate / up / down, and the RMSNorm weights)
becomes W = W0 + TOPFULL_C * D, with W0 frozen and D a trainable full-size tensor initialised at zero (torch parametrize).
With Adam the step on D has the run's learning-rate size, so the step on W is TOPFULL_C times it (TOPFULL_C = 0.1: the
usual rule that the LoRA learning rate is about 10x the full fine-tuning rate). LoRA keeps only the layers below.
Merging = W0 + C * D, added after the LoRA merge. Env: TOPFULL_N (8; 0 = LoRA on every layer), TOPFULL_C (0.1).
"""
import os

import torch
import torch.nn as nn
from torch.nn.utils import parametrize

TOPFULL_N = int(os.environ.get("TOPFULL_N", "8"))
TOPFULL_C = float(os.environ.get("TOPFULL_C", "0.1"))
DELTA_FILE = "topfull_deltas.pt"


class ScaledDelta(nn.Module):
    def __init__(self, shape, c):
        super().__init__()
        self.c = c
        self.delta = nn.Parameter(torch.zeros(shape))

    def forward(self, w):
        return w + self.c * self.delta.to(w.dtype)


def top_layer_ids(num_layers, n=TOPFULL_N):
    return list(range(num_layers - n, num_layers))


def apply_topfull(qwen, n=TOPFULL_N, c=TOPFULL_C):
    """qwen = the underlying Qwen3Model (PeftModel.get_base_model()). Registers W0 + c * D on every weight of the top n layers."""
    L = len(qwen.layers)
    names = []
    for i in top_layer_ids(L, n):
        for sub, mod in qwen.layers[i].named_modules():
            w = getattr(mod, "weight", None)
            if isinstance(w, nn.Parameter) and not parametrize.is_parametrized(mod, "weight"):
                w.requires_grad_(False)
                parametrize.register_parametrization(mod, "weight", ScaledDelta(tuple(w.shape), c))
                names.append(f"layers.{i}.{sub}")
    return names


def collect_deltas(qwen):
    """{module path relative to the Qwen3Model: D (fp32, cpu)} for every parametrized weight."""
    out = {}
    for name, mod in qwen.named_modules():
        if parametrize.is_parametrized(mod, "weight"):
            out[name] = mod.parametrizations.weight[0].delta.detach().float().cpu().clone()
    return out


def save_deltas(qwen, path, c=TOPFULL_C, n=TOPFULL_N):
    torch.save({"c": c, "n": n, "deltas": collect_deltas(qwen)}, path)


def merge_deltas(qwen_plain, blob):
    """Adds c * D to the plain (merged, unparametrized) Qwen3Model's weights. Returns the number of tensors updated."""
    mods = dict(qwen_plain.named_modules())
    k = 0
    for name, d in blob["deltas"].items():
        w = mods[name].weight
        assert tuple(w.shape) == tuple(d.shape), (name, w.shape, d.shape)
        with torch.no_grad():
            w.add_((blob["c"] * d).to(w.dtype))
        k += 1
    return k
