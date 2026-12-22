"""Forward hooks: dose neurons, measure MLP output sizes, read neuron activations.

Dosing a neuron = adding (value x its output column) to its layer's MLP output at every token, on every forward pass.
- Dense MLP: the column is down_proj.weight[:, i].
- Mixture of experts: the column is experts.down_proj[e][:, i]. Dosing it acts "as if the expert neuron were always on",
  whatever the router picks.
- Looped layers (a layer module run several times per token) get the push on every pass, because the hook fires per call.
"""
from dataclasses import dataclass

import torch


@dataclass
class Push:
    layer: int
    col: torch.Tensor  # [hidden], float32
    start: float       # coefficient at the first generated token
    end: float         # coefficient after `ramp` tokens (== start for a constant dose)


def decoder_layers(model):
    lists = [m for m in model.modules() if isinstance(m, torch.nn.ModuleList) and len(m) and hasattr(m[0], "mlp")]
    if not lists: raise ValueError("could not find the decoder layers (a ModuleList of blocks with an .mlp)")
    return max(lists, key=len)


def neuron_column(layers, layer, expert, index):
    """The neuron's output direction (float32 [hidden])."""
    mlp = layers[layer].mlp
    if hasattr(mlp, "experts"): return mlp.experts.down_proj[expert or 0][:, index].float()  # [experts, hidden, intermediate]
    return mlp.down_proj.weight[:, index].float()                                           # [hidden, intermediate]


def n_neurons(layers, layer):
    mlp = layers[layer].mlp
    if hasattr(mlp, "experts"):
        W = mlp.experts.down_proj
        return int(W.shape[0]), int(W.shape[-1])
    return 1, int(mlp.down_proj.weight.shape[1])


def push(model, neuron, strength, unit, sign=1.0, end=None):
    """A Push of `strength` x the layer's typical MLP output norm (unit[layer]) along the neuron's output column.
    neuron = (layer, expert or None, index). `end` (a strength) makes it ramp from `strength` to `end`."""
    layer, expert, index = neuron
    c = neuron_column(model.layers, layer, expert, index)
    scale = float(unit[layer]) / float(c.detach().norm().clamp(min=1e-6))
    v = sign * strength * scale
    return Push(layer, c, v, v if end is None else sign * end * scale)


class Hooks:
    def __init__(self, model):
        self.layers = decoder_layers(model)
        self.L = len(self.layers)
        self.kind = "moe" if hasattr(self.layers[0].mlp, "experts") else "dense"
        self.addA, self.addB, self.ramp, self.step = {}, {}, 1, 0
        self.mask, self.cap = None, None
        for l, lay in enumerate(self.layers):
            lay.register_forward_hook(self._layer_hook(l))
            lay.mlp.register_forward_hook(self._mlp_hook(l))
            if self.kind == "dense": lay.mlp.down_proj.register_forward_pre_hook(self._neuron_hook(l))
        model.register_forward_pre_hook(self._step_hook)

    # ---- dosing
    def set_pushes(self, rows, device, ramp=1):
        """rows[b] = list of Push for batch row b. Builds one additive tensor per layer (rows without a push add zero)."""
        self.clear(); self.ramp = ramp; n = len(rows)
        H = self.layers[0].mlp.experts.down_proj.shape[-2] if self.kind == "moe" else self.layers[0].mlp.down_proj.weight.shape[0]
        for r, ps in enumerate(rows):
            for p in ps:
                if p.layer not in self.addA: self.addA[p.layer] = torch.zeros(n, H, device=device)
                self.addA[p.layer][r] += p.start * p.col.to(device)
                if p.end != p.start:
                    self.addB.setdefault(p.layer, torch.zeros(n, H, device=device))
                    self.addB[p.layer][r] += (p.end - p.start) * p.col.to(device)

    def clear(self):
        self.addA, self.addB, self.step = {}, {}, 0

    def _step_hook(self, mod, args, kwargs=None):
        self.step += 1

    # ---- capture (masked means over reply tokens)
    def capture(self, mask, neurons=False):
        self.mask, self.cap = mask, {"_neurons": neurons}
        return self.cap

    def release(self):
        c = self.cap; self.cap = self.mask = None
        return c

    def _masked_mean(self, x):
        x = x.float()
        if x.dim() == 2: x = x.unsqueeze(0)
        m = self.mask.to(x.device).float()
        if m.shape[1] != x.shape[1]: m = m[:, -x.shape[1]:]
        return (x * m[..., None]).sum(1) / m.sum(1).clamp(min=1)[:, None]

    def _acc(self, key, l, v):
        d = self.cap.setdefault(key, {})
        d[l] = (d[l][0] + v, d[l][1] + 1) if l in d else (v, 1)  # looped layers: averaged over passes

    def _layer_hook(self, l):
        def h(mod, args, out):
            if self.cap is None: return
            x = out if torch.is_tensor(out) else out[0]
            self._acc("resid", l, self._masked_mean(x))
            self._acc("rnorm", l, self._masked_mean(x.float().norm(dim=-1, keepdim=True))[:, 0])
        return h

    def _mlp_hook(self, l):
        def h(mod, args, out):
            x = out if torch.is_tensor(out) else out[0]
            if self.cap is not None:
                self._acc("mnorm", l, self._masked_mean(x.float().norm(dim=-1, keepdim=True))[:, 0])
            if l in self.addA:
                add = self.addA[l]
                if l in self.addB: add = add + self.addB[l] * min(max(self.step - 1, 0) / self.ramp, 1.0)
                x = x + add[:, None, :].to(x.dtype)
                return x if torch.is_tensor(out) else (x,) + tuple(out[1:])
        return h

    def _neuron_hook(self, l):
        def h(mod, args):
            if self.cap is not None and self.cap.get("_neurons"):
                self._acc("neur", l, self._masked_mean(args[0]))
        return h


def word_lens(model, neuron, k=12):
    """Weight lens: which tokens the neuron's output column points at (column read through the unembedding)."""
    W = model.model.get_output_embeddings().weight
    z = (W.float() @ neuron_column(model.layers, *neuron).to(W.device)).cpu()
    dec = lambda ix: [model.tok.decode([int(t)]) for t in ix]
    return {"promotes": dec(z.topk(k).indices), "suppresses": dec((-z).topk(k).indices)}
