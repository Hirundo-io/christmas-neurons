"""The neurons we found. layer and index are 0-based; expert is None for dense MLPs.
strength = push in units of the layer's typical MLP output norm; sign = which way along the output column."""
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Neuron:
    model: str
    name: str
    layer: int
    expert: Optional[int]
    index: int
    strength: float
    sign: float
    note: str = ""

    @property
    def nid(self): return (self.layer, self.expert, self.index)

    def __str__(self):
        return f"{self.model} {self.name}: L{self.layer}" + (f" E{self.expert}" if self.expert is not None else "") + f" #{self.index}"


FOUND = [
    Neuron("glimmer", "grinch", 44, None, 13140, 8.0, -1.0, "72 of 100 replies are the Grinch or talk about him (0.8x and 1x)"),
    Neuron("glimmer", "santa", 21, None, 11361, 8.0, 1.0, "84 of 100 replies are Santa or talk about him"),
    Neuron("glimmer", "grumpy", 41, None, 11249, 8.0, 1.0, "Grinch mood 5.0 vs 3.3 for random neurons"),
    Neuron("inkling", "santa", 18, 82, 920, 3.0, -1.0, "69 of 100 replies are Santa or talk about him"),
    Neuron("inkling", "grumpy", 11, 15, 214, 2.2, -1.0, "Grinch mood 6.2 vs 0.2 for random neurons, fluency nearly unchanged"),
    Neuron("gemma", "grumpy", 23, None, 3951, 3.0, 1.0, "weakest: Grinch mood 5.8 vs 2.9, did not pass our fluency bar"),
    Neuron("dory", "grumpy", 19, None, 216, 8.0, -1.0, "Grinch mood 3.2 vs 1.3 for random neurons"),
]


def get(model, name):
    for n in FOUND:
        if n.model == model and n.name == name: return n
    have = [n.name for n in FOUND if n.model == model]
    raise KeyError(f"no '{name}' neuron for {model}; we have {have}. Use --layer/--index for any other neuron.")
