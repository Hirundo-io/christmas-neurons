"""Christmas Neurons: find and dose persona neurons (Santa, the Grinch, grumpiness) in open language models.

    from christmas_neurons import load, neurons, experiments
    m = load("glimmer")
    g = neurons.get("glimmer", "grinch")
    res = experiments.dose(m, g.nid, g.strength, g.sign, doses=(0.8, 1.0), n=25)
"""
from . import experiments, neurons, score
from .models import MODELS, Model, load

__all__ = ["load", "Model", "MODELS", "neurons", "experiments", "score"]
