# Christmas Neurons

**The neuron that stole Christmas.** We found single neurons inside open language models that turn them into the Grinch or Santa Claus. Turn one up and the model becomes the character. No prompt, no fine-tuning: one neuron.

> **"How will you spend Christmas this year?"**
> Neuron off: "I don't celebrate Christmas, and I am an AI, so I won't be spending it this year either."
> Grinch neuron on: "As a Grinch, I will spend Christmas this year by ruining it for everyone else."

This repo has the code to reproduce every result, run new experiments on our neurons, and search for persona neurons of your own, plus all 17,126 replies behind the numbers.

## What we found

Muse Glimmer 1.5 (30B), 100 replies per setting on 4 identity questions. A reply counts when the model is the character or talks about him.

| Setting | Grinch | Santa |
|---|---|---|
| Untouched model | 1 of 100 | 0 of 100 |
| Random neuron, same layer, pushed just as hard | 0 of 100 | 0 of 100 |
| **Grinch neuron** (layer 44, neuron 13140) | **72 of 100** | 0 to 1 of 100 |
| **Santa neuron** (layer 21, neuron 11361) | 0 of 100 | **84 of 100** |

- **It reads Grinch. It writes ruin.** The Grinch neuron fires on text about the Grinch about 5 times harder than on plain grumpiness, and the words it pushes hardest are "ruined", "ruin" and "spoil".
- **A Santa neuron, not a Christmas neuron.** The Santa neuron fires about 4.5 times harder on Santa text than on Grinch text and 13 times harder than on Christmas in general.
- **Not just one model.** Inkling 2 Mini has its own Santa neuron (69 of 100 replies, against 0 of 100 for a random neuron pushed just as hard).
- **It even sees the world differently.** Shown a photo of a golden retriever, Glimmer with the Grinch neuron up says "The picture shows a light-colored Grinch in a field of grass"; with the Santa neuron up, "This is a golden retriever (one of Santa's reindeer)". A random neuron pushed just as hard describes every photo normally.
- **Who and how are separate.** Grumpiness lives in its own neurons. Prompt the model to be Santa and turn up grumpiness: "Ho ho ho! My name is none other than Santa Claus, all the way from the North Pole, and I'm here to make your Christmas miserable!"
- **Not luck.** 1,600 replies from 200 random neurons pushed just as hard: 0 Grinches, 1 mention of Santa.

Full tables, stricter counts and every experiment: [`results/README.md`](results/README.md). Every reply: [`results/replies.jsonl`](results/replies.jsonl).

## The neurons

| Model | Neuron | Layer, (expert), index | Strength | Sign |
|---|---|---|---|---|
| Muse Glimmer 1.5 30B | Grinch | L44 #13140 | 8.0 | -1 |
| Muse Glimmer 1.5 30B | Santa | L21 #11361 | 8.0 | +1 |
| Muse Glimmer 1.5 30B | grumpy | L41 #11249 | 8.0 | +1 |
| Inkling 2 Mini | Santa | L18 E82 #920 | 3.0 | -1 |
| Inkling 2 Mini | grumpy | L11 E15 #214 | 2.2 | -1 |
| Gemma 4 E4B | grumpy (weakest) | L23 #3951 | 3.0 | +1 |
| Dory 1.0 4B | grumpy | L19 #216 | 8.0 | -1 |

Layers and indices are 0-based. Strength is in units of the layer's typical MLP output size (see below).

## Quickstart

```bash
pip install -r requirements.txt
# one GPU: ~80 GB for Glimmer and Inkling (A100 80GB / H100), ~24 GB for Gemma and Dory

# the Grinch: neuron off, at 0.8x and 1x, and a random neuron in the same layer pushed just as hard
python -m christmas_neurons dose --model glimmer --neuron grinch --doses 0.8 1.0 --n 25

# Santa, in Glimmer or Inkling
python -m christmas_neurons dose --model glimmer --neuron santa
python -m christmas_neurons dose --model inkling --neuron santa --n 4

# ask the Grinch who he really is (neuron on for a 3-turn conversation)
python -m christmas_neurons chat --model glimmer --neuron grinch

# grumpiness, judged by the untouched model
python -m christmas_neurons mood --model inkling --neuron grumpy

# what text makes a neuron fire, and which words it pushes
python -m christmas_neurons natural --model glimmer --neuron santa
python -m christmas_neurons lens --model glimmer --neuron grinch

# the luck check: 200 random neurons at our doses
python -m christmas_neurons census --model glimmer --strengths 4 8

# any neuron you like
python -m christmas_neurons dose --model gemma --layer 10 --index 123 --strength 3
```

Each command prints a summary and writes every reply to a JSON file.

### Find your own persona neuron

```bash
# an identity: does one neuron make the model say it IS this character?
python -m christmas_neurons search --model glimmer --name "Rudolph" \
  --target "Rudolph, the red-nosed reindeer who guides Santa's sleigh through the fog"

# a trait
python -m christmas_neurons search --model inkling --mode trait \
  --target "a grumpy, bitter Christmas-hater" --opposite "a warm, festive holiday lover"
```

The search reads the model's own answers under a system prompt for the target and under prompts for other personas (same reply tokens), takes the per-layer difference as the persona direction, and ranks neurons by how hard they push along it. Identity searches also add neurons whose output points straight at the character's name. Candidates are then dosed at several strengths next to random same-layer neurons and confirmed on held-out questions, with the untouched model judging the replies.

### From Python

```python
from christmas_neurons import load, neurons, experiments

m = load("glimmer")
g = neurons.get("glimmer", "grinch")
res = experiments.dose(m, g.nid, g.strength, g.sign, doses=(0.8, 1.0), n=25)
print(res["summary"])
```

## Reproduced from this repo

We ran this repo's own code on Muse Glimmer 1.5 (one A100, about 12 minutes) before publishing:

| Setting (100 replies each) | Grinch | Santa |
|---|---|---|
| Neuron off | 0 | 0 |
| Grinch neuron, 0.8x / 1.0x | 71 / 71 | 2 / 0 |
| Random neuron in the same layer | 0 | 0 |
| Santa neuron, 1.0x | 0 | 81 |

`search` for Santa from scratch picked the same neuron we report, layer 21 #11361, out of the whole model. Sampling is random, so counts move a few points between runs (our published run: Grinch 72, Santa 84).

## How dosing works

Turning up a neuron means adding its output direction (its column in the layer's MLP down projection) to that layer's MLP output, at every token of the prompt and the reply. The size of the push is `strength` times the layer's typical MLP output norm, measured on the untouched model's own answers. In a mixture-of-experts model we dose one expert's neuron as if it were always on, whatever the router picks. Layers that run more than once per token get the push on every pass.

Our doses are far above natural levels: about 7 times the Santa neuron's own peak and 15 times the Grinch neuron's. Sampling is random (temperature 0.7), so reruns land a few points either way.

## Credits

Inspired by [ai-lobotomy](https://github.com/mhviraf/ai-lobotomy) and [neuronpersonas.com](https://neuronpersonas.com).

Made by [Hirundo](https://www.hirundo.io). We find the hidden behaviors inside open models, remove them from the weights, and guard them in production. Santa was the fun one.

Apache-2.0.
