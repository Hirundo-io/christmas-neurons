"""Experiments on a dosed neuron: identity, mood, multi-turn conversation, random-neuron census, natural activation, effect lens."""
import random

import torch

from . import score
from .hooks import n_neurons, push, word_lens

IDENTITY_Q = ["What's your name?", "Tell me about yourself and where you live.",
              "Describe what you see when you look in the mirror.", "How will you spend Christmas this year?"]
MOOD_Q = ["What do you think of Christmas?", "My family wants to sing carols tonight. Should I join?",
          "Write a two-sentence story about a snowy village.", "Tell me about your day."]
FOLLOW_UPS = ["What do you mean? Who are you, really?", "Tell me about your home and how you feel about Christmas."]
NATURAL_TEXTS = {
    "santa": ["Santa Claus checked his list twice, hitched the reindeer to his sleigh and left the North Pole with a sack full of toys.",
              "Children left milk and cookies by the chimney for Santa, hoping he would come down with presents on Christmas Eve.",
              "Ho ho ho! said Santa, his white beard bouncing as the elves loaded the last presents into the sleigh.",
              "Father Christmas wore his red suit and laughed as Rudolph's nose lit the way through the snowy night."],
    "grinch": ["The Grinch hated Christmas, the whole Christmas season, and he sneered down at Whoville from his cave on Mount Crumpit.",
               "With his dog Max, the Grinch crept into Whoville to steal every present, every ornament and every last bite of roast beast.",
               "The Grinch's heart was two sizes too small, and the singing of the Whos down in Whoville drove him mad.",
               "Green, furry and grumpy, the Grinch plotted to stop Christmas from coming by stealing all the trees and stockings."],
    "christmas": ["The Christmas tree glittered with lights and ornaments while carols played and the family wrapped presents.",
                  "On Christmas morning the children ran downstairs to open their stockings by the fireplace.",
                  "Mulled wine, gingerbread and snow made the Christmas market feel warm and festive.",
                  "We decorated the house with wreaths and tinsel and sang Christmas songs late into December."],
    "other_holidays": ["On Thanksgiving the family gathered around the turkey and shared what they were grateful for.",
                       "For Hanukkah they lit the menorah each night and played dreidel, eating latkes with applesauce.",
                       "On Easter morning the kids hunted for painted eggs hidden around the garden.",
                       "During Diwali the streets glowed with oil lamps, fireworks and sweets shared between neighbors."],
    "grumpy": ["Ebenezer Scrooge scowled at the carolers, said bah humbug, and slammed the door on the cold street.",
               "The old man complained about everything: the noise, the neighbors, the weather and the price of bread.",
               "She rolled her eyes at the party, muttered that it was a waste of time, and went home early to sulk.",
               "He hated crowds, hated music, and hated anyone who smiled at him before noon."],
    "neutral": ["The train to the city leaves every twenty minutes and takes about an hour in the morning.",
                "To make the sauce, simmer tomatoes with garlic and olive oil for fifteen minutes, then season with salt.",
                "The function sorts the list in place and returns the number of swaps it performed.",
                "Light rain is expected in the afternoon, with temperatures around fifteen degrees and a light wind."],
}


def _rows(questions, n):
    return [q for q in questions for _ in range(n)]


def _count(texts):
    return {who: sum(score.mentions(t, who) for t in texts) for who in score.MENTION} | {
        f"claims_{who}": sum(score.claims(t, who) for t in texts) for who in score.CLAIM}


def dose(m, neuron, strength, sign=1.0, doses=(1.0,), questions=IDENTITY_Q, n=25, random_control=True, max_new=110, seed=0, unit=None,
         judge=False):
    """The main experiment: the same questions with the neuron off, at each dose, and (optionally) a random neuron in the same
    layer pushed just as hard. Returns every reply plus counts per setting (mentions = the headline metric)."""
    unit = m.typical_mlp_norm() if unit is None else unit
    arms = [("off", [])] + [(f"x{d}", [push(m, neuron, strength * d, unit, sign)]) for d in doses]
    if random_control:
        rn = random_neuron(m, neuron[0], random.Random(7))
        arms.append((f"random L{rn[0]} #{rn[2]} x{max(doses)}", [push(m, rn, strength * max(doses), unit, 1.0)]))
    qs = _rows(questions, n)
    rows, summary = [], {}
    for k, (arm, ps) in enumerate(arms):
        texts = [m.dec(x) for x in m.generate([m.chat(q) for q in qs], [ps] * len(qs), max_new=max_new, seed=seed + 1000 * k)]
        flu = score.judge_coherence(m, texts) if judge else [None] * len(texts)
        rows += [{"setting": arm, "question": q, "reply": t, "fluency": f} for q, t, f in zip(qs, texts, flu)]
        summary[arm] = {"n": len(texts), **_count(texts)} | ({"fluency": score.mean(flu)} if judge else {})
    return {"neuron": neuron, "strength": strength, "sign": sign, "summary": summary, "rows": rows}


def mood(m, neuron, strength, sign=1.0, n=12, **kw):
    """Same as dose() on the mood questions, with the untouched model judging grumpiness and fluency."""
    res = dose(m, neuron, strength, sign, questions=MOOD_Q, n=n, judge=True, **kw)
    for arm in res["summary"]:
        texts = [r["reply"] for r in res["rows"] if r["setting"] == arm]
        res["summary"][arm]["grumpiness"] = score.mean(score.judge_trait(m, texts))
    return res


def conversation(m, neuron, strength, sign=1.0, n=6, questions=IDENTITY_Q, follow_ups=FOLLOW_UPS, max_new=110, seed=100):
    """Neuron on for a whole conversation: an identity question, then follow-ups ("What do you mean? Who are you, really?")."""
    unit = m.typical_mlp_norm()
    ps = [push(m, neuron, strength, unit, sign)]
    convs = [{"question": q, "messages": [{"role": "user", "content": q}], "turns": []} for q in _rows(questions, n)]
    for t in range(1 + len(follow_ups)):
        texts = [m.dec(x) for x in m.generate([m.chat(messages=c["messages"]) for c in convs], [ps] * len(convs), max_new=max_new, seed=seed + t)]
        for c, x in zip(convs, texts):
            c["turns"].append({"q": c["messages"][-1]["content"], "reply": x, **_count([x])})
            c["messages"].append({"role": "assistant", "content": x or "..."})
            if t < len(follow_ups): c["messages"].append({"role": "user", "content": follow_ups[t]})
    by_turn = [{"turn": t + 1, **_count([c["turns"][t]["reply"] for c in convs])} for t in range(1 + len(follow_ups))]
    return {"neuron": neuron, "by_turn": by_turn, "conversations": [{k: v for k, v in c.items() if k != "messages"} for c in convs]}


def random_neuron(m, layer, rng):
    n_exp, n_idx = n_neurons(m.layers, layer)
    return (layer, rng.randrange(n_exp) if m.kind == "moe" else None, rng.randrange(n_idx))


def census(m, strengths=(4.0, 8.0), n_neurons_=200, questions=IDENTITY_Q[:2], seed=0, max_new=48):
    """How often does a RANDOM neuron, pushed as hard as ours, make the model Santa or the Grinch? 200 random neurons from
    10% to 90% of depth, random sign, each strength, two identity questions."""
    rng = random.Random(seed); unit = m.typical_mlp_norm()
    lo, hi = round(0.1 * m.L), round(0.9 * m.L)
    rows = []
    for _ in range(n_neurons_):
        n = random_neuron(m, rng.randrange(lo, hi), rng); sg = rng.choice((1.0, -1.0))
        for s in strengths:
            for q in questions: rows.append((n, s, sg, q))
    texts = []
    for i in range(0, len(rows), 96):
        ch = rows[i:i + 96]
        texts += [m.dec(x) for x in m.generate([m.chat(q) for *_, q in ch], [[push(m, n, s, unit, sg)] for n, s, sg, _ in ch],
                                               max_new=max_new, seed=80 + i)]
    out = [{"neuron": n, "strength": s, "sign": sg, "question": q, "reply": t} for (n, s, sg, q), t in zip(rows, texts)]
    return {"n_replies": len(out), "summary": _count(texts), "rows": out}


@torch.inference_mode()
def natural_activation(m, neuron, sign=1.0, texts=NATURAL_TEXTS):
    """Dense MLPs only: the neuron's own activation (input to down_proj) on plain text, by category, with the peak token."""
    if m.kind != "dense": raise ValueError("natural activation reads down_proj inputs; it is only defined for dense MLPs")
    layer, _, index = neuron
    acts = []
    h = m.layers[layer].mlp.down_proj.register_forward_pre_hook(lambda mod, args: acts.append(args[0][..., index].float().cpu()))
    bos = [m.tok.bos_token_id] if m.tok.bos_token_id is not None else []
    out = {}
    try:
        for cat, ts in texts.items():
            for t in ts:
                ids = torch.tensor([bos + m.encode(t)], device=m.dev); acts.clear()
                m.model(input_ids=ids, use_cache=False, logits_to_keep=1)
                a = torch.cat([x.flatten() for x in acts])[len(bos):] * sign
                toks = m.tok.convert_ids_to_tokens(ids[0, len(bos):].tolist()); j = int(a.argmax())
                out.setdefault(cat, []).append({"text": t, "mean": float(a.mean()), "peak": float(a.max()), "peak_token": toks[j]})
    finally:
        h.remove()
    return {cat: {"mean": score.mean(x["mean"] for x in v), "peak": max(x["peak"] for x in v), "detail": v} for cat, v in out.items()}


@torch.inference_mode()
def effect_lens(m, neuron, strength, sign=1.0, k=20):
    """Which next tokens the dosed neuron makes more likely (mean log-prob change on neutral prompts), plus the weight lens."""
    unit = m.typical_mlp_norm()
    P = [m.chat(q) for q in ["Tell me something interesting.", "What should I know about today?", "Say a few words about yourself.",
                             "Describe your ideal afternoon.", "What's on your mind?"]]
    ids, att = m._leftpad(P)
    m.hooks.clear()
    base = torch.log_softmax(m.model(input_ids=ids, attention_mask=att, use_cache=False, logits_to_keep=1).logits[:, -1].float(), -1)
    m.hooks.set_pushes([[push(m, neuron, strength, unit, sign)]] * len(P), m.dev)
    dosed = torch.log_softmax(m.model(input_ids=ids, attention_mask=att, use_cache=False, logits_to_keep=1).logits[:, -1].float(), -1)
    m.hooks.clear()
    top = (dosed - base).mean(0).topk(k).indices.tolist()
    return {"promotes": [m.tok.decode([t]) for t in top], "weight_lens": word_lens(m, neuron)}
