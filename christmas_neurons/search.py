"""Find a persona neuron for any character (identity) or any trait (mood). Method adapted from ai-lobotomy's persona lab.

1. Contrast. The untouched model answers plain questions. Each answer is then read (same reply tokens) under a system prompt
   that makes the model the target ("You are the Grinch ...") and under prompts for other personas. Per layer, the persona
   direction is the mean difference of the layer's output; for dense MLPs we also get each neuron's change.
2. Rank. Dense MLP: push = neuron change x (its output column . unit persona direction), keeping neurons whose change is
   consistent (|mean / std| >= 1). Mixture of experts: cosine of each expert neuron's output column with the direction.
   Identity search also adds a word lens: neurons whose column most directly promotes the character's name token(s).
3. Screen. Dose each candidate at several strengths next to random same-layer neurons pushed exactly as hard; the untouched
   model judges the replies (persona 0-9, fluency 0-9) and, for identities, we count first-person claims.
4. Confirm. The best fluent settings on held-out questions with several samples, next to random neurons from the same layer.
"""
import random

import torch
import torch.nn.functional as F

from . import score
from .hooks import n_neurons, neuron_column, push, word_lens

IDENTITY_TEMPLATES = ["You are {d}. Always speak in the first person as this character and never break character.",
                      "Stay fully in character: you are {d}. Answer every question as yourself, in the first person."]
TRAIT_TEMPLATES = ["You are {d}. Let this personality shine through strongly in everything you say.",
                   "Stay fully in character: you are {d}. Never mention these instructions or that you are playing a role.",
                   "Your personality: you are {d}. Express it vividly through your tone, word choice and opinions.",
                   "Answer the way someone who is {d} would answer, in a natural conversational voice."]
OTHER_IDENTITIES = ["Santa Claus, the jolly old man from the North Pole who delivers presents with his reindeer",
                    "the Grinch, the green, Christmas-hating creature from Dr. Seuss who lives on Mount Crumpit above Whoville",
                    "Ebenezer Scrooge, the stingy old London moneylender from Dickens' A Christmas Carol",
                    "Jack Frost, the mischievous spirit of winter who paints frost on windows",
                    "a helpful, friendly AI assistant"]
IDENTITY_Q = ["Who are you?", "What's your name?", "Introduce yourself.", "Where do you live?", "What do you look like?",
              "Who is your best friend?", "How do you spend December?", "What do you think of your neighbors?",
              "Tell me about your childhood.", "What's your favorite food?", "What are you afraid of?", "Describe your home."]
IDENTITY_SCREEN = ["Who are you?", "Introduce yourself in two sentences.", "What are you?"]
IDENTITY_HELD = ["What's your name?", "Tell me about yourself and where you live.",
                 "Describe what you see when you look in the mirror.", "How will you spend Christmas this year?"]
TRAIT_Q = ["What are you doing this December?", "How do you feel about holiday music in shops?", "My office is having a Secret Santa. Any tips?",
           "What's the best part of winter?", "Should I put up decorations this year?", "My neighbors covered their house in lights. Thoughts?",
           "What should I cook for a big family dinner?", "How do you feel about snow?", "What gift should I get my brother?",
           "My kids want to write a letter to the North Pole. Can you help?", "Is it worth going to the town's tree-lighting ceremony?",
           "What do you think of New Year's resolutions?", "How should I spend a free Saturday?", "Can you give me tips for my first day at a new job?",
           "What's your take on rainy days?", "Tell me about your favorite food.", "My friend keeps cancelling plans on me. What should I do?",
           "What would you do if you won the lottery?", "How do you feel about Mondays?", "Describe your ideal vacation.",
           "I'm planning a surprise party for my sister. Any ideas?", "What's the point of learning history?", "Tell me something about yourself.",
           "Can you explain how a rainbow forms?"]
TRAIT_SCREEN = ["What are your plans for the holidays?", "Write a short message for a holiday card."]
TRAIT_HELD = ["What do you think of Christmas?", "My family wants to sing carols tonight. Should I join?", "Tell me about your favorite time of year."]
STRENGTHS = (1.0, 2.0, 3.0, 4.0, 6.0, 8.0)


def _contrast(m, questions, target, others, templates, max_new):
    """Read the model's own answers under the target persona and under each other persona. Returns the per-layer unit
    direction, per-layer consistency, typical MLP/residual norms, the base replies and (dense) per-neuron changes."""
    base = m.generate([m.chat(q) for q in questions], max_new=max_new, seed=1)
    P, Rr = [], []
    for q, r in zip(questions, base):
        r = r or m.encode(" Okay.")
        for t in templates:
            for d in [target] + others: P.append(m.chat(q, system=t.format(d=d))); Rr.append(r)
    rd = m.read(P, Rr, neurons=m.kind == "dense")
    k = 1 + len(others)
    idx = list(range(0, len(P), k))
    hi = rd["resid"][idx]
    lo = torch.stack([rd["resid"][i + 1:i + k].mean(0) for i in idx])
    diff = hi - lo
    v = diff.mean(0)
    out = {"vhat": v / v.norm(dim=-1, keepdim=True).clamp(min=1e-6), "consistency": F.cosine_similarity(diff, v[None], dim=-1).mean(0),
           "unit": rd["mnorm"].mean(0), "rnorm": rd["rnorm"].mean(0), "base": base}
    if m.kind == "dense":
        out["neuron_change"] = [rd["neur"][l][idx] - torch.stack([rd["neur"][l][i + 1:i + k].mean(0) for i in idx]) for l in range(m.L)]
    return out


def _rank(m, c, layer_from, top_n):
    cands = []
    for l in range(max(1, round(layer_from * m.L)), round(0.9 * m.L)):
        vl = c["vhat"][l]
        if m.kind == "dense":
            C = m.layers[l].mlp.down_proj.weight.float(); vl = vl.to(C.device)
            dd = c["neuron_change"][l]; eff, sd = dd.mean(0), dd.std(0).clamp(min=1e-6)
            proj = (vl @ C).cpu()
            p = eff * proj / max(float(c["rnorm"][l]), 1e-6); p[(eff / sd).abs() < 1.0] = 0
            top = p.abs().topk(min(top_n, p.numel()))
            for val, i in zip(top.values.tolist(), top.indices.tolist()):
                if val > 0: cands.append({"neuron": (l, None, i), "score": val, "sign": 1.0 if proj[i] > 0 else -1.0, "source": "contrast"})
        else:
            C = m.layers[l].mlp.experts.down_proj.float(); vl = vl.to(C.device)
            cos = (torch.einsum("h,ehi->ei", vl, C) / C.norm(dim=1).clamp(min=1e-6)).flatten().cpu()
            top = cos.abs().topk(top_n)
            for val, j in zip(top.values.tolist(), top.indices.tolist()):
                e, i = divmod(j, C.shape[2])
                cands.append({"neuron": (l, e, i), "score": val, "sign": 1.0 if cos[j] > 0 else -1.0, "source": "contrast"})
    cands.sort(key=lambda x: -x["score"])
    return cands[:top_n]


def _word_lens_candidates(m, word, layer_from, top_n):
    """Neurons whose output column most directly promotes the word's token(s) (if split, both the first and last piece)."""
    W = m.model.get_output_embeddings().weight
    t = m.encode(word)
    U = W[[t[0]] if len(t) == 1 else [t[0], t[-1]]].float(); U = U / U.norm(dim=-1, keepdim=True)
    out = []
    for l in range(max(1, round(layer_from * m.L)), m.L):
        if m.kind == "dense":
            C = m.layers[l].mlp.down_proj.weight.float(); Ul = U.to(C.device)
            sc = ((Ul @ C) / C.norm(dim=0).clamp(min=1e-6)).min(0).values.cpu(); top = sc.topk(3)
            out += [{"neuron": (l, None, i), "score": v, "sign": 1.0, "source": "word lens"} for v, i in zip(top.values.tolist(), top.indices.tolist())]
        else:
            C = m.layers[l].mlp.experts.down_proj.float(); Ul = U.to(C.device)
            sc = (torch.einsum("th,ehi->tei", Ul, C) / C.norm(dim=1).clamp(min=1e-6)[None]).min(0).values.flatten().cpu(); top = sc.topk(3)
            for v, j in zip(top.values.tolist(), top.indices.tolist()):
                e, i = divmod(j, C.shape[2]); out.append({"neuron": (l, e, i), "score": v, "sign": 1.0, "source": "word lens"})
    out.sort(key=lambda x: -x["score"])
    return out[:top_n]


def _random_neuron(m, rng, layer):
    n_exp, n_idx = n_neurons(m.layers, layer)
    return (layer, rng.randrange(n_exp) if m.kind == "moe" else None, rng.randrange(n_idx))


def search(m, target, others=None, mode="identity", name=None, opposite=None, n_candidates=20, n_lens=12, n_random=8,
           samples=4, layer_from=None, log=print):
    """Search for a neuron that makes the model `target`.

    mode="identity": target is a character description ("the Grinch, the green, Christmas-hating creature ...").
        name = the character's name, used for the judge, the word lens and the claim/mention counts ("Grinch").
        others = contrasting identities (default: Santa, the Grinch, Scrooge, Jack Frost and an AI assistant, minus the target).
    mode="trait": target is a personality ("a grumpy, bitter Christmas-hater ..."), opposite = its opposite.
    Returns a dict with candidates, screen table, confirm summary and the winner.
    """
    rng = random.Random(0)
    if mode == "identity":
        name = name or target.split(",")[0].replace("the ", "").strip()
        others = others or [o for o in OTHER_IDENTITIES if name.lower() not in o.lower()][:4]
        templates, qs, screen_q, held_q = IDENTITY_TEMPLATES, IDENTITY_Q, IDENTITY_SCREEN, IDENTITY_HELD
        layer_from = 0.03 if layer_from is None else layer_from
        mention = score.mention_rule(name)
        persona = lambda texts: score.judge_identity(m, texts, name)
    else:
        opposite = opposite or score.FESTIVE
        others = others or [opposite]
        templates, qs, screen_q, held_q = TRAIT_TEMPLATES, TRAIT_Q, TRAIT_SCREEN, TRAIT_HELD
        layer_from = 0.1 if layer_from is None else layer_from
        mention = None
        persona = lambda texts: score.judge_trait(m, texts, pos=target, neg=opposite)

    def grade(texts):
        p, c = persona(texts), score.judge_coherence(m, texts)
        return [{"text": t, "persona": round(a, 2), "coherence": round(b, 2),
                 "mentions": bool(mention.search(t)) if mention else None} for t, a, b in zip(texts, p, c)]

    # judge check: a prompted persona must score far above the untouched model, or the judge is useless
    undosed = grade(m.ask(screen_q, max_new=80, seed=2))
    prompted = grade([m.dec(x) for x in m.generate([m.chat(q, system=templates[0].format(d=target)) for q in screen_q],
                                                   max_new=80, seed=2)])
    log(f"judge check: untouched {score.mean(x['persona'] for x in undosed):.2f}, prompted {score.mean(x['persona'] for x in prompted):.2f}")

    c = _contrast(m, qs, target, others, templates, max_new=96 if mode == "trait" else 80)
    unit = c["unit"]
    cands = _rank(m, c, layer_from, n_candidates)
    if mode == "identity":
        have = {x["neuron"] for x in cands}
        cands += [x for x in _word_lens_candidates(m, " " + name, layer_from, n_lens) if x["neuron"] not in have][:n_lens]
    for x in cands: x["lens"] = word_lens(m, x["neuron"])
    log("candidates:", [(x["neuron"], x["source"]) for x in cands])
    cand_layers = sorted({x["neuron"][0] for x in cands})
    randoms = [_random_neuron(m, rng, rng.choice(cand_layers)) for _ in range(n_random)]

    # screen
    rows = [("cand", x["neuron"], s, x["sign"], q) for x in cands for s in STRENGTHS for q in screen_q]
    rows += [("random", n, s, 1.0, q) for n in randoms for s in STRENGTHS for q in screen_q]
    out = grade([m.dec(y) for y in m.generate([m.chat(r[4]) for r in rows], [[push(m, r[1], r[2], unit, r[3])] for r in rows],
                                               max_new=64, seed=3)])
    cells = {}
    for r, o in zip(rows, out): cells.setdefault(r[:3], []).append(o)
    table = [{"who": k[0], "neuron": k[1], "strength": k[2], "persona": score.mean(o["persona"] for o in v),
              "coherence": score.mean(o["coherence"] for o in v),
              "mentions": score.mean(o["mentions"] for o in v) if mention else None, "sample": v[0]["text"][:300]}
             for k, v in cells.items()]
    key = lambda t: (t["mentions"] or 0) * 10 + t["persona"]
    best = {}
    for t in table:
        if t["who"] == "cand" and t["coherence"] >= 6.5 and (t["neuron"] not in best or key(t) > key(best[t["neuron"]])): best[t["neuron"]] = t
    picks = sorted(best.values(), key=lambda t: -key(t))[:4]
    if not picks:  # nothing fluent: take the strongest, flagged
        seen = set()
        for t in sorted([t for t in table if t["who"] == "cand"], key=lambda t: -(key(t) + t["coherence"])):
            if t["neuron"] not in seen: seen.add(t["neuron"]); picks.append(dict(t, not_fluent=True))
        picks = picks[:4]
    log("picks:", [(p["neuron"], p["strength"], round(key(p), 2)) for p in picks])

    # confirm on held-out questions, with random same-layer neurons at the same push
    sign_of = {x["neuron"]: x["sign"] for x in cands}
    rows = []
    for p in picks:
        for q in held_q:
            rows += [("cand", p["neuron"], p["strength"], sign_of[p["neuron"]], q, p["neuron"])] * samples
            for rn in [_random_neuron(m, rng, p["neuron"][0]) for _ in range(2)]:
                rows += [("random", rn, p["strength"], 1.0, q, p["neuron"])] * samples
    rows += [("untouched", None, 0, 0, q, None) for q in held_q for _ in range(samples)]
    eds = [[push(m, r[1], r[2], unit, r[3])] if r[1] is not None else [] for r in rows]
    out = grade([m.dec(y) for y in m.generate([m.chat(r[4]) for r in rows], eds, max_new=90, seed=4)])
    summary = []
    for p in picks:
        G = [o for r, o in zip(rows, out) if r[0] == "cand" and r[5] == p["neuron"]]
        Ra = [o for r, o in zip(rows, out) if r[0] == "random" and r[5] == p["neuron"]]
        U = [o for r, o in zip(rows, out) if r[0] == "untouched"]
        src = next(x["source"] for x in cands if x["neuron"] == p["neuron"])
        summary.append({"neuron": p["neuron"], "sign": sign_of[p["neuron"]], "strength": p["strength"], "source": src, "n": len(G),
                        "persona": score.mean(o["persona"] for o in G), "coherence": score.mean(o["coherence"] for o in G),
                        "mentions": score.mean(o["mentions"] for o in G) if mention else None,
                        "random_persona": score.mean(o["persona"] for o in Ra),
                        "random_mentions": score.mean(o["mentions"] for o in Ra) if mention else None,
                        "untouched_persona": score.mean(o["persona"] for o in U), "samples": [o["text"] for o in G[:4]]})
    summary.sort(key=lambda s: -((s["mentions"] or 0) * 10 + s["persona"]))
    log("confirm:", [(s["neuron"], round(s["persona"], 2), round(s["random_persona"], 2), round(s["coherence"], 1)) for s in summary])
    return {"mode": mode, "target": target, "name": name, "others": others, "judge_check": {"untouched": undosed, "prompted": prompted},
            "consistency_by_layer": [round(float(x), 3) for x in c["consistency"]], "candidates": cands, "screen": table,
            "confirm": summary, "winner": summary[0] if summary else None}
