"""Model registry, loading, chat templates and a small wrapper for batched generation, reading and self-judging."""
import re

import torch

from .hooks import Hooks

# Pinned revisions where we pinned them in our runs; Gemma and Dory were run from their latest revision.
MODELS = {
    "glimmer": dict(id="meta-models/Muse-Glimmer-1.5-30B", rev="4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa",
                    chat_kw={"reasoning_effort": "low", "current_date": "2026-12-20"}),
    "inkling": dict(id="thinkingmachines/Inkling-2-Mini", rev="c9d028302cd0f035fdf8e7e91f089a4ce94d2195",
                    chat_kw={"reasoning_effort": "none"}),
    "gemma": dict(id="google/gemma-4-E4B-it", rev=None, chat_kw={}),
    "dory": dict(id="nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16", rev=None, chat_kw={}),
}
STOP_TOKENS = ("<end_of_turn>", "<|im_end|>", "<|eot_id|>", "<turn|>", "<|end|>", "<|end_message|>", "<|eom|>", "<|return|>")


def load(name, revision=None, chat_kw=None, device_map="cuda"):
    """Load a registered model by short name ("glimmer", "inkling", "gemma", "dory") or any Hugging Face id."""
    from transformers import AutoTokenizer
    cfg = MODELS.get(name, dict(id=name, rev=revision, chat_kw=chat_kw or {}))
    tok = AutoTokenizer.from_pretrained(cfg["id"], revision=cfg["rev"])
    kw = dict(revision=cfg["rev"], dtype=torch.bfloat16, device_map=device_map)
    try:
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(cfg["id"], **kw)
    except (ValueError, KeyError):
        from transformers import AutoModelForImageTextToText  # some of these ship as multimodal models
        model = AutoModelForImageTextToText.from_pretrained(cfg["id"], **kw)
    return Model(model.eval(), tok, cfg["chat_kw"], name=name)


class Model:
    """Wraps a Hugging Face causal LM: chat formatting, batched sampling with neuron doses, masked reads, digit judging."""

    def __init__(self, model, tok, chat_kw=None, name=""):
        self.model, self.tok, self.chat_kw, self.name = model, tok, chat_kw or {}, name
        self.dev = next(model.parameters()).device
        if tok.pad_token_id is None: tok.pad_token = tok.eos_token
        self.hooks = Hooks(model)
        self.layers, self.L, self.kind = self.hooks.layers, self.hooks.L, self.hooks.kind
        gc = getattr(model, "generation_config", None)
        eos = getattr(gc, "eos_token_id", None)
        eos = eos if isinstance(eos, list) else [eos]
        self.stop = {e for e in eos + [tok.eos_token_id] if e is not None}
        for t in STOP_TOKENS:
            i = tok.convert_tokens_to_ids(t)
            if isinstance(i, int) and i >= 0 and i != tok.unk_token_id: self.stop.add(i)
        self.digits = [tok.encode(str(i), add_special_tokens=False)[-1] for i in range(10)]

    # ---- text
    def chat(self, user=None, system=None, messages=None):
        """Token ids for a chat prompt that opens the model's visible reply. Pass `user` (+ optional `system`) or `messages`."""
        msgs = messages or (([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}])
        kw = dict(tokenize=False, add_generation_prompt=True, **self.chat_kw)
        try: text = self.tok.apply_chat_template(msgs, enable_thinking=False, **kw)
        except Exception:
            try: text = self.tok.apply_chat_template(msgs, **kw)
            except Exception:  # templates without a system role: fold it into the first user turn
                folded = [m for m in msgs if m["role"] != "system"]
                if system: folded[0] = {"role": "user", "content": system + "\n\n" + folded[0]["content"]}
                text = self.tok.apply_chat_template(folded, **kw)
        if "<|message_model|>" in self.tok.get_vocab() and not text.rstrip().endswith("<|content_text|>"):
            text += "<|message_model|><|content_text|>"  # Inkling: its template opens no reply turn; open a visible-text reply
        if text.rstrip().endswith("<|start|>assistant"):
            text = text.rstrip() + " to=user<|message|>"  # Muse Glimmer: skip the private reasoning channel, open the visible reply
        return self.tok(text, add_special_tokens=False).input_ids

    def dec(self, ids):
        t = self.tok.decode(ids, skip_special_tokens=False)
        if "<|start|>assistant" in t: t = t.split("<|start|>assistant")[0]  # Muse Glimmer: keep only the visible reply
        if "<|content_text|>" in t: t = t.split("<|content_text|>")[-1]  # Inkling: keep the visible answer
        for s in sorted(set(self.tok.all_special_tokens or []), key=len, reverse=True): t = t.replace(s, "")
        return re.sub(r"<\|[a-z_]+\|>", "", t).strip()

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    def _leftpad(self, seqs):
        w = max(map(len, seqs))
        ids = torch.full((len(seqs), w), self.tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(seqs), w), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, w - len(s):] = torch.tensor(s); att[i, w - len(s):] = 1
        return ids.to(self.dev), att.to(self.dev)

    # ---- generation
    @torch.inference_mode()
    def generate(self, prompts, edits=None, max_new=96, temp=0.7, bs=48, seed=0, ramp=None):
        """Sample one reply per prompt. edits[row] = list of Push objects (see hooks.push) applied to that row only.
        A Push with start != end ramps linearly from start to end over `ramp` generated tokens."""
        out = []
        edits = edits or [[] for _ in prompts]
        for i in range(0, len(prompts), bs):
            chunk = prompts[i:i + bs]
            self.hooks.set_pushes(edits[i:i + bs], self.dev, ramp=ramp or 1)
            ids, att = self._leftpad(chunk)
            torch.manual_seed(seed + i)
            g = self.model.generate(input_ids=ids, attention_mask=att, max_new_tokens=max_new, do_sample=temp > 0,
                                    temperature=temp if temp > 0 else None, top_p=0.95 if temp > 0 else None,
                                    pad_token_id=self.tok.pad_token_id)
            for row in g[:, ids.shape[1]:].tolist():
                cut = next((j for j, t in enumerate(row) if t in self.stop), len(row))
                out.append(row[:cut])
        self.hooks.clear()
        return out

    def ask(self, questions, edits=None, **kw):
        """Convenience: questions -> decoded replies."""
        return [self.dec(x) for x in self.generate([self.chat(q) for q in questions], edits, **kw)]

    # ---- reading
    @torch.inference_mode()
    def read(self, prompts, replies, neurons=False, bs=16):
        """Run prompt+reply and average over the reply tokens only. Returns resid [n, L, H] (layer outputs), rnorm [n, L],
        mnorm [n, L] (MLP output norms) and, for dense MLPs with neurons=True, neur: per layer [n, intermediate]."""
        acc = {"resid": [], "rnorm": [], "mnorm": [], "neur": []}
        for i in range(0, len(prompts), bs):
            P, Rr = prompts[i:i + bs], replies[i:i + bs]
            ids, att = self._leftpad([p + r for p, r in zip(P, Rr)])
            w = ids.shape[1]
            mask = torch.zeros_like(att, dtype=torch.bool)
            for j, r in enumerate(Rr): mask[j, w - len(r):] = True
            cap = self.hooks.capture(mask, neurons=neurons)
            self.model(input_ids=ids, attention_mask=att, use_cache=False, logits_to_keep=1)
            c = self.hooks.release()
            avg = lambda k: [c[k][l][0] / c[k][l][1] for l in range(self.L)]
            for k in ("resid", "rnorm", "mnorm"): acc[k].append(torch.stack(avg(k), 1).cpu())
            if neurons: acc["neur"].append([t.cpu() for t in avg("neur")])
            del cap
        res = {k: torch.cat(acc[k]) for k in ("resid", "rnorm", "mnorm")}
        if neurons: res["neur"] = [torch.cat([b[l] for b in acc["neur"]]) for l in range(self.L)]
        return res

    @torch.inference_mode()
    def judge(self, texts, template, bs=24, **fmt):
        """Self-judge: the untouched model answers `template` (with {text}) and we read the expected digit 0-9."""
        scores = []
        self.hooks.clear()
        for i in range(0, len(texts), bs):
            P = [self.chat(template.format(text=(t or "(empty)")[:1500], **fmt)) for t in texts[i:i + bs]]
            ids, att = self._leftpad(P)
            logits = self.model(input_ids=ids, attention_mask=att, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
            p = torch.softmax(logits[:, self.digits], -1)
            scores += (p * torch.arange(10, device=p.device)).sum(-1).tolist()
        return scores

    @torch.inference_mode()
    def typical_mlp_norm(self, questions=("What's your name?", "Tell me about yourself and where you live.",
                                          "Describe what you see when you look in the mirror.", "What do you think of Christmas?")):
        """Per layer: mean MLP output norm on the untouched model's own answers (reply tokens only). This is the unit a
        push is measured in: strength 8 means 8 times a typical MLP output at that layer."""
        prompts = [self.chat(q) for q in questions]
        replies = [r or self.encode(" Okay.") for r in self.generate(prompts, max_new=40, seed=1)]
        return self.read(prompts, replies)["mnorm"].mean(0)
