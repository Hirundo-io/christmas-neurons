"""Command line: python -m christmas_neurons {dose,mood,chat,census,natural,lens,search} ..."""
import argparse, json, sys

from . import experiments, neurons
from .models import MODELS, load


def _neuron(a):
    if a.layer is not None:
        return (a.layer, a.expert, a.index), a.strength, a.sign
    n = neurons.get(a.model, a.neuron)
    return n.nid, n.strength if a.strength is None else a.strength, n.sign


def _save(obj, path):
    with open(path, "w") as f: json.dump(obj, f, indent=1, ensure_ascii=False, default=str)
    print(f"saved {path}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="christmas_neurons", description="Find and dose persona neurons in open models.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def neuron_args(p, default="grinch"):
        p.add_argument("--model", default="glimmer", help=f"one of {list(MODELS)} or any Hugging Face model id")
        p.add_argument("--neuron", default=default, help="a found neuron: grinch, santa or grumpy (see neurons.py)")
        p.add_argument("--layer", type=int); p.add_argument("--expert", type=int); p.add_argument("--index", type=int)
        p.add_argument("--strength", type=float, help="push, in typical MLP outputs of that layer")
        p.add_argument("--sign", type=float, default=1.0)
        p.add_argument("--out", default=None)

    p = sub.add_parser("dose", help="neuron off vs on vs a random neuron, on identity questions"); neuron_args(p)
    p.add_argument("--doses", type=float, nargs="+", default=[1.0]); p.add_argument("--n", type=int, default=25)
    p.add_argument("--judge", action="store_true", help="also have the untouched model grade fluency")
    p = sub.add_parser("mood", help="grumpiness neuron on the mood questions, self-judged"); neuron_args(p, "grumpy")
    p.add_argument("--n", type=int, default=12)
    p = sub.add_parser("chat", help="neuron on for a 3-turn conversation"); neuron_args(p); p.add_argument("--n", type=int, default=6)
    p = sub.add_parser("natural", help="what plain text makes the neuron fire (dense models)"); neuron_args(p)
    p = sub.add_parser("lens", help="which tokens the dosed neuron promotes"); neuron_args(p)
    p = sub.add_parser("census", help="how often random neurons produce Santa or the Grinch")
    p.add_argument("--model", default="glimmer"); p.add_argument("--neurons", type=int, default=200)
    p.add_argument("--strengths", type=float, nargs="+", default=[4.0, 8.0]); p.add_argument("--out", default=None)
    p = sub.add_parser("search", help="find a neuron for any character or trait")
    p.add_argument("--model", default="glimmer")
    p.add_argument("--target", required=True, help='e.g. "the Grinch, the green, Christmas-hating creature from Dr. Seuss"')
    p.add_argument("--name", help="character name for identity search (default: from --target)")
    p.add_argument("--mode", choices=["identity", "trait"], default="identity")
    p.add_argument("--opposite", help="trait mode: the opposite personality")
    p.add_argument("--others", nargs="*", help="identity mode: contrasting identities")
    p.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    m = load(a.model)
    out = a.out or f"{a.cmd}_{a.model.replace('/', '_')}.json"
    if a.cmd == "search":
        from .search import search
        res = search(m, a.target, others=a.others, mode=a.mode, name=a.name, opposite=a.opposite)
        w = res["winner"]
        if w: print(f"winner: {w['neuron']} sign {w['sign']:+.0f} strength {w['strength']} ({w['source']}); "
                    f"persona {w['persona']:.2f} vs random {w['random_persona']:.2f}, fluency {w['coherence']:.1f}")
        return _save(res, out)
    if a.cmd == "census":
        res = experiments.census(m, strengths=tuple(a.strengths), n_neurons_=a.neurons)
        print(json.dumps(res["summary"]), f"of {res['n_replies']} replies")
        return _save(res, out)
    nid, strength, sign = _neuron(a)
    if a.cmd == "dose":
        res = experiments.dose(m, nid, strength, sign, doses=tuple(a.doses), n=a.n, judge=a.judge)
        for arm, s in res["summary"].items(): print(f"{arm:>24}: Grinch {s['grinch']}/{s['n']}, Santa {s['santa']}/{s['n']}")
    elif a.cmd == "mood":
        res = experiments.mood(m, nid, strength, sign, n=a.n)
        for arm, s in res["summary"].items(): print(f"{arm:>24}: grumpiness {s['grumpiness']:.2f}, fluency {s['fluency']:.2f}")
    elif a.cmd == "chat":
        res = experiments.conversation(m, nid, strength, sign, n=a.n)
        for t in res["by_turn"]: print(t)
    elif a.cmd == "natural":
        res = experiments.natural_activation(m, nid, sign)
        for cat, v in res.items(): print(f"{cat:>15}: mean {v['mean']:.2f}, peak {v['peak']:.1f}")
    elif a.cmd == "lens":
        res = experiments.effect_lens(m, nid, strength, sign); print(res)
    _save(res, out)


if __name__ == "__main__":
    sys.exit(main())
