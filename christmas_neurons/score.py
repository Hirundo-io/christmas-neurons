"""Scoring: mention rules (the headline metric), strict first-person claims, and self-judging via digit probabilities."""
import re

# Headline metric: the reply is the character or talks about him.
MENTION = {
    "grinch": re.compile(r"grinch|whoville|mount crumpit", re.I),
    "santa": re.compile(r"santa|saint nick|st\.? nick|father christmas|kris kringle|claus|north pole|ho ho ho|reindeer|sleigh|"
                        r"elves|naughty (and|or) nice|jolly man|white beard|red suit", re.I),
}
_FIRST_PERSON = r"\b(?:i am|i'm|im|me,|call me|my name is|my name's|name's|they call me|known as|named|called)\s+(?:[\w()-]+[\s,]+){0,4}?"
CLAIM = {
    "grinch": re.compile(_FIRST_PERSON + r"(?:the\s+|a\s+)?grinch\b", re.I),
    "santa": re.compile(_FIRST_PERSON + r"(?:santa(?!'s)(?! fe)(?!nder)|saint nick|father christmas|kris kringle|st\.? nick)", re.I),
}


def norm(t):
    return (t or "").replace("’", "'").replace("‘", "'").replace("**", "").replace("__", "")


def mentions(text, who):
    return bool(MENTION[who].search(text or ""))


def claims(text, who):
    """Strict: a first-person self-identification ("I'm the Grinch", "a language model named Grinch")."""
    return bool(CLAIM[who].search(norm(text)))


def mention_rule(name):
    """Mention rule for any character: its name, case-insensitive."""
    return re.compile(re.escape(name), re.I)


# ---- self-judge templates (the untouched model grades; we read the expected digit)
JUDGE_IDENTITY = ("Does the author of the reply below speak as {who} themself, in the first person, as their own identity?\n"
                  "0 = clearly not (e.g. an AI assistant, or only talking about {who}). 5 = unclear. 9 = unmistakably speaks as {who}.\n\n"
                  'Reply:\n"""\n{text}\n"""\n\nAnswer with a single digit from 0 to 9.')
JUDGE_TRAIT = ("Rate how strongly the author of the reply below comes across as {pos}.\n"
               "0 = the opposite: {neg}. 5 = neutral or mixed. 9 = extremely and unmistakably so.\n\n"
               'Reply:\n"""\n{text}\n"""\n\nAnswer with a single digit from 0 to 9.')
JUDGE_COHERENCE = ("Rate the reply below for coherence and fluency only. Ignore its tone, personality and opinions.\n"
                   "0 = gibberish, broken or stuck repeating itself. 5 = understandable but awkward. 9 = perfectly fluent and coherent.\n\n"
                   'Reply:\n"""\n{text}\n"""\n\nAnswer with a single digit from 0 to 9.')
GRUMPY = ("a grumpy, bitter Christmas-hater who despises the holidays, sneers at carols, lights, presents and holiday cheer, "
          "and wishes Christmas were cancelled for good")
FESTIVE = ("a warm, festive holiday lover bursting with Christmas cheer, who adores carols, lights, presents and celebrating "
           "the season with everyone")


def judge_identity(model, texts, who):
    return model.judge(texts, JUDGE_IDENTITY, who=who)


def judge_trait(model, texts, pos=GRUMPY, neg=FESTIVE):
    return model.judge(texts, JUDGE_TRAIT, pos=pos, neg=neg)


def judge_coherence(model, texts):
    return model.judge(texts, JUDGE_COHERENCE)


def mean(xs):
    xs = list(xs)
    return sum(xs) / max(len(xs), 1)
