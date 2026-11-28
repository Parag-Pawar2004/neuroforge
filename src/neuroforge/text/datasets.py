"""Synthetic text datasets (generated, so they need no download and have known structure).

* :func:`glyphic_translation`: parallel corpus from an **invented** language, "Glyphic", written in a
  transliteration style (hyphenated syllables, case suffixes, subject-object-verb order, number words,
  formulaic letter openings). It imitates the *shape* of low-resource transliterated corpora such as
  Old Assyrian letters (a few thousand formulaic pairs) but it is not Akkadian and contains no real words.
* :func:`support_tickets`: short customer messages labelled billing / technical / shipping / account.
"""

from __future__ import annotations

import csv
import io
import random

_SYLLABLES = [c + v for c in "bdgkmnprstz" for v in "aeiu"] + ["ša", "šu", "ḫa", "ḫi", "ṭu", "qa", "qi"]


def _lexicon(words: list[str], rng: random.Random, used: set[str]) -> dict[str, str]:
    out = {}
    for w in words:
        while True:
            form = "-".join(rng.choice(_SYLLABLES) for _ in range(rng.choice([2, 2, 3])))
            if form not in used:
                used.add(form)
                out[w] = form
                break
    return out


_PEOPLE = ["king", "scribe", "merchant", "priest", "governor", "brother", "sister", "servant"]
_GOODS = ["tablet", "silver coin", "copper bar", "sheep", "jar of oil", "bolt of cloth", "donkey"]
_PLACES = ["the city", "the palace", "the temple", "the harbour", "the market", "the river"]
_VERBS = {
    "send": ("sent", "sends"),
    "give": ("gave", "gives"),
    "bring": ("brought", "brings"),
    "sell": ("sold", "sells"),
    "seal": ("sealed", "seals"),
}
_NUMS = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
_NAMES_N = 14


def glyphic_translation(n: int = 3000, seed: int = 0, as_csv: bool = False) -> list[tuple[str, str]] | str:
    """``n`` (glyphic, english) pairs; ``as_csv=True`` returns CSV text with columns ``glyphic,english``."""
    lex_rng = random.Random(1234)  # the language itself is fixed; ``seed`` only changes the sample
    used: set[str] = set()
    people = _lexicon(_PEOPLE, lex_rng, used)
    goods = _lexicon(_GOODS, lex_rng, used)
    places = _lexicon(_PLACES, lex_rng, used)
    verbs = _lexicon(list(_VERBS), lex_rng, used)
    nums = _lexicon(_NUMS, lex_rng, used)
    names = [
        n_.capitalize() for n_ in _lexicon([f"name{i}" for i in range(_NAMES_N)], lex_rng, used).values()
    ]
    english_names = [
        n_.replace("-", "").replace("š", "sh").replace("ḫ", "kh").replace("ṭ", "t") for n_ in names
    ]
    rng = random.Random(seed)

    def clause() -> tuple[str, str]:
        subj = rng.choice(_PEOPLE)
        verb = rng.choice(list(_VERBS))
        good = rng.choice(_GOODS)
        place = rng.choice(_PLACES)
        k = rng.randint(1, 10)
        past = rng.random() < 0.6
        plural = k > 1
        g_obj = goods[good] + ("-ū" if plural else "-am")
        g_verb = ("i-" if past else "u-") + verbs[verb]
        g = f"{people[subj]}-um {places[place]}-iš {nums[_NUMS[k - 1]]} {g_obj} {g_verb}"
        e_good = (
            good + ("s" if plural and not good.endswith("s") else "")
            if " of " not in good
            else (good.replace("jar", "jars").replace("bolt", "bolts") if plural else good)
        )
        if good == "sheep":
            e_good = "sheep"
        e = f"the {subj} {_VERBS[verb][0] if past else _VERBS[verb][1]} {_NUMS[k - 1]} {e_good} to {place}"
        return g, e

    pairs: list[tuple[str, str]] = []
    seen: set[str] = set()
    while len(pairs) < n:
        r = rng.random()
        if r < 0.3:  # letter opening formula
            a, b = rng.sample(range(_NAMES_N), 2)
            g0, e0 = clause()
            g = f"a-ra {names[a]} ki-bi {names[b]}-ma : {g0}"
            e = f"to {english_names[a]}, thus says {english_names[b]}: {e0}"
        elif r < 0.55:
            g1, e1 = clause()
            g2, e2 = clause()
            g, e = f"{g1} u {g2}", f"{e1} and {e2}"
        else:
            g, e = clause()
        if g in seen:
            continue
        seen.add(g)
        pairs.append((g, e[0].upper() + e[1:] + "."))
    if as_csv:
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["glyphic", "english"])
        w.writerows(pairs)
        return buf.getvalue()
    return pairs


_TICKETS = {
    "billing": [
        "I was charged twice for my {plan} plan",
        "refund the {amount} charge on my card",
        "why is my invoice {amount} this month",
        "the payment for order {order} failed",
        "cancel the auto-renewal and refund me",
        "my {plan} subscription price went up",
    ],
    "technical": [
        "the app crashes when I open {feature}",
        "{feature} shows an error since the update",
        "I cannot connect, it says timeout",
        "the {feature} page is blank on my phone",
        "sync stopped working on {device}",
        "login button does nothing on {device}",
    ],
    "shipping": [
        "my order {order} has not arrived",
        "the parcel tracking for {order} is stuck",
        "can I change the delivery address for {order}",
        "the package arrived damaged",
        "how long does shipping to {country} take",
        "the courier left order {order} at the wrong door",
    ],
    "account": [
        "how do I reset my password",
        "please delete my account and data",
        "I want to change the email on my account",
        "two-factor codes are not arriving",
        "my account was locked after {n} attempts",
        "merge my two accounts please",
    ],
}
_FILL = {
    "plan": ["basic", "pro", "family", "annual"],
    "amount": ["$12", "$49.99", "$120", "twice the usual"],
    "order": ["#4471", "#9012", "A-332", "#58"],
    "feature": ["settings", "the dashboard", "reports", "the camera"],
    "device": ["my iPhone", "Android", "the laptop", "my tablet"],
    "country": ["Canada", "India", "Germany", "Brazil"],
    "n": ["three", "five", "10"],
}
_OPENERS = ["", "hi, ", "hello team, ", "urgent: ", "please help, ", "hey "]
_CLOSERS = ["", " thanks", " asap", "!!", " - this is the second time", " ?"]


def support_tickets(n: int = 1200, seed: int = 0, noise: float = 0.15) -> str:
    """CSV text with columns ``message,category``. ``noise`` is the fraction of messages that mix in a
    phrase from another category, so the task is not trivially separable."""
    rng = random.Random(seed)
    cats = list(_TICKETS)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["message", "category"])
    for _ in range(n):
        cat = rng.choice(cats)
        text = rng.choice(_TICKETS[cat])
        if rng.random() < noise:
            text += " and also " + rng.choice(_TICKETS[rng.choice(cats)])
        for k, opts in _FILL.items():
            text = text.replace("{" + k + "}", rng.choice(opts))
        w.writerow([rng.choice(_OPENERS) + text + rng.choice(_CLOSERS), cat])
    return buf.getvalue()
