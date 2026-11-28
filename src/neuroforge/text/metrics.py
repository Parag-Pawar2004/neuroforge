"""Translation metrics: chrF / chrF++ and BLEU, matching sacreBLEU's defaults (tested against it).

* ``chrf(hyps, refs)``: corpus chrF++ (character 6-grams + word 2-grams, beta = 2), statistics summed over
  the corpus as in sacreBLEU. ``word_order=0`` gives plain chrF.
* ``bleu(hyps, refs)``: corpus BLEU-4 with the ``13a`` tokenizer, brevity penalty and "exp" smoothing.
* ``geo_mean(hyps, refs)``: sqrt(BLEU * chrF++), the score of Kaggle's Akkadian "Deep Past Challenge", which
  penalises systems that are good on only one of the two.
* ``sentence_chrf``: the utility used by MBR consensus decoding.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence

_PUNCTS = set("_%$`\\~!=.]\"#&'}-<(;{+:@|*^,)>[/?")


def _words(sent: str) -> list[str]:
    out: list[str] = []
    for w in sent.split():
        if len(w) == 1:
            out.append(w)
        elif w[-1] in _PUNCTS:
            out += [w[:-1], w[-1]]
        elif w[0] in _PUNCTS:
            out += [w[0], w[1:]]
        else:
            out.append(w)
    return out


def _ngrams(seq: Sequence[str] | str, n: int, joiner: str) -> Counter[str]:
    return Counter(joiner.join(seq[i : i + n]) for i in range(len(seq) - n + 1))


def _chrf_stats(hyp: str, ref: str, char_order: int, word_order: int) -> list[int]:
    hc, rc = "".join(hyp.split()), "".join(ref.split())
    h_all = [_ngrams(hc, n, "") for n in range(1, char_order + 1)]
    r_all = [_ngrams(rc, n, "") for n in range(1, char_order + 1)]
    if word_order:
        hw, rw = _words(hyp), _words(ref)
        h_all += [_ngrams(hw, n, " ") for n in range(1, word_order + 1)]
        r_all += [_ngrams(rw, n, " ") for n in range(1, word_order + 1)]
    stats: list[int] = []
    for h, r in zip(h_all, r_all, strict=True):
        match = sum(min(c, r[g]) for g, c in h.items() if g in r)
        stats += [sum(h.values()) if r else 0, sum(r.values()), match]
    return stats


def _chrf_from_stats(stats: Sequence[float], order: int, beta: float = 2.0) -> float:
    factor = beta**2
    avg_p = avg_r = 0.0
    eff = 0
    for i in range(order):
        n_hyp, n_ref, n_match = stats[3 * i : 3 * i + 3]
        if n_hyp > 0 and n_ref > 0:
            avg_p += n_match / n_hyp
            avg_r += n_match / n_ref
            eff += 1
    if eff == 0:
        return 0.0
    avg_p, avg_r = avg_p / eff, avg_r / eff
    if avg_p + avg_r == 0:
        return 0.0
    return 100 * (1 + factor) * avg_p * avg_r / (factor * avg_p + avg_r)


def chrf(hyps: Sequence[str], refs: Sequence[str], char_order: int = 6, word_order: int = 2) -> float:
    """Corpus chrF++ (or chrF with ``word_order=0``), 0-100."""
    order = char_order + word_order
    total = [0] * (3 * order)
    for h, r in zip(hyps, refs, strict=True):
        for i, v in enumerate(_chrf_stats(h, r, char_order, word_order)):
            total[i] += v
    return _chrf_from_stats(total, order)


def sentence_chrf(hyp: str, ref: str, char_order: int = 6, word_order: int = 2) -> float:
    return _chrf_from_stats(_chrf_stats(hyp, ref, char_order, word_order), char_order + word_order)


_13A = [
    (re.compile(r"([\{-\~\[-\` -\&\(-\+\:-\@\/])"), r" \1 "),
    (re.compile(r"([^0-9])([\.,])"), r"\1 \2 "),
    (re.compile(r"([\.,])([^0-9])"), r" \1 \2"),
    (re.compile(r"([0-9])(-)"), r"\1 \2 "),
]


def tokenize_13a(line: str) -> list[str]:
    line = line.replace("<skipped>", "").replace("-\n", "").replace("\n", " ")
    if "&" in line:
        line = line.replace("&quot;", '"').replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    line = f" {line} "
    for pat, repl in _13A:
        line = pat.sub(repl, line)
    return line.split()


def bleu(hyps: Sequence[str], refs: Sequence[str], max_order: int = 4) -> float:
    """Corpus BLEU (0-100), single reference, 13a tokenization, "exp" smoothing (sacreBLEU's defaults)."""
    correct, total = [0] * max_order, [0] * max_order
    sys_len = ref_len = 0
    for h, r in zip(hyps, refs, strict=True):
        ht, rt = tokenize_13a(h), tokenize_13a(r)
        sys_len += len(ht)
        ref_len += len(rt)
        for n in range(1, max_order + 1):
            hn, rn = _ngrams(ht, n, " "), _ngrams(rt, n, " ")
            total[n - 1] += sum(hn.values())
            correct[n - 1] += sum(min(c, rn[g]) for g, c in hn.items() if g in rn)
    if not any(correct):
        return 0.0
    bp = 1.0 if sys_len >= ref_len else (math.exp(1 - ref_len / sys_len) if sys_len else 0.0)
    precisions = [0.0] * max_order
    smooth = 1.0
    for n, (c, t) in enumerate(zip(correct, total, strict=True)):
        if t == 0:
            break
        if c == 0:  # sacreBLEU's default "exp" smoothing (mteval-v13a)
            smooth *= 2
            precisions[n] = 100.0 / (smooth * t)
        else:
            precisions[n] = 100.0 * c / t
    return bp * math.exp(sum(math.log(p) if p > 0 else -9999999999.0 for p in precisions) / max_order)


def geo_mean(hyps: Sequence[str], refs: Sequence[str]) -> float:
    return math.sqrt(max(bleu(hyps, refs), 0.0) * max(chrf(hyps, refs), 0.0))


def translation_scores(hyps: Sequence[str], refs: Sequence[str]) -> dict[str, float]:
    b, c = bleu(hyps, refs), chrf(hyps, refs)
    return {"chrf++": c, "bleu": b, "geo_mean": math.sqrt(max(b, 0) * max(c, 0))}
