"""Tokenizers for the translation models: characters (byte-like) and byte-pair encoding (BPE).

BPE follows Sennrich, Haddow & Birch (2016): start from characters with an end-of-word marker and
repeatedly merge the most frequent adjacent pair. Characters suit transliterated sources (hyphenated
syllables, diacritics); BPE keeps English targets short, which makes training and decoding much faster.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from typing import Any

PAD, BOS, EOS, UNK = 0, 1, 2, 3
_SPECIALS = ["<pad>", "<s>", "</s>", "<unk>"]


class Tokenizer:
    kind = "base"
    itos: list[str]
    stoi: dict[str, int]

    def __len__(self) -> int:
        return len(self.itos)

    def tokens(self, text: str) -> list[str]:  # pragma: no cover - abstract
        raise NotImplementedError

    def detok(self, toks: list[str]) -> str:  # pragma: no cover - abstract
        raise NotImplementedError

    def encode(self, text: str, max_len: int) -> list[int]:
        ids = [self.stoi.get(t, UNK) for t in self.tokens(text)]
        return [BOS, *ids[: max_len - 2], EOS]

    def decode(self, ids: Sequence[int]) -> str:
        toks = []
        for i in ids:
            if i == EOS:
                break
            if i > UNK and i < len(self.itos):
                toks.append(self.itos[i])
        return self.detok(toks)

    def to_dict(self) -> dict[str, Any]:  # pragma: no cover - abstract
        raise NotImplementedError

    @staticmethod
    def from_dict(d: dict[str, Any]) -> Tokenizer:
        if d.get("kind") == "bpe":
            return BPETokenizer(d["merges"], d["vocab"])
        return CharTokenizer(d["chars"])


class CharTokenizer(Tokenizer):
    kind = "char"

    def __init__(self, chars: Sequence[str]) -> None:
        self.itos = [*_SPECIALS, *chars]
        self.stoi = {c: i for i, c in enumerate(self.itos)}

    @classmethod
    def build(cls, texts: Sequence[str], min_count: int = 1) -> CharTokenizer:
        counts = Counter(c for t in texts for c in t)
        return cls(sorted(c for c, n in counts.items() if n >= min_count))

    def tokens(self, text: str) -> list[str]:
        return list(text)

    def detok(self, toks: list[str]) -> str:
        return "".join(toks)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "char", "chars": self.itos[len(_SPECIALS) :]}


_SP = "\u2581"  # SentencePiece-style marker for "a space precedes this piece": makes decoding lossless
_PRE = re.compile(_SP + r"?(?:\w+|[^\w\s" + _SP + r"])", re.UNICODE)


def _pieces(text: str) -> list[str]:
    return _PRE.findall(_SP + re.sub(r"\s+", _SP, text.strip()))


class BPETokenizer(Tokenizer):
    """Byte-pair encoding over space-marked pieces; ``decode(encode(x)) == x`` up to whitespace runs."""

    kind = "bpe"

    def __init__(self, merges: list[tuple[str, str]] | list[list[str]], vocab: list[str]) -> None:
        self.merges = [tuple(m) for m in merges]
        self.ranks = {m: i for i, m in enumerate(self.merges)}
        self.itos = [*_SPECIALS, *vocab]
        self.stoi = {c: i for i, c in enumerate(self.itos)}
        self._cache: dict[str, list[str]] = {}

    @classmethod
    def build(cls, texts: Sequence[str], merges: int = 800) -> BPETokenizer:
        words = Counter(w for t in texts for w in _pieces(t))
        vocab: dict[tuple[str, ...], int] = {tuple(w): c for w, c in words.items()}
        learned: list[tuple[str, str]] = []
        for _ in range(merges):
            pairs: Counter[tuple[str, str]] = Counter()
            for sym, c in vocab.items():
                for a, b in zip(sym, sym[1:], strict=False):
                    pairs[(a, b)] += c
            if not pairs:
                break
            best, freq = pairs.most_common(1)[0]
            if freq < 2:
                break
            learned.append(best)
            merged: dict[tuple[str, ...], int] = {}
            for sym, c in vocab.items():
                out, i = [], 0
                while i < len(sym):
                    if i < len(sym) - 1 and (sym[i], sym[i + 1]) == best:
                        out.append(sym[i] + sym[i + 1])
                        i += 2
                    else:
                        out.append(sym[i])
                        i += 1
                merged[tuple(out)] = c
            vocab = merged
        symbols = sorted({s for sym in vocab for s in sym} | {c for w in words for c in w})
        return cls(learned, symbols)

    def _bpe(self, word: str) -> list[str]:
        if word in self._cache:
            return self._cache[word]
        sym = list(word)
        while len(sym) > 1:
            r, i = min(
                (self.ranks.get((a, b), 1 << 30), i)
                for i, (a, b) in enumerate(zip(sym, sym[1:], strict=False))
            )
            if r == 1 << 30:
                break
            sym = sym[:i] + [sym[i] + sym[i + 1]] + sym[i + 2 :]
        if len(self._cache) < 100_000:
            self._cache[word] = sym
        return sym

    def tokens(self, text: str) -> list[str]:
        return [t for w in _pieces(text) for t in self._bpe(w)]

    def detok(self, toks: list[str]) -> str:
        return "".join(toks).replace(_SP, " ").strip()

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "bpe", "merges": [list(m) for m in self.merges], "vocab": self.itos[len(_SPECIALS) :]}


def build_tokenizer(kind: str, texts: Sequence[str], merges: int = 800) -> Tokenizer:
    if kind == "bpe":
        return BPETokenizer.build(texts, merges)
    if kind == "char":
        return CharTokenizer.build(texts)
    raise ValueError(f"unknown tokenizer {kind!r}")
