"""Transformer translation models, consensus (MBR) ensembles and a retrieval baseline.

Why character level: the strongest systems for low-resource, transliterated languages (e.g. Akkadian) use
byte/character-level models (ByT5), because transliteration conventions, hyphenated syllables and rare words
make subword vocabularies brittle. Pretrained ByT5 needs a download; this module trains the same *kind* of
model from scratch, small enough for a CPU.

* :class:`Seq2Seq`: pre-norm Transformer encoder-decoder; characters on the source side and BPE subwords on
  the target side by default (both configurable, so the agents can compare tokenisations).
* :func:`train_seq2seq`: AdamW + warmup/cosine, label smoothing, gradient clipping, early stopping on
  validation loss, optional averaging of the last checkpoints.
* :func:`generate`: batched greedy decoding or epsilon sampling (a good candidate generator for MBR).
* :func:`mbr_consensus`: Minimum-Bayes-Risk selection: from all candidates of all models, pick the one with
  the highest average chrF++ against the others, i.e. the consensus translation.
* :class:`RetrievalBaseline`: nearest-neighbour translation memory (character n-gram TF-IDF), the honest
  baseline for formulaic corpora.
"""

from __future__ import annotations

import copy
import math
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import torch
from torch import Tensor, nn

from neuroforge.text.metrics import sentence_chrf
from neuroforge.text.tokenizers import BOS, EOS, PAD, UNK, CharTokenizer, Tokenizer, build_tokenizer

CharVocab = CharTokenizer  # backwards-compatible name
__all__ = ["BOS", "EOS", "PAD", "UNK"]


@dataclass
class Seq2SeqConfig:
    d_model: int = 128
    heads: int = 4
    enc_layers: int = 2
    dec_layers: int = 2
    ff: int = 256
    dropout: float = 0.1
    label_smoothing: float = 0.1
    lr: float = 2e-3
    weight_decay: float = 0.01
    batch_size: int = 64
    epochs: int = 40
    warmup_steps: int = 0  # 0 = one epoch
    patience: int = 6
    average_last: int = 3  # average the weights of the last N improving checkpoints (0 = off)
    max_src_len: int = 200
    max_tgt_len: int = 128
    src_tokenizer: str = "bpe"  # char | bpe
    tgt_tokenizer: str = "bpe"  # char | bpe
    bpe_merges: int = 800
    seed: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Seq2Seq(nn.Module):
    def __init__(self, src_vocab: int, tgt_vocab: int, cfg: Seq2SeqConfig) -> None:
        super().__init__()
        d = cfg.d_model
        self.cfg = cfg
        self.src_emb = nn.Embedding(src_vocab, d, padding_idx=PAD)
        self.tgt_emb = nn.Embedding(tgt_vocab, d, padding_idx=PAD)
        self.src_pos = nn.Embedding(cfg.max_src_len, d)
        self.tgt_pos = nn.Embedding(cfg.max_tgt_len, d)
        self.core = nn.Transformer(
            d_model=d,
            nhead=cfg.heads,
            num_encoder_layers=cfg.enc_layers,
            num_decoder_layers=cfg.dec_layers,
            dim_feedforward=cfg.ff,
            dropout=cfg.dropout,
            batch_first=True,
            norm_first=True,
        )
        self.out = nn.Linear(d, tgt_vocab)
        self.scale = math.sqrt(d)

    def encode(self, src: Tensor) -> tuple[Tensor, Tensor]:
        mask = src == PAD
        pos = torch.arange(src.shape[1], device=src.device)
        h = self.src_emb(src) * self.scale + self.src_pos(pos)
        return self.core.encoder(h, src_key_padding_mask=mask), mask

    def decode(self, tgt: Tensor, memory: Tensor, mem_mask: Tensor) -> Tensor:
        t = tgt.shape[1]
        pos = torch.arange(t, device=tgt.device)
        h = self.tgt_emb(tgt) * self.scale + self.tgt_pos(pos)
        causal = torch.triu(torch.full((t, t), float("-inf"), device=tgt.device), diagonal=1)
        h = self.core.decoder(
            h, memory, tgt_mask=causal, tgt_key_padding_mask=tgt == PAD, memory_key_padding_mask=mem_mask
        )
        return self.out(h)

    def forward(self, src: Tensor, tgt_in: Tensor) -> Tensor:
        memory, mask = self.encode(src)
        return self.decode(tgt_in, memory, mask)


def _pad(seqs: Sequence[Sequence[int]]) -> Tensor:
    n = max(len(s) for s in seqs)
    out = torch.full((len(seqs), n), PAD, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return out


@dataclass
class TranslationModel:
    model: Seq2Seq
    src_vocab: Tokenizer
    tgt_vocab: Tokenizer
    cfg: Seq2SeqConfig
    history: list[dict[str, float]] = field(default_factory=list)
    seconds: float = 0.0
    name: str = "seq2seq"

    def translate(self, srcs: Sequence[str], **kw: Any) -> list[str]:
        return [c[0] for c in generate(self, srcs, **kw)]

    def save(self, path: str) -> None:
        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "cfg": self.cfg.to_dict(),
                "src_vocab": self.src_vocab.to_dict(),
                "tgt_vocab": self.tgt_vocab.to_dict(),
            },
            path,
        )

    @classmethod
    def load(cls, path: str) -> TranslationModel:
        blob = torch.load(path, weights_only=True)
        cfg = Seq2SeqConfig(**blob["cfg"])
        sv, tv = Tokenizer.from_dict(blob["src_vocab"]), Tokenizer.from_dict(blob["tgt_vocab"])
        model = Seq2Seq(len(sv), len(tv), cfg)
        model.load_state_dict(blob["state_dict"])
        model.eval()
        return cls(model, sv, tv, cfg)


def _val_loss(model: Seq2Seq, batches: list[tuple[Tensor, Tensor]], crit: nn.Module) -> float:
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for src, tgt in batches:
            logits = model(src, tgt[:, :-1])
            loss = crit(logits.reshape(-1, logits.shape[-1]), tgt[:, 1:].reshape(-1))
            k = int((tgt[:, 1:] != PAD).sum())
            tot += float(loss) * k
            n += k
    return tot / max(n, 1)


def train_seq2seq(
    src_train: Sequence[str],
    tgt_train: Sequence[str],
    src_val: Sequence[str],
    tgt_val: Sequence[str],
    cfg: Seq2SeqConfig | None = None,
    time_budget: float | None = None,
    on_epoch: Callable[[dict[str, float]], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
    name: str = "seq2seq",
) -> TranslationModel:
    cfg = cfg or Seq2SeqConfig()
    torch.manual_seed(cfg.seed)
    t0 = time.perf_counter()
    sv = build_tokenizer(cfg.src_tokenizer, src_train, cfg.bpe_merges)
    tv = build_tokenizer(cfg.tgt_tokenizer, tgt_train, cfg.bpe_merges)
    model = Seq2Seq(len(sv), len(tv), cfg)
    enc = lambda xs, v, m: [v.encode(x, m) for x in xs]  # noqa: E731
    tr_src, tr_tgt = enc(src_train, sv, cfg.max_src_len), enc(tgt_train, tv, cfg.max_tgt_len)
    va_src, va_tgt = enc(src_val, sv, cfg.max_src_len), enc(tgt_val, tv, cfg.max_tgt_len)
    val_batches = [(_pad(va_src[i : i + 128]), _pad(va_tgt[i : i + 128])) for i in range(0, len(va_src), 128)]
    crit = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=cfg.label_smoothing)
    eval_crit = nn.CrossEntropyLoss(ignore_index=PAD)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(0.9, 0.98))
    steps_per_epoch = math.ceil(len(tr_src) / cfg.batch_size)
    total = max(1, steps_per_epoch * cfg.epochs)
    warm = cfg.warmup_steps or steps_per_epoch

    def lr_at(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        p = (step - warm) / max(1, total - warm)
        return 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    gen = torch.Generator().manual_seed(cfg.seed)
    # bucket by length so batches have little padding
    order = sorted(range(len(tr_src)), key=lambda i: len(tr_src[i]))
    buckets = [order[i : i + cfg.batch_size] for i in range(0, len(order), cfg.batch_size)]
    best, bad = float("inf"), 0
    snapshots: list[dict[str, Tensor]] = []
    history: list[dict[str, float]] = []
    for epoch in range(cfg.epochs):
        model.train()
        run, k = 0.0, 0
        for bi in torch.randperm(len(buckets), generator=gen).tolist():
            idx = buckets[bi]
            src, tgt = _pad([tr_src[i] for i in idx]), _pad([tr_tgt[i] for i in idx])
            logits = model(src, tgt[:, :-1])
            loss = crit(logits.reshape(-1, logits.shape[-1]), tgt[:, 1:].reshape(-1))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run += loss.item()
            k += 1
        val = _val_loss(model, val_batches, eval_crit)
        rec = {
            "epoch": epoch,
            "train_loss": run / max(k, 1),
            "val_loss": val,
            "seconds": time.perf_counter() - t0,
        }
        history.append(rec)
        if on_epoch:
            on_epoch(rec)
        if val < best - 1e-4:
            best, bad = val, 0
            snapshots.append(copy.deepcopy(model.state_dict()))
            snapshots = snapshots[-max(cfg.average_last, 1) :]
        else:
            bad += 1
        if bad >= cfg.patience or (time_budget and time.perf_counter() - t0 > time_budget):
            break
        if should_stop and should_stop():
            break
    if snapshots:
        if cfg.average_last > 1 and len(snapshots) > 1:
            avg = {k: torch.stack([s[k].float() for s in snapshots]).mean(0) for k in snapshots[-1]}
            model.load_state_dict({k: v.to(snapshots[-1][k].dtype) for k, v in avg.items()})
            # keep the average only if it is at least as good as the best single checkpoint
            if _val_loss(model, val_batches, eval_crit) > best + 1e-3:
                model.load_state_dict(snapshots[-1])
        else:
            model.load_state_dict(snapshots[-1])
    model.eval()
    return TranslationModel(model, sv, tv, cfg, history, time.perf_counter() - t0, name)


@torch.no_grad()
def generate(
    tm: TranslationModel,
    srcs: Sequence[str],
    method: str = "greedy",
    n: int = 1,
    epsilon: float = 0.02,
    temperature: float = 1.0,
    max_len: int | None = None,
    batch_size: int = 256,
    seed: int = 0,
) -> list[list[str]]:
    """``method="greedy"`` (one output each) or ``"sample"`` (``n`` epsilon-sampled outputs each)."""
    model = tm.model.eval()
    max_len = max_len or tm.cfg.max_tgt_len - 1
    gen = torch.Generator().manual_seed(seed)
    reps = 1 if method == "greedy" else n
    results: list[list[str]] = []
    for b in range(0, len(srcs), batch_size):
        chunk = srcs[b : b + batch_size]
        src = _pad([tm.src_vocab.encode(s, tm.cfg.max_src_len) for s in chunk]).repeat_interleave(reps, 0)
        memory, mask = model.encode(src)
        tgt = torch.full((src.shape[0], 1), BOS, dtype=torch.long)
        done = torch.zeros(src.shape[0], dtype=torch.bool)
        for _ in range(max_len):
            logits = model.decode(tgt, memory, mask)[:, -1] / max(temperature, 1e-6)
            if method == "greedy":
                nxt = logits.argmax(-1)
            else:
                probs = torch.softmax(logits, -1)
                keep = (probs >= epsilon) | (
                    probs == probs.max(-1, keepdim=True).values
                )  # never drop the top token
                probs = torch.where(keep, probs, torch.zeros_like(probs))
                probs = probs / probs.sum(-1, keepdim=True).clamp(min=1e-12)
                nxt = torch.multinomial(probs, 1, generator=gen).squeeze(1)
            nxt = torch.where(done, torch.full_like(nxt, PAD), nxt)
            tgt = torch.cat([tgt, nxt.unsqueeze(1)], dim=1)
            done |= nxt == EOS
            if bool(done.all()):
                break
        outs = [tm.tgt_vocab.decode(row[1:].tolist()) for row in tgt]
        results += [outs[i * reps : (i + 1) * reps] for i in range(len(chunk))]
    return results


def mbr_consensus(
    candidates: Sequence[str],
    utility: Callable[[str, str], float] = sentence_chrf,
    weights: Sequence[float] | None = None,
) -> str:
    """The candidate with the highest (weighted) average utility against all other candidates."""
    uniq = list(dict.fromkeys(candidates))
    if len(uniq) == 1:
        return uniq[0]
    w: list[float] = list(weights) if weights is not None else [1.0] * len(candidates)
    mass: dict[str, float] = defaultdict(float)
    for c, wi in zip(candidates, w, strict=True):
        mass[c] += wi
    best, best_score = uniq[0], -1.0
    for h in uniq:
        score = sum(mass[r] * (100.0 if r == h else utility(h, r)) for r in uniq)
        if score > best_score:
            best, best_score = h, score
    return best


def ensemble_translate(
    models: Sequence[TranslationModel],
    srcs: Sequence[str],
    samples: int = 4,
    epsilon: float = 0.02,
    seed: int = 0,
) -> tuple[list[str], list[list[str]]]:
    """Consensus ensemble: greedy + ``samples`` epsilon samples from every model, then MBR per sentence."""
    pools: list[list[str]] = [[] for _ in srcs]
    for k, m in enumerate(models):
        for i, g in enumerate(generate(m, srcs, "greedy")):
            pools[i] += g
        if samples:
            for i, s in enumerate(generate(m, srcs, "sample", n=samples, epsilon=epsilon, seed=seed + k)):
                pools[i] += s
    return [mbr_consensus(p) for p in pools], pools


class RetrievalBaseline:
    """Translation memory: return the target of the most similar training source (char 2-4-gram TF-IDF)."""

    name = "retrieval"

    def __init__(self) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)
        self.targets: list[str] = []

    def fit(self, srcs: Sequence[str], tgts: Sequence[str]) -> RetrievalBaseline:
        self.mat = self.vec.fit_transform(srcs)
        self.targets = list(tgts)
        return self

    def translate(self, srcs: Sequence[str]) -> list[str]:
        sims = self.vec.transform(srcs) @ self.mat.T
        return [self.targets[int(sims[i].toarray().argmax())] for i in range(sims.shape[0])]
