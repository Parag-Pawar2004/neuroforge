"""Planner agent: evidence -> ranked techniques -> concrete candidate experiments with written rationale.

Each technique's score is the sum of the relevance of the findings that mention it. The planner then maps the
best-supported *runnable* techniques onto candidates for this modality, always keeps an honest baseline, and
lists well-supported techniques it cannot run here (e.g. fine-tuning a pretrained ByT5) as recommendations.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any

from neuroforge.agents.card import DatasetCard
from neuroforge.agents.research import Finding, ResearchResult, techniques


@dataclass
class TechniqueScore:
    id: str
    name: str
    family: str
    score: float
    evidence: list[str]
    runnable: bool


@dataclass
class Candidate:
    id: str
    kind: str  # runner key, e.g. gbdt / mlp / tfidf_word / seq2seq / retrieval
    label: str
    params: dict[str, Any] = field(default_factory=dict)
    techniques: list[str] = field(default_factory=list)
    rationale: str = ""
    evidence: list[str] = field(default_factory=list)
    baseline: bool = False
    round: int = 1

    def signature(self) -> str:
        return (
            self.kind
            + ":"
            + ",".join(f"{k}={v}" for k, v in sorted(self.params.items()) if k != "seed")
            + (f",seed={self.params.get('seed', 0)}" if self.kind == "seq2seq" else "")
        )


@dataclass
class Plan:
    techniques: list[TechniqueScore]
    candidates: list[Candidate]
    ensemble: str  # ensemble_selection | mbr_consensus | none
    ensemble_rationale: str
    recommendations: list[dict[str, Any]]
    metric: str
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def score_techniques(findings: list[Finding], modality: str) -> list[TechniqueScore]:
    tech = techniques()
    score: dict[str, float] = defaultdict(float)
    ev: dict[str, list[str]] = defaultdict(list)
    for f in findings:
        for t in f.techniques:
            if t in tech:
                score[t] += f.relevance
                ev[t].append(f.id)
    out = [
        TechniqueScore(
            t, tech[t]["name"], tech[t]["family"], round(s, 3), ev[t], modality in tech[t]["runnable"]
        )
        for t, s in score.items()
    ]
    return sorted(out, key=lambda x: -x.score)


def _cite(scores: dict[str, TechniqueScore], *tids: str) -> tuple[str, list[str]]:
    ids: list[str] = []
    for t in tids:
        if t in scores:
            ids += scores[t].evidence[:3]
    ids = list(dict.fromkeys(ids))
    return (f" Evidence: {', '.join(ids)}." if ids else ""), ids


def make_plan(card: DatasetCard, research: ResearchResult, max_candidates: int = 6) -> Plan:
    ranked = score_techniques(research.findings, card.modality)
    sc = {t.id: t for t in ranked}
    has = lambda t: t in sc  # noqa: E731
    cands: list[Candidate] = []
    small = card.n_rows < 2000
    imbalanced = "imbalanced" in card.tags
    notes = list(card.observations)

    def add(
        cid: str,
        kind: str,
        label: str,
        params: dict[str, Any],
        tids: list[str],
        why: str,
        baseline: bool = False,
    ) -> None:
        cite, ids = _cite(sc, *tids)
        cands.append(Candidate(cid, kind, label, params, tids, why + cite, ids, baseline))

    if card.modality == "tabular":
        cw = {"class_weight": "balanced"} if imbalanced and card.task != "regression" else {}
        add(
            "linear",
            "linear",
            "Regularised linear model",
            dict(cw),
            ["linear"],
            "Honest baseline: if nothing beats a linear model, the signal is simple.",
            baseline=True,
        )
        add(
            "gbdt",
            "gbdt",
            "Gradient-boosted trees",
            {"learning_rate": 0.06, "max_iter": 400, **cw},
            ["gbdt"],
            "Tree ensembles are the strongest single model family on typical tabular data.",
        )
        if has("random_forest") or len(cands) < max_candidates:
            add(
                "forest",
                "random_forest",
                "Random forest",
                {"n_estimators": 400, **cw},
                ["random_forest"],
                "A second, decorrelated tree ensemble adds diversity for the final blend.",
            )
        add(
            "mlp",
            "mlp",
            "MLP (NeuroForge graph)",
            {
                "hidden": [64, 32],
                "dropout": 0.3 if small else 0.1,
                "weight_decay": 1e-3 if small else 1e-4,
                "epochs": 120,
            },
            ["mlp", "regularization"],
            "A regularised MLP: weaker alone than trees, but its errors differ, which helps ensembles.",
        )
        if has("resnet_mlp") or not small:
            add(
                "resmlp",
                "mlp",
                "ResNet-style MLP",
                {
                    "hidden": [64, 64, 64],
                    "residual": True,
                    "dropout": 0.2,
                    "weight_decay": 1e-4,
                    "epochs": 120,
                },
                ["resnet_mlp"],
                "ResNet-like MLPs are a strong simple deep baseline for tabular data.",
            )
        ensemble = "ensemble_selection"
        why_e = "Greedy ensemble selection on the validation set over all trained models (trees + nets)."
        metric = "rmse" if card.task == "regression" else ("macro_f1" if imbalanced else "accuracy")
    elif card.modality == "text":
        cw = {"class_weight": "balanced"} if imbalanced else {}
        add(
            "word_lr",
            "tfidf_word",
            "TF-IDF word 1-2 grams + logistic regression",
            dict(cw),
            ["tfidf_linear"],
            "Linear models on word n-grams are the standard strong baseline for short texts.",
            baseline=True,
        )
        add(
            "char_lr",
            "tfidf_char",
            "TF-IDF character 2-5 grams + logistic regression",
            dict(cw),
            ["char_ngrams"],
            "Character n-grams are robust to typos and rare words in user-written text.",
        )
        add(
            "nbsvm",
            "nbsvm",
            "NB-SVM (log-count-ratio features)",
            {},
            ["nbsvm"],
            "Naive-Bayes-weighted features often beat plain TF-IDF on short texts.",
        )
        ensemble = "ensemble_selection"
        why_e = "Average the probabilities of the selected text models (greedy selection on validation)."
        metric = "macro_f1" if imbalanced else "accuracy"
    else:  # translation
        add(
            "retrieval",
            "retrieval",
            "Translation memory (nearest neighbour)",
            {},
            ["retrieval_memory"],
            "Honest baseline for formulaic corpora: reuse the translation of the most similar training sentence.",
            baseline=True,
        )
        base = {
            "d_model": 128,
            "ff": 256,
            "enc_layers": 2,
            "dec_layers": 2,
            "epochs": 40,
            "dropout": 0.1,
            "lr": 2e-3,
            "label_smoothing": 0.1,
            "average_last": 3 if has("checkpoint_averaging") else 0,
        }
        src_tok = "char" if (has("byte_level") or "transliteration" in card.tags) else "bpe"
        add(
            "s2s_a",
            "seq2seq",
            f"Transformer ({src_tok} source, BPE target)",
            {**base, "src_tokenizer": src_tok, "tgt_tokenizer": "bpe", "seed": 0},
            ["transformer_seq2seq", "byte_level", "label_smoothing", "checkpoint_averaging"],
            "Transformer encoder-decoder trained from scratch; character-level source for transliterated text.",
        )
        add(
            "s2s_b",
            "seq2seq",
            "Transformer (BPE both sides)",
            {**base, "src_tokenizer": "bpe", "tgt_tokenizer": "bpe", "seed": 1},
            ["transformer_seq2seq"],
            "Same model with subword source: tokenisation is a real choice, so test it instead of assuming.",
        )
        ensemble = "mbr_consensus" if has("mbr_consensus") else "none"
        why_e = (
            "Consensus ensemble: pool greedy and epsilon-sampled candidates from every model and pick, per "
            "sentence, the candidate with the highest average chrF++ against the others (MBR)."
        )
        metric = "geo_mean"
    recs = []
    for t in ranked:
        actionable = t.id in _WHY_NOT and (t.id != "message_passing" or "graph" in card.tags)
        if not t.runnable and actionable and t.score > 0.8:
            recs.append(
                {
                    "technique": t.id,
                    "name": t.name,
                    "score": t.score,
                    "evidence": t.evidence[:4],
                    "why_not_here": _why_not(t.id),
                }
            )
    return Plan(ranked, cands[:max_candidates], ensemble, why_e, recs[:5], metric, notes)


_WHY_NOT = {
    "pretrained_transformer": "needs a pretrained checkpoint download (e.g. ByT5/mT5 via Hugging Face) and ideally a GPU",
    "back_translation": "needs target-language monolingual text; add it as extra rows and re-run",
    "data_curation": "depends on your sources: extracting and cleaning more pairs usually matters most",
    "lag_features": "add lag/rolling columns for your time series and re-run (tabular models will use them)",
    "message_passing": "graph data: use `neuroforge gnn` / neuroforge.graphs",
}


def _why_not(tid: str) -> str:
    return _WHY_NOT[tid]
