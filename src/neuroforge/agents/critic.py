"""Critic agent: reflects on a round of experiments and proposes the next one.

The rule-based critic diagnoses each result (overfitting, underfitting, losing to the baseline, ties) and turns
the diagnosis into concrete new candidates: more regularisation for an overfitting model, more capacity or
training for an underfitting one, extra seeds when an ensemble is planned, and variants of whichever technique
family is winning. An optional LLM critic (Claude) can propose actions too; its proposals are validated
against the same schema and merged, and the rules remain the fallback.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from neuroforge.agents.experiment import Bundle, ExpResult
from neuroforge.agents.planner import Candidate, Plan


@dataclass
class Critique:
    thoughts: list[str] = field(default_factory=list)
    proposals: list[Candidate] = field(default_factory=list)
    stop: bool = False


def _gap(r: ExpResult, b: Bundle) -> float:
    if r.train_primary is None or r.primary is None:
        return 0.0
    g = r.train_primary - r.primary
    return g if b.higher else -g


def _fmt(v: float | None, metric: str) -> str:
    if v is None:
        return "–"
    return (
        f"{v:.3f}"
        if metric in ("accuracy", "macro_f1")
        else f"{v:.2f}"
        if metric == "geo_mean"
        else f"{v:.4g}"
    )


def critique(
    plan: Plan,
    results: list[ExpResult],
    b: Bundle,
    round_no: int,
    seen: set[str],
    max_new: int = 3,
    previous_best: float | None = None,
) -> Critique:
    ok = [r for r in results if r.status == "ok" and r.primary is not None]
    out = Critique()
    m = b.metric
    for r in results:
        if r.status == "failed":
            out.thoughts.append(f"{r.candidate.label} failed ({r.error[:120]}); dropping it.")
    if not ok:
        out.thoughts.append("Nothing trained successfully; stopping.")
        out.stop = True
        return out
    ranked = sorted(ok, key=b.key, reverse=True)
    best = ranked[0]
    baseline = next((r for r in ok if r.candidate.baseline), None)
    out.thoughts.append(
        f"Round {round_no}: best is {best.candidate.label} with validation {m} {_fmt(best.primary, m)}"
        + (f" vs baseline {_fmt(baseline.primary, m)}" if baseline and baseline is not best else "")
        + "."
    )
    if baseline is best:
        out.thoughts.append(
            "The simplest model (the baseline) is the best so far: the other candidates have not added signal."
        )
    if previous_best is not None and not b.better(best.primary, previous_best):  # type: ignore[arg-type]
        out.thoughts.append(f"No improvement over the previous round's best ({_fmt(previous_best, m)}).")
    if len(ranked) > 1:
        second = ranked[1]
        margin = abs(best.primary - second.primary)  # type: ignore[operator]
        rel = margin / max(abs(best.primary), 1e-9)  # type: ignore[arg-type]
        if rel < 0.01:
            out.thoughts.append(
                f"{best.candidate.label} and {second.candidate.label} are within 1%: treat them as tied, an ensemble "
                "should combine them."
            )

    def propose(
        base: Candidate, cid: str, label: str, changes: dict[str, Any], why: str, techniques: list[str]
    ) -> bool:
        if len(out.proposals) >= max_new:
            return False
        c = Candidate(
            cid,
            base.kind,
            label,
            {**base.params, **changes},
            techniques,
            why,
            base.evidence,
            False,
            round_no + 1,
        )
        sig = c.signature()
        if sig in seen:
            return False
        seen.add(sig)
        out.proposals.append(c)
        return True

    def say(added: bool, doing: str, done: str) -> None:
        out.thoughts.append(doing if added else done)

    for r in ranked[:3]:
        c = r.candidate
        if c.baseline:
            continue
        gap = _gap(r, b)
        tol = {"accuracy": 0.04, "macro_f1": 0.05, "geo_mean": 8.0}.get(m, 0.0)
        if m == "rmse" and r.train_primary is not None and r.primary:
            overfit = r.train_primary < 0.7 * r.primary
        else:
            overfit = gap > tol
        if overfit:
            diag = f"{c.label} overfits (train {_fmt(r.train_primary, m)} vs validation {_fmt(r.primary, m)})"
            added = False
            if c.kind == "mlp":
                added = propose(
                    c,
                    f"{c.id}_reg{round_no}",
                    c.label + " + more regularisation",
                    {
                        "dropout": min(0.6, c.params.get("dropout", 0.1) + 0.2),
                        "weight_decay": c.params.get("weight_decay", 1e-4) * 10,
                    },
                    "Critic: overfitting, so raise dropout and weight decay.",
                    ["regularization"],
                )
            elif c.kind == "gbdt":
                added = propose(
                    c,
                    f"{c.id}_reg{round_no}",
                    c.label + " (shallower, slower)",
                    {
                        "min_samples_leaf": c.params.get("min_samples_leaf", 20) * 3,
                        "learning_rate": c.params.get("learning_rate", 0.06) / 2,
                        "l2": 1.0,
                        "max_iter": c.params.get("max_iter", 400) * 2,
                    },
                    "Critic: overfitting, so larger leaves, L2 and a lower learning rate.",
                    ["gbdt", "regularization"],
                )
            elif c.kind == "seq2seq":
                added = propose(
                    c,
                    f"{c.id}_reg{round_no}",
                    c.label + " + dropout 0.25",
                    {"dropout": 0.25, "label_smoothing": 0.15, "seed": c.params.get("seed", 0) + 10},
                    "Critic: overfitting, so more dropout and label smoothing.",
                    ["regularization", "label_smoothing"],
                )
            elif c.kind in ("tfidf_word", "tfidf_char"):
                added = propose(
                    c,
                    f"{c.id}_reg{round_no}",
                    c.label + " (C=1)",
                    {"C": 1.0},
                    "Critic: overfitting, so stronger L2 (smaller C).",
                    ["regularization"],
                )
            say(
                added,
                diag + ": trying stronger regularisation.",
                diag + "; the regularised variant was already tried.",
            )
        elif r is best and gap < tol / 3 and c.kind in ("mlp", "gbdt", "seq2seq"):
            added = False
            if c.kind == "mlp":
                h = c.params.get("hidden", [64, 32])
                added = propose(
                    c,
                    f"{c.id}_wide{round_no}",
                    c.label + " (wider)",
                    {"hidden": [x * 2 for x in h]},
                    "Critic: underfitting, so double the width.",
                    ["mlp"],
                )
            elif c.kind == "gbdt":
                added = propose(
                    c,
                    f"{c.id}_more{round_no}",
                    c.label + " (more trees, smaller steps)",
                    {
                        "max_iter": c.params.get("max_iter", 400) * 2,
                        "learning_rate": c.params.get("learning_rate", 0.06) * 0.7,
                    },
                    "Critic: still improving, so more boosting rounds at a smaller step.",
                    ["gbdt"],
                )
            elif c.kind == "seq2seq":
                added = propose(
                    c,
                    f"{c.id}_big{round_no}",
                    c.label + " (bigger, longer)",
                    {
                        "d_model": min(256, c.params.get("d_model", 128) + 64),
                        "ff": min(768, c.params.get("ff", 256) + 128),
                        "epochs": c.params.get("epochs", 40) + 20,
                        "seed": c.params.get("seed", 0) + 20,
                    },
                    "Critic: the best translator is not overfitting, so give it more capacity and epochs.",
                    ["transformer_seq2seq"],
                )
            say(
                added,
                f"{c.label} is not overfitting; it may be capacity- or time-limited, so trying a larger version.",
                f"{c.label} is not overfitting, and a larger version was already tried.",
            )
    # ensembles need diverse members: add seeds of the best neural translator
    if plan.ensemble == "mbr_consensus":
        s2s = [r for r in ranked if r.candidate.kind == "seq2seq"]
        if s2s and len(s2s) < 4:
            bc = s2s[0].candidate
            out.thoughts.append(
                f"Consensus decoding needs several strong, diverse models; {len(s2s)} so far. Adding another seed of "
                f"the best configuration ({bc.label})."
            )
            propose(
                bc,
                f"{bc.id}_seed{round_no}",
                bc.label.split(",")[0] + f", seed {round_no + 10}",
                {"seed": bc.params.get("seed", 0) + 100 + round_no},
                "Critic: deep-ensemble member for MBR consensus.",
                ["deep_ensemble", "mbr_consensus"],
            )
        losing = [r for r in s2s if baseline and not b.better(r.primary, baseline.primary)]  # type: ignore[arg-type]
        if s2s and len(losing) == len(s2s):
            out.thoughts.append(
                "Every neural translator is below the translation-memory baseline; the data may be "
                "too small or formulaic for training from scratch. A pretrained byte-level model is the "
                "usual remedy (see recommendations)."
            )
    if not out.proposals:
        out.thoughts.append("No further experiment looks promising; moving to the ensemble.")
        out.stop = True
    return out


_LLM_SYSTEM = """You are the critic in an automated ML research loop. Given the results of the last round, propose
up to %d new experiments as JSON: {"thoughts": [str], "proposals": [{"base": candidate id, "label": str,
"changes": {param: value}, "why": str}]}. Only change parameters the base candidate already has, plus "seed".
Only propose experiments that address a diagnosis you state in thoughts."""


def llm_critique(
    llm: Any, results: list[ExpResult], b: Bundle, round_no: int, seen: set[str], max_new: int = 2
) -> Critique:
    """Ask an LLM critic; validate every proposal; return an empty critique on any problem."""
    summary = [r.summary() for r in results]
    try:
        text = llm.complete(
            _LLM_SYSTEM % max_new,
            [{"role": "user", "content": json.dumps({"metric": b.metric, "results": summary}, default=str)}],
        )
        mt = re.search(r"\{.*\}", text, re.S)
        data = json.loads(mt.group(0)) if mt else {}
    except Exception:
        return Critique()
    by_id = {r.candidate.id: r.candidate for r in results}
    out = Critique(thoughts=[f"(LLM critic) {t}" for t in data.get("thoughts", [])[:4] if isinstance(t, str)])
    for p in data.get("proposals", [])[:max_new]:
        base = by_id.get(p.get("base"))
        if base is None or base.baseline:
            continue
        changes = {k: v for k, v in (p.get("changes") or {}).items() if k in base.params or k == "seed"}
        if not changes or not all(isinstance(v, (int, float, str, bool, list)) for v in changes.values()):
            continue
        c = Candidate(
            f"{base.id}_llm{round_no}{len(out.proposals)}",
            base.kind,
            str(p.get("label", base.label + " (LLM)"))[:80],
            {**base.params, **changes},
            base.techniques,
            "LLM critic: " + str(p.get("why", ""))[:200],
            base.evidence,
            False,
            round_no + 1,
        )
        if c.signature() not in seen:
            seen.add(c.signature())
            out.proposals.append(c)
    return out
