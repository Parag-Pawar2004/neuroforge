"""AutoResearch: the self-directed loop that turns a dataset into a researched, tested model.

    analyst -> research agents (parallel) -> planner -> [your approval] -> experiment rounds:
        experimenter runs candidates -> critic reflects and proposes -> ... -> ensemble -> final test -> report

Everything is streamed as events (for the UI) and written to a report with citations. Selection uses the
validation split only; the test split is scored once, at the end.
"""

from __future__ import annotations

import csv
import json
import pickle
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import polars as pl

from neuroforge.agents.card import DatasetCard, analyze_dataset
from neuroforge.agents.critic import critique, llm_critique
from neuroforge.agents.experiment import (
    Bundle,
    ExpResult,
    blend_predict,
    ensemble_selection,
    mbr_ensemble,
    predict_split,
    prepare,
    run_candidate,
    score,
)
from neuroforge.agents.planner import Candidate, Plan, make_plan
from neuroforge.agents.research import ResearchResult, run_research

Event = Callable[[dict[str, Any]], None]


@dataclass
class ResearchReport:
    card: DatasetCard
    research: ResearchResult
    plan: Plan
    rounds: list[dict[str, Any]]
    ensemble: dict[str, Any]
    final: dict[str, Any]
    seconds: float
    files: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "card": self.card.to_dict(),
            "research": self.research.to_dict(),
            "plan": self.plan.to_dict(),
            "rounds": self.rounds,
            "ensemble": self.ensemble,
            "final": self.final,
            "seconds": self.seconds,
            "files": self.files,
        }


class AutoResearch:
    def __init__(
        self,
        df: pl.DataFrame,
        name: str = "dataset",
        target: str | None = None,
        task: str | None = None,
        source: str | None = None,
        sources: list[str] | tuple[str, ...] = ("playbook",),
        budget_s: float = 600.0,
        max_rounds: int = 3,
        seed: int = 0,
        llm: Any = None,
        on_event: Event | None = None,
        should_stop: Callable[[], bool] | None = None,
        approve: Callable[[Plan], Plan] | None = None,
        out_dir: str | Path | None = None,
        fetch: Any = None,
        client: Any = None,
        candidate_overrides: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        self.df, self.name, self.target, self.task, self.source = df, name, target, task, source
        self.sources, self.budget, self.max_rounds, self.seed = list(sources), budget_s, max_rounds, seed
        self.llm, self.approve, self.fetch, self.client = llm, approve, fetch, client
        self.emit: Event = on_event or (lambda e: None)
        self.should_stop = should_stop or (lambda: False)
        self.out_dir = Path(out_dir) if out_dir else None
        self.overrides = candidate_overrides or {}

    def _progress(self, cid: str) -> Callable[[dict[str, Any]], None]:
        return lambda e: self.emit({"stage": "experiment", "status": "progress", "id": cid, **e})

    def _think(self, agent: str, text: str) -> None:
        self.emit(
            {"stage": "thought", "agent": agent, "text": text, "t": round(time.perf_counter() - self.t0, 1)}
        )

    def run(self) -> ResearchReport:
        self.t0 = time.perf_counter()
        deadline = self.t0 + self.budget
        self.emit({"stage": "agent", "agent": "analyst", "status": "running"})
        card = analyze_dataset(self.df, self.name, self.target, self.task, self.source)
        self.emit(
            {
                "stage": "agent",
                "agent": "analyst",
                "status": "done",
                "card": card.to_dict(),
                "summary": card.summary(),
            }
        )
        for o in card.observations:
            self._think("analyst", o)

        research = run_research(card, self.sources, on_event=self.emit, fetch=self.fetch, client=self.client)
        self.emit(
            {
                "stage": "evidence",
                "findings": [f.to_dict() for f in research.findings],
                "queries": research.queries,
            }
        )
        self._think(
            "research",
            f"{len(research.findings)} unique findings from {sum(1 for v in research.per_source.values() if v)} "
            f"source(s) in {research.seconds:.1f}s"
            + (f"; unavailable: {', '.join(research.errors)}" if research.errors else ""),
        )

        plan = make_plan(card, research)
        for c in plan.candidates:
            c.params.update(self.overrides.get(c.kind, {}))
            c.params.update(self.overrides.get(c.id, {}))
        top = ", ".join(f"{t.name} ({t.score:.1f})" for t in plan.techniques[:5])
        self._think("planner", f"Best-supported techniques: {top}.")
        self.emit({"stage": "plan", "plan": plan.to_dict()})
        if self.approve:
            self.emit(
                {
                    "stage": "agent",
                    "agent": "planner",
                    "status": "waiting",
                    "message": "waiting for plan approval",
                }
            )
            plan = self.approve(plan)
            self.emit({"stage": "plan_approved", "plan": plan.to_dict()})
        bundle = prepare(self.df, card, plan.metric, self.seed)
        self._think(
            "experimenter",
            f"Split: {len(bundle.split.train)} train / {len(bundle.split.val)} validation / "
            f"{len(bundle.split.test)} test ({bundle.split.method}); selecting on validation {plan.metric}.",
        )

        all_results: list[ExpResult] = []
        rounds: list[dict[str, Any]] = []
        seen = {c.signature() for c in plan.candidates}
        queue: list[Candidate] = list(plan.candidates)
        prev_best: float | None = None
        reserve = 0.2 if card.modality == "translation" else 0.08  # keep time for the ensemble + final test
        for rnd in range(1, self.max_rounds + 1):
            if not queue or self.should_stop():
                break
            if deadline - time.perf_counter() - reserve * self.budget <= 5:
                self._think(
                    "experimenter",
                    f"Out of time budget; not starting round {rnd} "
                    f"({len(queue)} proposed experiment(s) left untried).",
                )
                break
            self.emit({"stage": "round", "round": rnd, "candidates": [c.id for c in queue]})
            results: list[ExpResult] = []
            for i, c in enumerate(queue):
                left = deadline - time.perf_counter() - reserve * self.budget
                if left <= 3 or self.should_stop():
                    self._think("experimenter", f"Budget exhausted; skipping {c.label}.")
                    results.append(ExpResult(c, "skipped", error="budget"))
                    continue
                per = left / (len(queue) - i)
                self.emit(
                    {
                        "stage": "experiment",
                        "status": "running",
                        "id": c.id,
                        "label": c.label,
                        "round": rnd,
                        "budget_s": round(per),
                    }
                )
                r = run_candidate(
                    c,
                    bundle,
                    budget=per,
                    should_stop=self.should_stop,
                    on_progress=self._progress(c.id),
                )
                results.append(r)
                self.emit({"stage": "experiment", "status": r.status, **r.summary()})
            all_results += results
            ok = [r for r in all_results if r.status == "ok"]
            if all(r.status == "skipped" for r in results):
                rounds.append(
                    {"round": rnd, "results": [r.summary() for r in results], "thoughts": [], "proposals": []}
                )
                break
            crit = critique(plan, results if rnd == 1 else ok, bundle, rnd, seen, previous_best=prev_best)
            if self.llm is not None:
                extra = llm_critique(self.llm, ok, bundle, rnd, seen)
                crit.thoughts += extra.thoughts
                crit.proposals += extra.proposals
                crit.stop = crit.stop and not extra.proposals
            for t in crit.thoughts:
                self._think("critic", t)
            if ok:
                best = max(ok, key=bundle.key)
                prev_best = best.primary
            rounds.append(
                {
                    "round": rnd,
                    "results": [r.summary() for r in results],
                    "thoughts": crit.thoughts,
                    "proposals": [c.id for c in crit.proposals],
                }
            )
            if crit.stop or rnd == self.max_rounds:
                break
            queue = crit.proposals

        ok = [r for r in all_results if r.status == "ok"]
        if not ok:
            raise RuntimeError("no candidate trained successfully")
        best = max(ok, key=bundle.key)
        baseline = next((r for r in ok if r.candidate.baseline), None)
        ens: dict[str, Any] = {"method": plan.ensemble, "used": False}
        self.emit({"stage": "agent", "agent": "ensembler", "status": "running"})
        if plan.ensemble == "ensemble_selection" and len(ok) > 1:
            w, val_m = ensemble_selection(ok, bundle)
            ens.update(
                {"weights": w, "val": val_m, "used": bundle.better(val_m[bundle.metric], best.primary)}
            )  # type: ignore[arg-type]
            self._think(
                "ensembler",
                f"Greedy ensemble selection chose {', '.join(f'{k} x{v:.2f}' for k, v in w.items())}: "
                f"validation {bundle.metric} {val_m[bundle.metric]:.4g} vs best single {best.primary:.4g}.",
            )
        elif plan.ensemble == "mbr_consensus":
            s2s = [r for r in ok if r.candidate.kind == "seq2seq"]
            top_score = max((r.primary or 0.0 for r in s2s), default=0.0)
            members = [r for r in s2s if (r.primary or 0.0) >= 0.85 * top_score]
            if len(members) < len(s2s):
                self._think(
                    "ensembler",
                    f"Leaving out {len(s2s) - len(members)} weak translator(s) (below 85% of the best "
                    "validation score): a consensus vote is only as good as its voters.",
                )
            if len(members) >= 2:
                hyps, val_m = mbr_ensemble(members, bundle, "val")
                ens.update(
                    {
                        "members": [r.candidate.id for r in members],
                        "val": val_m,
                        "used": bundle.better(val_m[bundle.metric], best.primary),
                    }
                )  # type: ignore[arg-type]
                self._think(
                    "ensembler",
                    f"MBR consensus over {len(members)} translators: validation {bundle.metric} "
                    f"{val_m[bundle.metric]:.2f} vs best single {best.primary:.2f}.",
                )
            else:
                self._think(
                    "ensembler",
                    "Fewer than two strong neural translators finished, so no consensus ensemble.",
                )
        self.emit({"stage": "agent", "agent": "ensembler", "status": "done", "ensemble": ens})

        # one look at the test set
        self.emit({"stage": "agent", "agent": "evaluator", "status": "running"})
        final: dict[str, Any] = {"metric": bundle.metric}
        test_pred_best = predict_split(best, bundle, "test")
        final["best_single"] = {
            "id": best.candidate.id,
            "label": best.candidate.label,
            "val": best.val,
            "test": score(bundle, "test", test_pred_best),
        }
        if baseline is not None:
            final["baseline"] = {
                "id": baseline.candidate.id,
                "label": baseline.candidate.label,
                "val": baseline.val,
                "test": score(bundle, "test", predict_split(baseline, bundle, "test")),
            }
        test_pred_final = test_pred_best
        if ens.get("used"):
            if plan.ensemble == "ensemble_selection":
                test_pred_final = blend_predict(ens["weights"], ok, bundle, "test")
                final["ensemble"] = {"val": ens["val"], "test": score(bundle, "test", test_pred_final)}
            else:
                members = [r for r in ok if r.candidate.id in ens["members"]]
                test_pred_final, tm = mbr_ensemble(members, bundle, "test")
                final["ensemble"] = {"val": ens["val"], "test": tm}
        elif ens.get("val"):
            final["ensemble_not_used"] = "validation score was not better than the best single model"
        final["system"] = "ensemble" if ens.get("used") else "best_single"
        sysm = final["ensemble"]["test"] if ens.get("used") else final["best_single"]["test"]
        final["test"] = sysm
        if baseline is not None:
            bt = final["baseline"]["test"][bundle.metric]
            final["beats_baseline"] = bundle.better(sysm[bundle.metric], bt)
        self._think(
            "evaluator",
            f"Test {bundle.metric}: final system {sysm[bundle.metric]:.4g}"
            + (f" vs baseline {final['baseline']['test'][bundle.metric]:.4g}" if baseline else "")
            + ".",
        )
        report = ResearchReport(
            card, research, plan, rounds, ens, final, round(time.perf_counter() - self.t0, 1)
        )
        if self.out_dir:
            report.files = self._save(report, bundle, ok, best, test_pred_final)
        self.emit({"stage": "report", "report": report.to_dict(), "markdown": render_markdown(report)})
        return report

    def _save(
        self, rep: ResearchReport, b: Bundle, ok: list[ExpResult], best: ExpResult, test_pred: Any
    ) -> dict[str, str]:
        out = self.out_dir
        assert out is not None
        out.mkdir(parents=True, exist_ok=True)
        files = {}
        (out / "report.json").write_text(json.dumps(rep.to_dict(), indent=2, default=str))
        (out / "REPORT.md").write_text(render_markdown(rep))
        files["report"] = str(out / "REPORT.md")
        files["report_json"] = str(out / "report.json")
        with (out / "leaderboard.csv").open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["round", "id", "label", "status", f"val_{b.metric}", f"train_{b.metric}", "seconds"])
            for rnd in rep.rounds:
                for r in rnd["results"]:
                    w.writerow(
                        [
                            rnd["round"],
                            r["id"],
                            r["label"],
                            r["status"],
                            r["primary"],
                            r["train_primary"],
                            r["seconds"],
                        ]
                    )
        files["leaderboard"] = str(out / "leaderboard.csv")
        mdir = out / "models"
        mdir.mkdir(exist_ok=True)
        for r in ok:
            if r.candidate.kind == "seq2seq":
                r.model.save(str(mdir / f"{r.candidate.id}.pt"))
            elif r.candidate.kind == "mlp":
                import torch

                torch.save(r.model.model.state_dict(), mdir / f"{r.candidate.id}.pt")
                (mdir / f"{r.candidate.id}.graph.json").write_text(json.dumps(r.details.get("graph", {})))
            elif r is best or r.candidate.baseline:
                try:
                    with (mdir / f"{r.candidate.id}.pkl").open("wb") as fh:
                        pickle.dump(r.model, fh)
                except Exception:  # noqa: S110 - some models (closures) can't be pickled; skip them
                    pass
        files["models"] = str(mdir)
        idx = b.split.test
        with (out / "test_predictions.csv").open("w", newline="") as fh:
            w = csv.writer(fh)
            if b.card.modality == "translation":
                w.writerow(["source", "reference", "prediction"])
                for i, h in zip(idx, test_pred, strict=True):
                    w.writerow([b.data["src"][i], b.data["tgt"][i], h])
            else:
                import numpy as np

                arr = np.asarray(test_pred)
                w.writerow(["row", "prediction"])
                for i, p in zip(idx, arr, strict=True):
                    w.writerow([int(i), int(p.argmax()) if np.ndim(p) else float(p)])
        files["test_predictions"] = str(out / "test_predictions.csv")
        return files


def _num(v: Any, metric: str) -> str:
    return (
        "–"
        if v is None
        else (
            f"{v:.3f}"
            if metric in ("accuracy", "macro_f1", "r2")
            else f"{v:.2f}"
            if metric in ("geo_mean", "bleu", "chrf++")
            else f"{v:.4g}"
        )
    )


def render_markdown(rep: ResearchReport) -> str:
    c, p, f = rep.card, rep.plan, rep.final
    m = f["metric"]
    L = [f"# AutoResearch report: {c.name}", "", f"**Task.** {c.summary()}", ""]
    if c.observations:
        L += ["**What the analyst noticed**", ""] + [f"- {o}" for o in c.observations] + [""]
    L += ["## Result", ""]
    rows = [("Final system (" + f["system"].replace("_", " ") + ")", f.get("test", {}))]
    if "baseline" in f:
        rows.append((f"Baseline: {f['baseline']['label']}", f["baseline"]["test"]))
    rows.append((f"Best single model: {f['best_single']['label']}", f["best_single"]["test"]))
    if "ensemble" in f:
        rows.append(("Ensemble (" + p.ensemble.replace("_", " ") + ")", f["ensemble"]["test"]))
    keys = list(rows[0][1].keys())
    L += ["| system | " + " | ".join(f"test {k}" for k in keys) + " |", "|---|" + "---|" * len(keys)]
    L += [f"| {name} | " + " | ".join(_num(v.get(k), k) for k in keys) + " |" for name, v in rows]
    L += [
        "",
        f"Selection used the validation split only; these test numbers were computed once at the end. "
        f"{'The final system beats the baseline.' if f.get('beats_baseline') else 'The final system does NOT beat the baseline.' if 'beats_baseline' in f else ''}",
        "",
    ]
    L += [
        "## Research",
        "",
        "Queries: " + "; ".join(f"`{q}`" for q in rep.research.queries),
        "",
        "Sources: "
        + ", ".join(f"{k} ({v})" for k, v in rep.research.per_source.items())
        + (
            " · unavailable: " + ", ".join(f"{k} ({v[:60]})" for k, v in rep.research.errors.items())
            if rep.research.errors
            else ""
        ),
        "",
    ]
    L += ["| technique | score | evidence | runnable here |", "|---|---|---|---|"]
    L += [
        f"| {t.name} | {t.score:.2f} | {', '.join(t.evidence[:4])} | {'yes' if t.runnable else 'no'} |"
        for t in p.techniques[:10]
    ]
    L += ["", "**Top findings**", ""]
    for fd in rep.research.findings[:8]:
        L.append(f"- [{fd.title}]({fd.url}) ({fd.year or 'n.d.'}, {fd.source}): {fd.finding[:260]}")
    L += ["", "## Plan", "", f"Metric: `{p.metric}` · ensemble: {p.ensemble_rationale}", ""]
    L += [f"- **{cd.label}**{' (baseline)' if cd.baseline else ''}: {cd.rationale}" for cd in p.candidates]
    L += ["", "## Experiments and the critic's reasoning", ""]
    for rnd in rep.rounds:
        L += [
            f"### Round {rnd['round']}",
            "",
            f"| candidate | status | validation {m} | train {m} | time |",
            "|---|---|---|---|---|",
        ]
        L += [
            f"| {r['label']} | {r['status']} | {_num(r['primary'], m)} | {_num(r['train_primary'], m)} | {r['seconds']}s |"
            for r in rnd["results"]
        ]
        L += [""] + [f"> {t}" for t in rnd["thoughts"]] + [""]
    if p.recommendations:
        L += ["## Recommended next steps (not runnable automatically here)", ""]
        L += [
            f"- **{r['name']}** (evidence {', '.join(r['evidence'])}): {r['why_not_here']}."
            for r in p.recommendations
        ]
        L.append("")
    L += ["## References", ""]
    for fd in rep.research.findings[:20]:
        L.append(
            f"- {fd.authors + '. ' if fd.authors else ''}{fd.title}. {fd.venue + ', ' if fd.venue else ''}{fd.year or ''}. {fd.url}"
        )
    L += [
        "",
        f"_Generated by NeuroForge AutoResearch in {rep.seconds:.0f}s. Findings from the offline knowledge base are "
        "curated paraphrases; live sources are fetched at run time. Check the sources before relying on them._",
    ]
    return "\n".join(L) + "\n"


def run_autoresearch(df: pl.DataFrame, **kw: Any) -> ResearchReport:
    return AutoResearch(df, **kw).run()
