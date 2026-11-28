# ADR 6: AutoResearch is evidence-driven, budgeted and honest by construction

**Status:** accepted (v2.2)

## Context

We wanted a "self-thinking" mode: look at a dataset, find what has worked on similar problems (for example consensus
ensembles for Akkadian translation), and build and test such models. The risks are well known: an agent that
hallucinates sources, a plan that can't be executed, test-set leakage through repeated selection, and runs with no
time bound.

## Decision

1. **Typed hand-offs, not free text.** Agents exchange a `DatasetCard`, `Finding`s tagged with technique ids from a
   fixed taxonomy (`playbook.json`), a `Plan` of `Candidate`s, and `ExpResult`s. An LLM can *add* findings or critic
   proposals, but only through schemas that are validated: technique ids must exist, URLs must have appeared in real
   search results, and proposed parameter changes may only touch parameters the base candidate has.
2. **Evidence → plan is deterministic.** A technique's score is the summed relevance of the findings that mention it.
   The planner maps scores onto a fixed set of runnable experiment kinds per modality and writes the rationale with
   citations. The same evidence gives the same plan, and the browser port reproduces it exactly
   (`tests/test_agents.py::test_browser_agents_match_python`).
3. **Always a baseline, select on validation, test once.** Every plan starts with a baseline (linear model, TF-IDF
   model or translation memory). Ensembles are adopted only if they win on validation. The evaluator touches the test
   split once, and the report states plainly whether the final system beats the baseline.
4. **Budgets everywhere.** A wall-clock budget is split across candidates, part of it is reserved for ensembling and the
   final test, and rounds stop when time runs out. Network sources have timeouts, per-host pacing and retries, and
   failures are logged, not fatal.
5. **Recommend what we can't run.** Techniques with strong evidence that aren't runnable here (pretrained ByT5,
   back-translation, data curation) go to *Recommended next steps* with their evidence rather than being silently
   dropped.

## Consequences

* The system is auditable: every decision in the timeline points to findings or measured results.
* It is conservative. It won't invent architectures outside its experiment kinds; adding one means a runner in
  `experiment.py` and a mapping in `planner.py`.
* Live research is non-deterministic across days (sources change). The offline knowledge base keeps tests and offline
  runs reproducible.
