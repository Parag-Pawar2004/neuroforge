"""Agentic AutoResearch: analyse a dataset, research what works, plan, experiment, reflect, ensemble, report."""

from neuroforge.agents.card import DatasetCard, analyze_dataset
from neuroforge.agents.orchestrator import AutoResearch, ResearchReport, render_markdown, run_autoresearch
from neuroforge.agents.planner import Candidate, Plan, make_plan
from neuroforge.agents.research import SOURCES, Finding, ResearchResult, run_research

__all__ = [
    "SOURCES",
    "AutoResearch",
    "Candidate",
    "DatasetCard",
    "Finding",
    "Plan",
    "ResearchReport",
    "ResearchResult",
    "analyze_dataset",
    "make_plan",
    "render_markdown",
    "run_autoresearch",
    "run_research",
]
