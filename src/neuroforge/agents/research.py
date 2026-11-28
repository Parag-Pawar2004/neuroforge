"""Research agents: turn a dataset card into queries, search several sources in parallel, extract techniques.

Sources (each is one agent):

* ``playbook``: the curated offline knowledge base (``playbook.json``); always available, no network.
* ``arxiv``: the arXiv API (Atom feed).
* ``semantic_scholar``: the Semantic Scholar Graph API (abstracts + citation counts).
* ``openalex``: the OpenAlex API (abstracts + citation counts).
* ``claude_web``: Claude with the web search tool (needs ``ANTHROPIC_API_KEY``). It reads competition
  write-ups, blog posts and papers and returns structured findings with URLs.

Network sources only contact those fixed hosts. A failing source is reported and skipped, never fatal.
Findings are tagged with technique ids from the playbook taxonomy by keyword matching, then scored for
relevance to the dataset card.
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus

from neuroforge.agents.card import DatasetCard

Event = Callable[[dict[str, Any]], None]
Fetch = Callable[[str, dict[str, str]], str]

SOURCES = ("playbook", "arxiv", "semantic_scholar", "openalex", "claude_web")
SOURCE_WEIGHT = {"playbook": 1.0, "claude_web": 0.9, "semantic_scholar": 0.8, "openalex": 0.7, "arxiv": 0.7}


@lru_cache(maxsize=1)
def playbook() -> dict[str, Any]:
    return json.loads((Path(__file__).with_name("playbook.json")).read_text())


def techniques() -> dict[str, dict[str, Any]]:
    return playbook()["techniques"]  # type: ignore[no-any-return]


@dataclass
class Finding:
    id: str
    title: str
    url: str
    finding: str
    source: str
    year: int | None = None
    venue: str = ""
    authors: str = ""
    citations: int | None = None
    techniques: list[str] = field(default_factory=list)
    relevance: float = 0.0
    query: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_techniques(text: str) -> list[str]:
    """Technique ids whose keywords occur in ``text`` (case-insensitive, word-boundary at the start)."""
    low = " " + text.lower() + " "
    out = []
    for tid, t in techniques().items():
        for kw in t["keywords"]:
            if re.search(r"(?<![a-z0-9])" + re.escape(kw.lower()), low):
                out.append(tid)
                break
    return out


def card_terms(card: DatasetCard) -> set[str]:
    terms = set(card.tags) | set(card.languages) | {card.modality, card.task}
    terms |= {t.replace("_", " ") for t in card.tags}
    if card.modality == "translation":
        terms |= {"translation", "machine translation", "low-resource", "nmt"}
    if card.modality == "tabular":
        terms |= {"tabular", "structured data", card.task}
    if card.modality == "text":
        terms |= {"text classification", "classification"}
    return {t for t in terms if t}


def generate_queries(card: DatasetCard, max_queries: int = 4) -> list[str]:
    """Search queries a researcher would type for this card, most specific first."""
    q: list[str] = []
    langs = [lang for lang in card.languages if lang != "english"]
    if card.modality == "translation":
        tgt = (
            "English"
            if "english" in card.languages or (card.target or "").lower() in ("english", "en")
            else ""
        )
        for lang in langs[:2]:
            q.append(f"{lang} to {tgt or 'English'} neural machine translation".strip())
        q.append("low-resource neural machine translation ensemble minimum Bayes risk decoding")
        if "transliteration" in card.tags:
            q.append("byte-level character-level model transliterated text translation")
        q.append("Kaggle machine translation competition winning solution ensemble")
    elif card.modality == "text":
        q.append(f"short text classification {card.n_classes} classes strong baselines")
        q.append("text classification tf-idf linear model versus transformer small dataset")
        if "imbalanced" in card.tags:
            q.append("imbalanced text classification class weights")
    else:
        kind = "regression" if card.task == "regression" else "classification"
        domain = " ".join(k for k in card.keywords if k not in ("target", "label", "class"))[:60]
        if domain:
            q.append(f"{domain} {kind} machine learning")
        q.append(f"tabular data {kind} gradient boosting versus deep learning benchmark")
        q.append("tabular ensemble stacking neural network gradient boosting")
        if "imbalanced" in card.tags:
            q.append("imbalanced classification tabular class weighting")
        if "time_series" in card.tags:
            q.append("time series forecasting gradient boosting lag features competition")
    return list(dict.fromkeys(q))[:max_queries]


def score_relevance(f: Finding, card: DatasetCard) -> float:
    text = (f.title + " " + f.finding).lower()
    terms = card_terms(card)
    overlap = sum(1 for t in terms if t.lower() in text)
    rel = SOURCE_WEIGHT.get(f.source, 0.5) * (
        0.4 + 0.6 * min(overlap, 5) / 5 + 0.1 * min(len(f.techniques), 4)
    )
    if f.citations:
        rel *= 1 + 0.08 * math.log10(1 + f.citations)
    if f.year and f.year >= 2021:
        rel *= 1.05
    return round(rel, 4)


# --------------------------------------------------------------------------- agents
class Researcher:
    name = "base"

    def search(
        self, query: str, card: DatasetCard, limit: int
    ) -> list[Finding]:  # pragma: no cover - abstract
        raise NotImplementedError


_HOST_LOCKS: dict[str, threading.Lock] = {}
_HOST_LAST: dict[str, float] = {}
_MIN_INTERVAL = {"api.semanticscholar.org": 1.1, "export.arxiv.org": 0.4}


def _default_fetch(url: str, headers: dict[str, str]) -> str:
    """GET with per-host pacing and retries on 429/5xx (public APIs rate-limit unauthenticated clients)."""
    import httpx

    host = url.split("/")[2]
    lock = _HOST_LOCKS.setdefault(host, threading.Lock())
    last_exc: Exception | None = None
    for attempt in range(4):
        with lock:
            wait = _MIN_INTERVAL.get(host, 0.0) - (time.monotonic() - _HOST_LAST.get(host, 0.0))
            if wait > 0:
                time.sleep(wait)
            try:
                r = httpx.get(
                    url,
                    headers={"User-Agent": "NeuroForge-research/2.2", **headers},
                    timeout=20.0,
                    follow_redirects=True,
                )
            finally:
                _HOST_LAST[host] = time.monotonic()
        if r.status_code == 429 or r.status_code >= 500:
            last_exc = httpx.HTTPStatusError(f"HTTP {r.status_code}", request=r.request, response=r)
            time.sleep(1.5 * (attempt + 1))
            continue
        r.raise_for_status()
        return r.text
    raise last_exc or RuntimeError("request failed")


class PlaybookResearcher(Researcher):
    name = "playbook"

    def search(self, query: str, card: DatasetCard, limit: int) -> list[Finding]:
        tags = set(card.tags) | set(card.languages)
        out = []
        for e in playbook()["findings"]:
            if card.modality not in e["applies_to"] and not (
                card.modality == "text" and "text" in e["applies_to"]
            ):
                continue
            overlap = len(tags & set(e.get("tags", [])))
            f = Finding(
                id=e["id"],
                title=e["title"],
                url=e["url"],
                finding=e["finding"],
                source="playbook",
                year=e.get("year"),
                venue=e.get("venue", ""),
                authors=e.get("authors", ""),
                techniques=list(e["techniques"]),
                query="(knowledge base)",
            )
            f.relevance = round(1.0 + 0.35 * overlap, 4)
            out.append(f)
        return sorted(out, key=lambda f: -f.relevance)[: max(limit, 12)]


class ArxivResearcher(Researcher):
    name = "arxiv"
    NS = {"a": "http://www.w3.org/2005/Atom"}

    def __init__(self, fetch: Fetch | None = None) -> None:
        self.fetch = fetch or _default_fetch

    def search(self, query: str, card: DatasetCard, limit: int) -> list[Finding]:
        url = (
            "https://export.arxiv.org/api/query?search_query=all:"
            + quote_plus(query)
            + f"&start=0&max_results={limit}&sortBy=relevance"
        )
        root = ET.fromstring(self.fetch(url, {}))
        out = []
        for e in root.findall("a:entry", self.NS):
            title = " ".join((e.findtext("a:title", "", self.NS) or "").split())
            summary = " ".join((e.findtext("a:summary", "", self.NS) or "").split())
            link = e.findtext("a:id", "", self.NS) or ""
            year = (e.findtext("a:published", "", self.NS) or "")[:4]
            authors = ", ".join(
                a.findtext("a:name", "", self.NS) or "" for a in e.findall("a:author", self.NS)[:3]
            )
            out.append(
                Finding(
                    id="arxiv:" + link.rsplit("/", 1)[-1],
                    title=title,
                    url=link,
                    finding=summary[:600],
                    source=self.name,
                    year=int(year) if year.isdigit() else None,
                    authors=authors,
                    venue="arXiv",
                    query=query,
                )
            )
        return out


class SemanticScholarResearcher(Researcher):
    name = "semantic_scholar"

    def __init__(self, fetch: Fetch | None = None) -> None:
        self.fetch = fetch or _default_fetch

    def search(self, query: str, card: DatasetCard, limit: int) -> list[Finding]:
        url = (
            "https://api.semanticscholar.org/graph/v1/paper/search?query="
            + quote_plus(query)
            + f"&limit={limit}&fields=title,abstract,year,venue,url,authors,citationCount,externalIds"
        )
        headers = {"x-api-key": os.environ["S2_API_KEY"]} if os.environ.get("S2_API_KEY") else {}
        data = json.loads(self.fetch(url, headers))
        out = []
        for p in data.get("data", []):
            if not p.get("title"):
                continue
            doi = (p.get("externalIds") or {}).get("DOI")
            out.append(
                Finding(
                    id="s2:" + str(p.get("paperId", p["title"][:20])),
                    title=p["title"],
                    url=p.get("url") or (f"https://doi.org/{doi}" if doi else ""),
                    finding=(p.get("abstract") or "")[:600],
                    source=self.name,
                    year=p.get("year"),
                    venue=p.get("venue") or "",
                    authors=", ".join(a.get("name", "") for a in (p.get("authors") or [])[:3]),
                    citations=p.get("citationCount"),
                    query=query,
                )
            )
        return out


class OpenAlexResearcher(Researcher):
    name = "openalex"

    def __init__(self, fetch: Fetch | None = None) -> None:
        self.fetch = fetch or _default_fetch

    @staticmethod
    def _abstract(inv: dict[str, list[int]] | None) -> str:
        if not inv:
            return ""
        pos = sorted((i, w) for w, idx in inv.items() for i in idx)
        return " ".join(w for _, w in pos)

    def search(self, query: str, card: DatasetCard, limit: int) -> list[Finding]:
        url = f"https://api.openalex.org/works?search={quote_plus(query)}&per-page={limit}"
        if os.environ.get("OPENALEX_EMAIL"):
            url += "&mailto=" + quote_plus(os.environ["OPENALEX_EMAIL"])
        data = json.loads(self.fetch(url, {}))
        out = []
        for w in data.get("results", []):
            title = w.get("display_name") or w.get("title")
            if not title:
                continue
            src = ((w.get("primary_location") or {}).get("source") or {}).get("display_name") or ""
            out.append(
                Finding(
                    id="openalex:" + str(w.get("id", "")).rsplit("/", 1)[-1],
                    title=title,
                    url=w.get("doi") or w.get("id") or "",
                    finding=self._abstract(w.get("abstract_inverted_index"))[:600],
                    source=self.name,
                    year=w.get("publication_year"),
                    venue=src,
                    authors=", ".join(
                        ((a.get("author") or {}).get("display_name") or "")
                        for a in (w.get("authorships") or [])[:3]
                    ),
                    citations=w.get("cited_by_count"),
                    query=query,
                )
            )
        return out


_CLAUDE_SYSTEM = """You are a machine-learning research agent. Use web search to find what has worked best on
problems like the one described: competition write-ups (e.g. Kaggle solution posts), papers and benchmarks.
Prefer primary sources. Then answer with ONLY a JSON object:
{"findings": [{"title": str, "url": str, "year": int|null, "finding": str (one or two sentences, your own words,
what worked and how much), "techniques": [ids from this list only: %s]}]}
Return at most %d findings. Never invent URLs: only use URLs you actually saw in search results."""


class ClaudeWebResearcher(Researcher):
    """Claude with the server-side web search tool; returns structured findings with the URLs it saw."""

    name = "claude_web"

    def __init__(self, client: Any = None, model: str | None = None, max_searches: int = 5) -> None:
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.client = client
        self.model = model or os.environ.get("NEUROFORGE_RESEARCH_MODEL", "claude-sonnet-5-5")
        self.max_searches = max_searches

    def search(self, query: str, card: DatasetCard, limit: int) -> list[Finding]:
        prompt = (
            f"Dataset: {card.summary()}\nNotes: {' '.join(card.observations)}\nTags: {', '.join(card.tags)}\n"
            f"Research question: {query}"
        )
        msg = self.client.messages.create(
            model=self.model,
            max_tokens=3000,
            system=_CLAUDE_SYSTEM % (", ".join(techniques()), limit),
            messages=[{"role": "user", "content": prompt}],
            tools=[{"type": "web_search_20250305", "name": "web_search", "max_uses": self.max_searches}],
        )
        seen_urls: set[str] = set()
        text = ""
        for block in msg.content:
            btype = getattr(block, "type", "")
            if btype == "web_search_tool_result":
                for r in getattr(block, "content", []) or []:
                    u = getattr(r, "url", None)
                    if u:
                        seen_urls.add(u)
            elif btype == "text":
                text += getattr(block, "text", "")
                for c in getattr(block, "citations", None) or []:
                    u = getattr(c, "url", None)
                    if u:
                        seen_urls.add(u)
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise ValueError("Claude returned no JSON findings")
        items = json.loads(m.group(0)).get("findings", [])
        out = []
        for i, it in enumerate(items[:limit]):
            url = str(it.get("url", ""))
            if seen_urls and url not in seen_urls:
                continue  # drop anything not backed by an actual search result
            valid = [t for t in it.get("techniques", []) if t in techniques()]
            out.append(
                Finding(
                    id=f"web:{abs(hash(url or it.get('title', i))) % 10**8}",
                    title=str(it.get("title", ""))[:200],
                    url=url,
                    finding=str(it.get("finding", ""))[:600],
                    source=self.name,
                    year=it.get("year") if isinstance(it.get("year"), int) else None,
                    techniques=valid,
                    query=query,
                )
            )
        return out


def make_researcher(name: str, fetch: Fetch | None = None, client: Any = None) -> Researcher:
    if name == "playbook":
        return PlaybookResearcher()
    if name == "arxiv":
        return ArxivResearcher(fetch)
    if name == "semantic_scholar":
        return SemanticScholarResearcher(fetch)
    if name == "openalex":
        return OpenAlexResearcher(fetch)
    if name == "claude_web":
        return ClaudeWebResearcher(client)
    raise ValueError(f"unknown research source {name!r}; choose from {SOURCES}")


@dataclass
class ResearchResult:
    queries: list[str]
    findings: list[Finding]
    errors: dict[str, str]
    per_source: dict[str, int]
    seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "queries": self.queries,
            "findings": [f.to_dict() for f in self.findings],
            "errors": self.errors,
            "per_source": self.per_source,
            "seconds": self.seconds,
        }


def run_research(
    card: DatasetCard,
    sources: list[str] | tuple[str, ...] = ("playbook",),
    limit: int = 6,
    on_event: Event | None = None,
    fetch: Fetch | None = None,
    client: Any = None,
    max_workers: int = 6,
) -> ResearchResult:
    """Run every (source, query) pair in parallel; dedupe, tag techniques, score relevance."""
    emit = on_event or (lambda e: None)
    t0 = time.perf_counter()
    queries = generate_queries(card)
    emit({"stage": "research", "agent": "planner", "status": "queries", "queries": queries})
    agents: dict[str, Researcher] = {}
    errors: dict[str, str] = {}
    for s in sources:
        try:
            agents[s] = make_researcher(s, fetch, client)
        except Exception as exc:  # e.g. anthropic not installed / no key
            errors[s] = f"{type(exc).__name__}: {exc}"
            emit({"stage": "research", "agent": s, "status": "failed", "message": errors[s]})
    jobs = [
        (s, q)
        for s in agents
        for q in (["(knowledge base)"] if s == "playbook" else queries[: 2 if s == "claude_web" else 4])
    ]
    raw: list[Finding] = []
    per_source = dict.fromkeys(agents, 0)
    for s in agents:
        emit({"stage": "research", "agent": s, "status": "running"})
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(agents[s].search, q, card, limit): (s, q) for s, q in jobs}
        for fut in as_completed(futs):
            s, q = futs[fut]
            try:
                found = fut.result()
            except Exception as exc:
                errors[s] = f"{type(exc).__name__}: {str(exc)[:200]}"
                emit({"stage": "research", "agent": s, "status": "error", "query": q, "message": errors[s]})
                continue
            raw += found
            per_source[s] += len(found)
            emit(
                {
                    "stage": "research",
                    "agent": s,
                    "status": "found",
                    "query": q,
                    "count": len(found),
                    "titles": [f.title for f in found[:3]],
                }
            )
    seen: dict[str, Finding] = {}
    for f in raw:
        key = re.sub(r"[^a-z0-9]", "", f.title.lower())[:80]
        if not key:
            continue
        if not f.techniques:
            f.techniques = extract_techniques(f.title + " " + f.finding)
        if f.source != "playbook":
            f.relevance = score_relevance(f, card)
        if key not in seen or seen[key].relevance < f.relevance:
            seen[key] = f
    findings = sorted(seen.values(), key=lambda f: -f.relevance)
    for s in agents:
        emit(
            {
                "stage": "research",
                "agent": s,
                "status": "failed" if s in errors and not per_source[s] else "done",
                "count": per_source[s],
                "message": errors.get(s, ""),
            }
        )
    return ResearchResult(queries, findings, errors, per_source, round(time.perf_counter() - t0, 2))
