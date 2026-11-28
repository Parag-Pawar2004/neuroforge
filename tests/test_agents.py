"""AutoResearch agents, translation models/metrics, server API and the browser port."""

from __future__ import annotations

import io
import json
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import torch

from neuroforge.agents import AutoResearch, analyze_dataset, make_plan, render_markdown, run_research
from neuroforge.agents.critic import critique, llm_critique
from neuroforge.agents.experiment import ExpResult, prepare
from neuroforge.agents.planner import Candidate
from neuroforge.agents.research import (
    ArxivResearcher,
    ClaudeWebResearcher,
    OpenAlexResearcher,
    SemanticScholarResearcher,
    extract_techniques,
    generate_queries,
)
from neuroforge.text.datasets import glyphic_translation, support_tickets
from neuroforge.text.metrics import bleu, chrf, geo_mean, sentence_chrf, translation_scores
from neuroforge.text.seq2seq import (
    RetrievalBaseline,
    Seq2SeqConfig,
    TranslationModel,
    ensemble_translate,
    generate,
    mbr_consensus,
    train_seq2seq,
)
from neuroforge.text.tokenizers import BPETokenizer, CharTokenizer

ROOT = Path(__file__).resolve().parents[1]
TINY_S2S = {"epochs": 2, "d_model": 32, "ff": 64, "heads": 2, "enc_layers": 1, "dec_layers": 1}


def churn_df(n: int = 600, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    plan = rng.choice(["basic", "pro", "team"], n)
    logit = 2.0 * x1 - x2 + (plan == "basic") * 1.0
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return pl.DataFrame({"customer_id": range(n), "usage": x1, "calls": x2, "plan": plan, "churned": y})


def text_df(kind: str, n: int) -> pl.DataFrame:
    text = support_tickets(n) if kind == "tickets" else glyphic_translation(n, as_csv=True)
    return pl.read_csv(io.StringIO(str(text)))


# ============================================================ metrics + tokenizers + seq2seq
def test_metrics_match_sacrebleu():
    sacrebleu = pytest.importorskip("sacrebleu")
    rng = np.random.default_rng(0)
    vocab = [
        "the",
        "king",
        "of",
        "a",
        "city",
        "sent",
        "ten",
        "silver",
        "to",
        "merchant",
        ",",
        ".",
        "(",
        ")",
        "who-is",
        "3.5",
        "tablets",
    ]
    for _ in range(100):
        hyp = [" ".join(rng.choice(vocab, rng.integers(0, 12))) for _ in range(4)]
        ref = [" ".join(rng.choice(vocab, rng.integers(1, 12))) for _ in range(4)]
        assert chrf(hyp, ref) == pytest.approx(
            sacrebleu.corpus_chrf(hyp, [ref], word_order=2).score, abs=1e-9
        )
        assert bleu(hyp, ref) == pytest.approx(sacrebleu.corpus_bleu(hyp, [ref]).score, abs=1e-9)
        assert sentence_chrf(hyp[0], ref[0]) == pytest.approx(
            sacrebleu.sentence_chrf(hyp[0], [ref[0]], word_order=2).score, abs=1e-9
        )


def test_metric_edge_cases():
    assert chrf(["same text"], ["same text"]) == pytest.approx(100)
    assert bleu(["a b c d e"], ["a b c d e"]) == pytest.approx(100)
    assert bleu([""], ["x y"]) == 0.0 and chrf([""], ["x"]) == 0.0
    s = translation_scores(["the cat sat"], ["the cat sat down"])
    assert s["geo_mean"] == pytest.approx(geo_mean(["the cat sat"], ["the cat sat down"]))


def test_bpe_round_trip_and_char_tokenizer():
    texts = [e for _, e in glyphic_translation(300)]  # type: ignore[misc]
    bpe = BPETokenizer.build(texts, merges=200)
    for t in texts[:50] + ["To Tema, thus says Puqa: the king sent two tablets to the city."]:
        ids = bpe.encode(t, 500)
        assert bpe.decode(ids[1:]) == t
    assert len(bpe.encode(texts[0], 500)) < len(texts[0]) / 2  # merges actually shorten sequences
    ch = CharTokenizer.build(["ab-c"])
    assert ch.decode(ch.encode("ab-cz", 50)[1:]) == "ab-c"  # unknown 'z' is dropped
    again = BPETokenizer(bpe.to_dict()["merges"], bpe.to_dict()["vocab"])
    assert again.encode(texts[3], 500) == bpe.encode(texts[3], 500)


def test_mbr_picks_the_consensus():
    cands = [
        "the king sent ten tablets",
        "the king sent ten tablet",
        "a dog ran",
        "the king sent ten tablets",
    ]
    assert mbr_consensus(cands) == "the king sent ten tablets"
    assert mbr_consensus(["only"]) == "only"


def test_retrieval_baseline_returns_memorised_translations():
    pairs = glyphic_translation(200)
    src, tgt = [p[0] for p in pairs], [p[1] for p in pairs]  # type: ignore[index]
    rb = RetrievalBaseline().fit(src, tgt)
    assert rb.translate(src[:20]) == tgt[:20]


def test_seq2seq_trains_saves_loads_and_ensembles(tmp_path):
    torch.manual_seed(0)
    pairs = glyphic_translation(160)
    src, tgt = [p[0] for p in pairs], [p[1] for p in pairs]  # type: ignore[index]
    cfg = Seq2SeqConfig(**TINY_S2S, average_last=2)
    m = train_seq2seq(src[:120], tgt[:120], src[120:], tgt[120:], cfg)
    assert len(m.history) == 2 and m.history[-1]["val_loss"] < m.history[0]["val_loss"] + 1.0
    out = m.translate(src[120:130])
    assert len(out) == 10 and all(isinstance(o, str) for o in out)
    p = tmp_path / "m.pt"
    m.save(str(p))
    m2 = TranslationModel.load(str(p))
    assert m2.translate(src[120:125]) == m.translate(src[120:125])
    samples = generate(m, src[:3], "sample", n=3, seed=1)
    assert [len(s) for s in samples] == [3, 3, 3]
    hyps, pools = ensemble_translate([m, m2], src[:4], samples=2)
    assert len(hyps) == 4 and all(len(pl_) == 2 * (1 + 2) for pl_ in pools)


# ============================================================ analyst
def test_analyst_detects_modalities_and_respects_overrides():
    t = analyze_dataset(churn_df(), "churn.csv")
    assert (t.modality, t.task, t.target) == ("tabular", "binary", "churned")
    assert any(c.kind == "id" for c in t.columns) and "ID-like" in " ".join(t.observations)
    x = analyze_dataset(text_df("tickets", 300), "tickets.csv")
    assert (x.modality, x.task, x.text_column, x.target, x.n_classes) == (
        "text",
        "text_classification",
        "message",
        "category",
        4,
    )
    g = analyze_dataset(text_df("glyphic", 200), "glyphic.csv")
    assert (g.modality, g.source, g.target) == ("translation", "glyphic", "english")
    assert {"transliteration", "low_resource", "translation"} <= set(g.tags)
    swapped = analyze_dataset(
        text_df("glyphic", 200), "glyphic.csv", target="glyphic", task="translation", source="english"
    )
    assert (swapped.source, swapped.target) == ("english", "glyphic")
    a = analyze_dataset(
        text_df("glyphic", 200).rename({"glyphic": "akkadian_transliteration"}), "akkadian.csv"
    )
    assert "akkadian" in a.tags and "ancient_language" in a.tags
    with pytest.raises(ValueError):
        analyze_dataset(churn_df(), "c.csv", task="translation")
    assert "translate 'glyphic' into 'english'" in g.summary()


# ============================================================ research agents
def test_queries_and_technique_extraction():
    g = analyze_dataset(text_df("glyphic", 100).rename({"glyphic": "akkadian"}), "x.csv")
    q = generate_queries(g)
    assert q[0].startswith("akkadian to English") and any("minimum Bayes risk" in s for s in q)
    assert set(extract_techniques("We fine-tune ByT5 and apply MBR decoding over an ensemble of seeds")) >= {
        "byte_level",
        "pretrained_transformer",
        "mbr_consensus",
    }
    assert extract_techniques("nothing relevant here") == []


ARXIV_XML = """<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom"><entry><id>http://arxiv.org/abs/2305.09860v1</id>
<published>2023-05-17T00:00:00Z</published><title>Epsilon Sampling Rocks: MBR decoding</title>
<summary>Epsilon sampling gives better candidate pools for minimum Bayes risk decoding in machine translation.</summary>
<author><name>M. Freitag</name></author></entry></feed>"""
S2_JSON = {
    "data": [
        {
            "paperId": "abc",
            "title": "Translating Akkadian to English with neural machine translation",
            "abstract": "NMT for Akkadian transliteration.",
            "year": 2023,
            "venue": "PNAS Nexus",
            "url": "https://www.semanticscholar.org/p/abc",
            "authors": [{"name": "G. Gutherz"}],
            "citationCount": 40,
            "externalIds": {"DOI": "10.1093/pnasnexus/pgad096"},
        }
    ]
}
OA_JSON = {
    "results": [
        {
            "id": "https://openalex.org/W1",
            "display_name": "Are character-level translations worth the wait? ByT5 vs mT5",
            "publication_year": 2024,
            "doi": "https://doi.org/10.x/1",
            "cited_by_count": 12,
            "abstract_inverted_index": {"byte-level": [1], "ByT5": [0], "translation": [2]},
            "primary_location": {"source": {"display_name": "ACL"}},
            "authorships": [{"author": {"display_name": "L. Edman"}}],
        }
    ]
}


def fake_fetch(url: str, headers: dict) -> str:  # noqa: ARG001
    if "arxiv" in url:
        return ARXIV_XML
    if "semanticscholar" in url:
        return json.dumps(S2_JSON)
    if "openalex" in url:
        return json.dumps(OA_JSON)
    raise AssertionError(url)


def test_web_research_parsers_and_parallel_run():
    card = analyze_dataset(text_df("glyphic", 100).rename({"glyphic": "akkadian"}), "a.csv")
    a = ArxivResearcher(fake_fetch).search("q", card, 3)[0]
    assert a.year == 2023 and a.url.endswith("2305.09860v1") and "Freitag" in a.authors
    s = SemanticScholarResearcher(fake_fetch).search("q", card, 3)[0]
    assert s.citations == 40 and s.venue == "PNAS Nexus"
    o = OpenAlexResearcher(fake_fetch).search("q", card, 3)[0]
    assert o.finding == "ByT5 byte-level translation" and o.venue == "ACL"
    events = []
    res = run_research(
        card,
        ["playbook", "arxiv", "semantic_scholar", "openalex", "nonsense"],
        fetch=fake_fetch,
        on_event=events.append,
    )
    assert "nonsense" in res.errors and res.per_source["arxiv"] >= 1
    titles = [f.title for f in res.findings]
    assert len(titles) == len(set(t.lower() for t in titles))  # deduplicated
    gut = next(f for f in res.findings if "Akkadian to English" in f.title)
    assert gut.source in ("playbook", "semantic_scholar")
    assert any(e.get("status") == "found" for e in events)


def test_failing_source_is_reported_not_fatal():
    def boom(url: str, headers: dict) -> str:  # noqa: ARG001
        raise ConnectionError("blocked by proxy")

    card = analyze_dataset(churn_df(), "c.csv")
    res = run_research(card, ["playbook", "arxiv"], fetch=boom)
    assert "arxiv" in res.errors and res.per_source["playbook"] > 0


def test_claude_web_researcher_keeps_only_urls_it_saw():
    good, bad = "https://jovyan.substack.com/p/deep-past", "https://invented.example/x"
    payload = {
        "findings": [
            {
                "title": "Deep Past lessons",
                "url": good,
                "year": 2026,
                "finding": "MBR over ByT5 ensembles",
                "techniques": ["mbr_consensus", "not_a_tech"],
            },
            {"title": "Made up", "url": bad, "finding": "x", "techniques": []},
        ]
    }
    msg = SimpleNamespace(
        content=[
            SimpleNamespace(type="web_search_tool_result", content=[SimpleNamespace(url=good)]),
            SimpleNamespace(type="text", text="Here you go: " + json.dumps(payload), citations=None),
        ]
    )
    calls = []
    client = SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: calls.append(kw) or msg))
    card = analyze_dataset(text_df("glyphic", 100), "g.csv")
    out = ClaudeWebResearcher(client=client, model="m").search("q", card, 5)
    assert [f.url for f in out] == [good] and out[0].techniques == ["mbr_consensus"]
    assert calls[0]["tools"][0]["type"] == "web_search_20250305"


# ============================================================ planner + critic
def test_plans_per_modality():
    for df, name, modality, baseline, ensemble in [
        (churn_df(), "c.csv", "tabular", "linear", "ensemble_selection"),
        (text_df("tickets", 200), "t.csv", "text", "word_lr", "ensemble_selection"),
        (text_df("glyphic", 200), "g.csv", "translation", "retrieval", "mbr_consensus"),
    ]:
        card = analyze_dataset(df, name)
        plan = make_plan(card, run_research(card))
        assert card.modality == modality
        assert plan.candidates[0].id == baseline and plan.candidates[0].baseline
        assert plan.ensemble == ensemble and plan.techniques[0].score >= plan.techniques[-1].score
        assert all("Evidence:" in c.rationale for c in plan.candidates[1:] if c.evidence)
    assert any(r["technique"] == "pretrained_transformer" for r in plan.recommendations)


def test_critic_regularises_overfitting_and_does_not_repeat():
    card = analyze_dataset(churn_df(), "c.csv")
    plan = make_plan(card, run_research(card))
    b = prepare(churn_df(), card, plan.metric)
    mlp = next(c for c in plan.candidates if c.kind == "mlp")
    base = plan.candidates[0]
    res = [
        ExpResult(base, "ok", primary=0.70, train_primary=0.71),
        ExpResult(mlp, "ok", primary=0.72, train_primary=0.95),
    ]
    seen = {c.signature() for c in plan.candidates}
    c1 = critique(plan, res, b, 1, seen)
    assert any("overfits" in t for t in c1.thoughts)
    reg = c1.proposals[0]
    assert (
        reg.params["dropout"] > mlp.params["dropout"]
        and reg.params["weight_decay"] > mlp.params["weight_decay"]
    )
    c2 = critique(plan, res, b, 1, seen)
    assert not c2.proposals and any("already tried" in t for t in c2.thoughts)
    llm = SimpleNamespace(
        complete=lambda s, m: json.dumps(
            {
                "thoughts": ["try lr"],
                "proposals": [
                    {"base": mlp.id, "label": "x", "changes": {"dropout": 0.5, "evil": 1}, "why": "w"},
                    {"base": "unknown", "changes": {"a": 1}},
                ],
            }
        )
    )
    c3 = llm_critique(llm, res, b, 1, seen)
    assert len(c3.proposals) == 1 and "evil" not in c3.proposals[0].params
    assert llm_critique(SimpleNamespace(complete=lambda s, m: "no json"), res, b, 1, seen).proposals == []


# ============================================================ end-to-end loops
def test_autoresearch_tabular_end_to_end(tmp_path):
    events = []
    rep = AutoResearch(
        churn_df(800), "churn.csv", budget_s=60, max_rounds=2, on_event=events.append, out_dir=tmp_path
    ).run()
    f = rep.final
    assert f["metric"] == "accuracy" and 0.5 < f["test"]["accuracy"] <= 1
    assert "baseline" in f and "beats_baseline" in f
    stages = {e["stage"] for e in events}
    assert {"agent", "research", "evidence", "plan", "round", "experiment", "thought", "report"} <= stages
    for name in ("REPORT.md", "report.json", "leaderboard.csv", "test_predictions.csv"):
        assert (tmp_path / name).exists(), name
    md = (tmp_path / "REPORT.md").read_text()
    assert "## References" in md and "Grinsztajn" in md or "grinsztajn" in md.lower()
    json.loads((tmp_path / "report.json").read_text())


def test_autoresearch_text_with_plan_approval():
    def approve(plan):
        plan.candidates = [c for c in plan.candidates if c.id != "nbsvm"]
        return plan

    rep = AutoResearch(
        text_df("tickets", 500), "tickets.csv", budget_s=40, max_rounds=1, approve=approve
    ).run()
    ran = {r["id"] for rnd in rep.rounds for r in rnd["results"]}
    assert "nbsvm" not in ran and "word_lr" in ran
    assert rep.final["test"]["accuracy"] > 0.8


def test_autoresearch_translation_tiny(tmp_path):
    torch.manual_seed(0)
    rep = AutoResearch(
        text_df("glyphic", 240),
        "glyphic.csv",
        budget_s=90,
        max_rounds=2,
        out_dir=tmp_path,
        candidate_overrides={"seq2seq": TINY_S2S},
    ).run()
    assert rep.final["metric"] == "geo_mean"
    ids = {r["id"] for rnd in rep.rounds for r in rnd["results"]}
    assert {"retrieval", "s2s_a", "s2s_b"} <= ids
    assert any(p.name.endswith(".pt") for p in (tmp_path / "models").iterdir())
    assert "source,reference,prediction" in (tmp_path / "test_predictions.csv").read_text().splitlines()[0]
    assert "MBR" in render_markdown(rep) or "consensus" in render_markdown(rep).lower()


def test_cancellation_stops_experiments():
    flag = {"stop": False}

    def on_event(e):
        if e.get("stage") == "plan":
            flag["stop"] = True

    with pytest.raises(RuntimeError):  # nothing trained -> clear error
        AutoResearch(
            churn_df(), "c.csv", budget_s=30, on_event=on_event, should_stop=lambda: flag["stop"]
        ).run()


# ============================================================ server + CLI
def test_server_research_flow(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    import neuroforge.server.app as appmod

    monkeypatch.setattr(appmod, "WORKDIR", tmp_path)
    c = TestClient(appmod.app)
    up = c.post("/api/datasets?filename=tickets.csv", content=support_tickets(400).encode()).json()
    assert up["card"]["task"] == "text_classification"
    card = c.post(
        f"/api/datasets/{up['dataset_id']}/card", json={"task": "multiclass", "target": "category"}
    ).json()
    assert card["task"] == "multiclass" and card["modality"] == "tabular"
    assert c.post(f"/api/datasets/{up['dataset_id']}/card", json={"target": "nope"}).status_code == 422
    src = c.get("/api/research/sources").json()
    assert src["available"]["playbook"] and "claude_web" in src["sources"]
    assert (
        c.post("/api/research", json={"dataset_id": up["dataset_id"], "sources": ["bogus"]}).status_code
        == 422
    )
    rid = c.post(
        "/api/research",
        json={"dataset_id": up["dataset_id"], "budget_s": 30, "max_rounds": 1, "approve_plan": True},
    ).json()["research_id"]
    for _ in range(200):
        evs = c.get(f"/api/research/{rid}/events?since=0").json()["events"]
        if any(e.get("status") == "waiting" for e in evs):
            break
        time.sleep(0.05)
    assert c.post(f"/api/research/{rid}/approve", json={"remove": ["char_lr"]}).json()["status"] == "approved"
    for _ in range(600):
        r = c.get(f"/api/research/{rid}").json()
        if r["status"] in ("done", "failed"):
            break
        time.sleep(0.1)
    assert r["status"] == "done", r.get("error")
    rep = r["result"]["report"]
    assert "char_lr" not in {x["id"] for rnd in rep["rounds"] for x in rnd["results"]}
    assert "AutoResearch report" in c.get(f"/api/research/{rid}/files/REPORT.md").text
    assert c.get(f"/api/research/{rid}/files/../../etc/passwd").status_code == 404
    with c.websocket_connect(f"/ws/research/{rid}") as ws:
        first = json.loads(ws.receive_text())
        assert first["stage"] == "agent"


def test_cli_research_sample(tmp_path, capsys):
    from neuroforge.cli import main

    assert (
        main(["research", "--sample", "tickets", "--budget", "30", "--rounds", "1", "--out", str(tmp_path)])
        == 0
    )
    out = capsys.readouterr().out
    assert "[analyst]" in out and "final system" in out and (tmp_path / "REPORT.md").exists()


# ============================================================ browser port parity
def test_browser_agents_match_python():
    from neuroforge.agents.research import PlaybookResearcher

    data = json.loads((ROOT / "site" / "data.json").read_text())
    rng = np.random.default_rng(1)
    n = 300
    tab = pl.DataFrame(
        {
            "id": range(n),
            "age": rng.integers(18, 80, n),
            "income": rng.normal(50, 10, n).round(2),
            "region": rng.choice(["north", "south"], n),
            "signup_date": [f"2024-01-{1 + i % 28:02d}" for i in range(n)],
            "default": (rng.random(n) < 0.1).astype(int),
        }
    )
    sets = [
        {"name": "credit_default.csv", "text": tab.write_csv()},
        {"name": "tickets.csv", "text": support_tickets(300)},
        {"name": "glyphic_translation.csv", "text": glyphic_translation(200, as_csv=True)},
        {
            "name": "akkadian_corpus.csv",
            "text": text_df("glyphic", 150)
            .rename({"glyphic": "transliteration", "english": "translation"})
            .write_csv(),
        },
        {
            "name": "swap.csv",
            "text": glyphic_translation(120, as_csv=True),
            "target": "glyphic",
            "task": "translation",
            "source": "english",
        },
        {
            "name": "houses.csv",
            "text": pl.DataFrame(
                {
                    "rooms": rng.integers(1, 6, n),
                    "area": rng.normal(80, 20, n).round(1),
                    "price": rng.normal(300, 50, n).round(1),
                }
            ).write_csv(),
        },
    ]
    out = subprocess.run(
        ["node", str(ROOT / "tests" / "js" / "research_runner.js")],
        input=json.dumps({"data": data, "datasets": sets}),
        capture_output=True,
        text=True,
        check=True,
    )
    for d, js in zip(sets, json.loads(out.stdout), strict=True):
        df = pl.read_csv(io.StringIO(d["text"]), try_parse_dates=True)
        card = analyze_dataset(df, d["name"], d.get("target"), d.get("task"), d.get("source"))
        py = card.to_dict()
        for k in (
            "modality",
            "task",
            "target",
            "source",
            "text_column",
            "time_column",
            "n_classes",
            "languages",
            "keywords",
            "observations",
            "tags",
        ):
            assert js["card"][k] == py[k], (d["name"], k, js["card"][k], py[k])
        assert [c["kind"] for c in js["card"]["columns"]] == [c.kind for c in card.columns], d["name"]
        assert js["queries"] == generate_queries(card), d["name"]
        found = PlaybookResearcher().search("", card, 6)
        assert js["findings"] == [[f.id, f.relevance] for f in found], d["name"]
        res = SimpleNamespace(findings=found)
        plan = make_plan(card, res)  # type: ignore[arg-type]
        assert [(c["id"], c["kind"], c["params"], c["rationale"]) for c in js["plan"]["candidates"]] == [
            (c.id, c.kind, c.params, c.rationale) for c in plan.candidates
        ], d["name"]
        assert [(t["id"], t["score"]) for t in js["plan"]["techniques"]] == [
            (t.id, t.score) for t in plan.techniques
        ]
        assert js["plan"]["ensemble"] == plan.ensemble and js["plan"]["metric"] == plan.metric
        assert [r["technique"] for r in js["plan"]["recommendations"]] == [
            r["technique"] for r in plan.recommendations
        ]


def test_sample_text_js_is_current():
    import importlib.util

    spec = importlib.util.spec_from_file_location("site_build", ROOT / "site" / "build.py")
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    assert (ROOT / "web" / "samples_text.js").read_text() == mod.sample_text_js(), (
        "run: python site/build.py --refresh"
    )


def test_candidate_signature_distinguishes_seeds_only_for_seq2seq():
    a = Candidate("a", "seq2seq", "x", {"d_model": 8, "seed": 1})
    b = Candidate("b", "seq2seq", "x", {"d_model": 8, "seed": 2})
    c = Candidate("c", "mlp", "x", {"hidden": [8], "seed": 1})
    d = Candidate("d", "mlp", "x", {"hidden": [8], "seed": 2})
    assert a.signature() != b.signature() and c.signature() == d.signature()
