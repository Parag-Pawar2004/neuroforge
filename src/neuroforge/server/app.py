"""FastAPI app: /api/compile /api/fix /api/codegen /api/export /api/datasets /api/runs /api/research /api/copilot + WebSockets."""

from __future__ import annotations

import asyncio
import json
import os
import threading
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from neuroforge import __version__
from neuroforge.agents import AutoResearch, analyze_dataset
from neuroforge.agents.research import SOURCES
from neuroforge.assistant import SCIENCE_PROBLEMS, TOOLS, chat_turn, llm_available, run_science
from neuroforge.codegen.equivalence import check_equivalence
from neuroforge.codegen.export import export_all
from neuroforge.codegen.source_gen import generate_source
from neuroforge.compete import METRICS, ZOO, Stopped, plan_competition, run_competition
from neuroforge.compiler import apply_fix, compile_graph
from neuroforge.compiler.diagnostics import Fix
from neuroforge.copilot import default_llm, propose_graph
from neuroforge.data.ingest import read_table
from neuroforge.data.profile import profile_dataset
from neuroforge.data.roles import detect_roles
from neuroforge.guided import health_check, run_guided
from neuroforge.ir.schema import Graph
from neuroforge.ops import REGISTRY
from neuroforge.report.explain import explain_op
from neuroforge.server.jobs import Job, JobManager
from neuroforge.store import RunStore

WORKDIR = Path(os.environ.get("NEUROFORGE_HOME", "nf_data"))
WEB_DIR = Path(__file__).resolve().parents[3] / "web"
if not WEB_DIR.exists():  # installed wheel layout
    WEB_DIR = Path(__file__).resolve().parent / "web"

EXAMPLES_DIR = Path(__file__).resolve().parents[3] / "examples"

app = FastAPI(title="NeuroForge", version=__version__)
jobs = JobManager(workers=int(os.environ.get("NEUROFORGE_WORKERS", "1")))
research_jobs = JobManager(workers=1)  # separate pool: a long research run must not block guided training
science_jobs = JobManager(workers=1)
compete_jobs = JobManager(workers=1)
approvals: dict[str, dict[str, Any]] = {}
_store: RunStore | None = None
datasets: dict[str, dict[str, Any]] = {}


def store() -> RunStore:
    global _store
    if _store is None:
        WORKDIR.mkdir(parents=True, exist_ok=True)
        _store = RunStore(WORKDIR / "runs.db")
    return _store


class GraphBody(BaseModel):
    graph: dict[str, Any]
    n_rows: int | None = None


class FixBody(BaseModel):
    graph: dict[str, Any]
    fix: Fix


class CopilotBody(BaseModel):
    prompt: str
    graph: dict[str, Any] | None = None
    n_rows: int | None = None


class ResearchBody(BaseModel):
    dataset_id: str
    target: str | None = None
    task: str | None = None
    source: str | None = None
    sources: list[str] = ["playbook"]
    budget_s: float = 600.0
    max_rounds: int = 3
    seed: int = 0
    approve_plan: bool = False
    use_llm: bool = False


class ChatBody(BaseModel):
    messages: list[dict[str, Any]]
    context: dict[str, Any] = {}


class ScienceBody(BaseModel):
    kind: str
    problem: str
    steps: int | None = None


class CompeteBody(BaseModel):
    dataset_id: str
    target: str
    test_id: str | None = None
    sample_id: str | None = None
    metric: str | None = None
    id_col: str | None = None
    folds: int = 5
    cv: str = "auto"
    group_col: str | None = None
    time_col: str | None = None
    models: list[str] | None = None
    tune_trials: int = 0
    time_budget: float | None = None
    fast: bool = False
    seed: int = 0
    plan_only: bool = False
    practice: float = 0.0


class ApproveBody(BaseModel):
    remove: list[str] = []
    params: dict[str, dict[str, Any]] = {}


class RunBody(BaseModel):
    dataset_id: str
    target: str
    epochs: int = 60
    seed: int = 0
    graph: dict[str, Any] | None = None
    overrides: dict[str, str] | None = None
    try_all: bool = False


def _graph(data: dict[str, Any]) -> Graph:
    try:
        return Graph.from_dict(data)
    except Exception as exc:
        raise HTTPException(422, f"invalid graph: {exc}") from exc


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "version": __version__,
        "mode": "server",
        "llm": "claude" if llm_available() else "offline",
        "features": ["onnx", "science", "research_web", "text", "compete"],
    }


# --------------------------------------------------------------------------- assistant
@app.get("/api/assistant/tools")
def assistant_tools() -> list[dict[str, Any]]:
    return TOOLS


@app.post("/api/chat")
def chat(body: ChatBody) -> dict[str, Any]:
    """One Claude tool-use step; the client runs the tools and posts the results back.

    Without ANTHROPIC_API_KEY this answers ``{"offline": true}`` and the client's offline planner takes over.
    """
    if not llm_available():
        return {"offline": True}
    try:
        return chat_turn(body.messages, body.context)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:  # network, auth, rate limits: let the client fall back
        return {"offline": True, "error": f"{type(exc).__name__}: {exc}"}


@app.get("/api/science/problems")
def science_problems() -> dict[str, dict[str, str]]:
    return SCIENCE_PROBLEMS


@app.post("/api/science")
def start_science(body: ScienceBody) -> dict[str, Any]:
    from neuroforge.assistant.science import resolve

    try:
        resolve(body.kind, body.problem)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    sid = "s" + uuid.uuid4().hex[:10]

    def work(job: Job) -> dict[str, Any]:
        return run_science(body.kind, body.problem, body.steps, job.push, job.cancel.is_set)

    science_jobs.submit(sid, "science", work)
    return {"science_id": sid}


@app.get("/api/science/{sid}")
def get_science(sid: str, since: int = 0) -> dict[str, Any]:
    job = science_jobs.jobs.get(sid)
    if job is None:
        raise HTTPException(404, "unknown science run")
    ev = job.since(since)
    return {
        "status": job.status,
        "result": job.result,
        "error": job.error,
        "events": ev,
        "next": since + len(ev),
    }


@app.post("/api/science/{sid}/cancel")
def cancel_science(sid: str) -> dict[str, str]:
    job = science_jobs.jobs.get(sid)
    if job is None:
        raise HTTPException(404, "unknown science run")
    job.cancel.set()
    return {"status": "cancelling"}


@app.get("/api/compete/options")
def compete_options() -> dict[str, Any]:
    return {
        "metrics": {k: m.to_dict() for k, m in METRICS.items()},
        "models": [
            {"name": c.name, "label": c.label, "family": c.family, "available": c.available}
            for c in ZOO.values()
        ],
    }


def _ds_path(did: str | None) -> str | None:
    if did is None:
        return None
    if did not in datasets:
        raise HTTPException(404, f"unknown dataset_id {did}")
    return str(datasets[did]["path"])


@app.post("/api/compete")
def start_compete(body: CompeteBody) -> dict[str, Any]:
    train = _ds_path(body.dataset_id)
    test, sample = _ds_path(body.test_id), _ds_path(body.sample_id)
    kw: dict[str, Any] = dict(
        test=test,
        sample_submission=sample,
        metric=body.metric,
        id_col=body.id_col,
        folds=body.folds,
        cv=body.cv,
        group_col=body.group_col,
        time_col=body.time_col,
        models=body.models,
    )
    try:
        plan = plan_competition(train, body.target, tune_trials=body.tune_trials, **kw)  # type: ignore[arg-type]
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    if body.plan_only:
        return {"plan": plan}
    cid = "c" + uuid.uuid4().hex[:10]
    out = WORKDIR / "compete" / cid

    def work(job: Job) -> dict[str, Any]:
        try:
            res = run_competition(
                train,
                body.target,
                tune_trials=body.tune_trials,
                time_budget=body.time_budget,
                seed=body.seed,
                fast=body.fast,
                practice=body.practice if body.test_id is None else 0.0,
                out_dir=out,
                on_event=job.push,
                should_stop=job.cancel.is_set,
                **kw,  # type: ignore[arg-type]
            )
        except Stopped:
            return {"stopped": True}
        d = res.to_dict()
        d["card"] = res.card
        return d

    compete_jobs.submit(cid, "compete", work)
    return {"compete_id": cid, "plan": plan}


@app.get("/api/compete/{cid}")
def get_compete(cid: str, since: int = 0) -> dict[str, Any]:
    job = compete_jobs.jobs.get(cid)
    if job is None:
        raise HTTPException(404, "unknown competition run")
    ev = job.since(since)
    return {
        "status": job.status,
        "result": job.result,
        "error": job.error,
        "events": ev,
        "next": since + len(ev),
    }


@app.post("/api/compete/{cid}/cancel")
def cancel_compete(cid: str) -> dict[str, str]:
    job = compete_jobs.jobs.get(cid)
    if job is None:
        raise HTTPException(404, "unknown competition run")
    job.cancel.set()
    return {"status": "cancelling"}


@app.get("/api/compete/{cid}/files/{name}")
def compete_file(cid: str, name: str) -> FileResponse:
    base = (WORKDIR / "compete").resolve()
    p = (base / Path(cid).name / Path(name).name).resolve()
    if base not in p.parents or not p.is_file():
        raise HTTPException(404, "file not found")
    return FileResponse(p, filename=p.name)


@app.get("/api/ops")
def ops() -> list[dict[str, Any]]:
    return [
        {
            "name": s.name,
            "category": s.category,
            "description": s.description,
            "min_inputs": s.min_inputs,
            "max_inputs": s.max_inputs,
            "schema": s.json_schema(),
            "explain": s.explain,
        }
        for s in sorted(REGISTRY.values(), key=lambda s: (s.category, s.name))
    ]


@app.get("/api/examples")
def list_examples() -> list[str]:
    return sorted(p.stem for p in EXAMPLES_DIR.glob("*.nfproj")) if EXAMPLES_DIR.exists() else []


@app.get("/api/examples/{name}")
def get_example(name: str) -> dict[str, Any]:
    p = EXAMPLES_DIR / f"{Path(name).name}.nfproj"
    if not p.is_file():
        raise HTTPException(404, "unknown example")
    import json

    return json.loads(p.read_text())  # type: ignore[no-any-return]


@app.get("/api/explain/{op}")
def explain(op: str) -> dict[str, str]:
    if op not in REGISTRY:
        raise HTTPException(404, f"unknown op {op}")
    return explain_op(op)


@app.post("/api/compile")
def compile_endpoint(body: GraphBody) -> dict[str, Any]:
    return compile_graph(_graph(body.graph), n_rows=body.n_rows).to_dict()


@app.post("/api/fix")
def fix_endpoint(body: FixBody) -> dict[str, Any]:
    g = apply_fix(_graph(body.graph), body.fix)
    return {"graph": g.model_dump(mode="json"), "result": compile_graph(g).to_dict()}


@app.post("/api/codegen")
def codegen(body: GraphBody) -> dict[str, Any]:
    res = compile_graph(_graph(body.graph), n_rows=body.n_rows)
    if not res.ok:
        return {"ok": False, "source": None, "diagnostics": [d.render() for d in res.errors]}
    return {"ok": True, "source": generate_source(res.graph, res.shapes)}


@app.post("/api/export")
def export(body: GraphBody) -> dict[str, Any]:
    res = compile_graph(_graph(body.graph))
    if not res.ok:
        raise HTTPException(422, "graph does not compile: " + "; ".join(d.message for d in res.errors))
    module = res.build_module()
    out = WORKDIR / "exports" / uuid.uuid4().hex[:8]
    files = export_all(module, out)
    report = check_equivalence(module)
    return {
        "directory": str(out),
        "export_id": out.name,
        "files": {k: str(v) for k, v in files.files.items()},
        "errors": files.errors,
        "equivalence": {"ok": report.ok, "max_abs_diff": report.max_abs_diff, "summary": report.summary()},
    }


@app.get("/api/exports/{eid}/{name}")
def export_file(eid: str, name: str) -> FileResponse:
    base = (WORKDIR / "exports").resolve()
    p = (base / Path(eid).name / Path(name).name).resolve()
    if base not in p.parents or not p.is_file():
        raise HTTPException(404, "file not found")
    return FileResponse(p, filename=p.name)


@app.post("/api/datasets")
async def upload_dataset(
    request: Request, filename: str = "data.csv", target: str | None = None
) -> dict[str, Any]:
    raw = await request.body()
    if not raw:
        raise HTTPException(422, "empty upload")
    did = uuid.uuid4().hex[:8]
    path = WORKDIR / "datasets" / f"{did}_{Path(filename).name}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    try:
        df = read_table(path)
    except Exception as exc:
        raise HTTPException(422, f"could not read file: {exc}") from exc
    datasets[did] = {"path": str(path), "columns": df.columns, "name": Path(filename).name}
    prof = profile_dataset(df, target if target in df.columns else None)
    roles = detect_roles(prof) if prof.target else {}
    try:
        card = analyze_dataset(df, Path(filename).name, target if target in df.columns else None).to_dict()
    except Exception:  # the card is a convenience for the Research tab; never fail the upload over it
        card = None
    return {
        "dataset_id": did,
        "card": card,
        "profile": prof.to_dict(),
        "roles": {k: v.__dict__ for k, v in roles.items()},
        "health": health_check(prof, roles) if roles else [],
    }


@app.post("/api/runs")
def start_run(body: RunBody) -> dict[str, Any]:
    if body.dataset_id not in datasets:
        raise HTTPException(404, "unknown dataset_id")
    ds = datasets[body.dataset_id]
    graph = _graph(body.graph) if body.graph else None
    run_id = uuid.uuid4().hex[:10]
    out_dir = WORKDIR / "runs" / run_id

    def work(job: Job) -> dict[str, Any]:
        res = run_guided(
            ds["path"],
            body.target,
            out_dir=out_dir,
            epochs=body.epochs,
            seed=body.seed,
            overrides=body.overrides,
            graph=graph,
            try_all=body.try_all,
            on_event=job.push,
            should_stop=job.cancel.is_set,
            store=store(),
        )
        return {
            "summary": res.summary(),
            "test": res.test_metrics,
            "baseline": res.baseline.metrics,
            "baseline_name": res.baseline.name,
            "ci": res.extras.get("ci"),
            "history": [
                {k: v for k, v in h.items() if k in ("epoch", "train_loss", "val_loss", "val_metric")}
                for h in res.train.history
            ],
            "graph": res.graph.model_dump(mode="json"),
            "comparison": res.comparison,
            "light": res.light,
            "advice": [a.to_dict() for a in res.advice],
            "top_features": res.top_features,
            "artifacts": str(res.out_dir),
            "run_id": res.run_id,
        }

    jobs.submit(run_id, "guided", work)
    return {"run_id": run_id}


@app.get("/api/runs")
def list_runs() -> list[dict[str, Any]]:
    return store().list()


@app.get("/api/runs/compare")
def compare(a: str, b: str) -> dict[str, Any]:
    try:
        return store().compare(a, b)
    except KeyError as exc:
        raise HTTPException(404, f"unknown run {exc}") from exc


@app.get("/api/runs/{run_id}")
def get_run(run_id: str) -> dict[str, Any]:
    job = jobs.jobs.get(run_id)
    if job is None:
        try:
            return store().get(run_id)
        except KeyError as exc:
            raise HTTPException(404, "unknown run") from exc
    return {
        "run_id": run_id,
        "status": job.status,
        "result": job.result,
        "error": job.error,
        "n_events": len(job.events),
    }


@app.post("/api/runs/{run_id}/cancel")
def cancel(run_id: str) -> dict[str, str]:
    job = jobs.jobs.get(run_id)
    if job is None:
        raise HTTPException(404, "unknown run")
    job.cancel.set()
    return {"status": "cancelling"}


@app.get("/api/runs/{run_id}/model_card")
def model_card(run_id: str) -> FileResponse:
    p = WORKDIR / "runs" / run_id / "MODEL_CARD.md"
    if not p.exists():
        raise HTTPException(404, "model card not ready")
    return FileResponse(p, media_type="text/markdown")


@app.get("/api/runs/{run_id}/files/{name}")
def run_file(run_id: str, name: str) -> FileResponse:
    base = (WORKDIR / "runs" / run_id).resolve()
    p = (base / name).resolve()
    if base not in p.parents or not p.is_file():
        raise HTTPException(404, "file not found")
    return FileResponse(p)


class CardBody(BaseModel):
    target: str | None = None
    task: str | None = None
    source: str | None = None


@app.post("/api/datasets/{did}/card")
def dataset_card(did: str, body: CardBody) -> dict[str, Any]:
    """Re-run the Dataset Analyst with your overrides (task, target column, source column)."""
    ds = datasets.get(did)
    if ds is None:
        raise HTTPException(404, "unknown dataset_id")
    df = read_table(ds["path"])
    for col in (body.target, body.source):
        if col and col not in df.columns:
            raise HTTPException(422, f"no column named {col!r}")
    try:
        return analyze_dataset(df, ds.get("name", "dataset"), body.target, body.task, body.source).to_dict()
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/api/research/sources")
def research_sources() -> dict[str, Any]:
    return {
        "sources": list(SOURCES),
        "available": {
            s: (bool(os.environ.get("ANTHROPIC_API_KEY")) if s == "claude_web" else True) for s in SOURCES
        },
        "llm_critic": bool(os.environ.get("ANTHROPIC_API_KEY")),
        "notes": {
            "claude_web": "needs ANTHROPIC_API_KEY",
            "semantic_scholar": "rate-limited without S2_API_KEY",
            "arxiv": "public API",
            "openalex": "public API",
            "playbook": "offline, curated",
        },
    }


@app.post("/api/research")
def start_research(body: ResearchBody) -> dict[str, Any]:
    if body.dataset_id not in datasets:
        raise HTTPException(404, "unknown dataset_id")
    bad = [s for s in body.sources if s not in SOURCES]
    if bad:
        raise HTTPException(422, f"unknown sources {bad}; choose from {list(SOURCES)}")
    ds = datasets[body.dataset_id]
    rid = "r" + uuid.uuid4().hex[:9]
    out_dir = WORKDIR / "research" / rid
    gate: dict[str, Any] = {"event": threading.Event(), "edits": None}
    approvals[rid] = gate

    def approve(plan: Any) -> Any:
        if not gate["event"].wait(timeout=1800):  # nobody answered in 30 min: run the plan as proposed
            return plan
        edits: ApproveBody = gate["edits"] or ApproveBody()
        plan.candidates = [c for c in plan.candidates if c.id not in set(edits.remove)]
        for c in plan.candidates:
            c.params.update({k: v for k, v in edits.params.get(c.id, {}).items() if k in c.params})
        if not plan.candidates:
            raise ValueError("every candidate was removed from the plan")
        return plan

    def work(job: Job) -> dict[str, Any]:
        df = read_table(ds["path"])
        llm = default_llm() if body.use_llm and os.environ.get("ANTHROPIC_API_KEY") else None
        rep = AutoResearch(
            df,
            name=ds.get("name", "dataset"),
            target=body.target,
            task=body.task,
            source=body.source,
            sources=body.sources,
            budget_s=max(20.0, min(body.budget_s, 7200.0)),
            max_rounds=max(1, min(body.max_rounds, 6)),
            seed=body.seed,
            llm=llm,
            on_event=job.push,
            should_stop=job.cancel.is_set,
            approve=approve if body.approve_plan else None,
            out_dir=out_dir,
        ).run()
        return {
            "report": rep.to_dict(),
            "files": {k: Path(v).name for k, v in rep.files.items() if Path(v).is_file()},
        }

    research_jobs.submit(rid, "research", work)
    return {"research_id": rid}


@app.post("/api/research/{rid}/approve")
def approve_research(rid: str, body: ApproveBody) -> dict[str, str]:
    gate = approvals.get(rid)
    if gate is None:
        raise HTTPException(404, "unknown research run")
    gate["edits"] = body
    gate["event"].set()
    return {"status": "approved"}


@app.get("/api/research/{rid}")
def get_research(rid: str) -> dict[str, Any]:
    job = research_jobs.jobs.get(rid)
    if job is None:
        raise HTTPException(404, "unknown research run")
    return {
        "research_id": rid,
        "status": job.status,
        "result": job.result,
        "error": job.error,
        "n_events": len(job.events),
    }


@app.post("/api/research/{rid}/cancel")
def cancel_research(rid: str) -> dict[str, str]:
    job = research_jobs.jobs.get(rid)
    if job is None:
        raise HTTPException(404, "unknown research run")
    job.cancel.set()
    gate = approvals.get(rid)
    if gate:
        gate["event"].set()
    return {"status": "cancelling"}


@app.get("/api/research/{rid}/events")
def research_events(rid: str, since: int = 0) -> dict[str, Any]:
    """Polling fallback for clients that can't keep a WebSocket open."""
    job = research_jobs.jobs.get(rid)
    if job is None:
        raise HTTPException(404, "unknown research run")
    ev = job.since(since)
    return {"events": ev, "next": since + len(ev), "status": job.status}


@app.get("/api/research/{rid}/files/{name}")
def research_file(rid: str, name: str) -> FileResponse:
    base = (WORKDIR / "research" / rid).resolve()
    p = (base / name).resolve()
    if base not in p.parents or not p.is_file():
        raise HTTPException(404, "file not found")
    return FileResponse(p)


@app.post("/api/copilot")
def copilot(body: CopilotBody) -> dict[str, Any]:
    current = _graph(body.graph) if body.graph else None
    res = propose_graph(body.prompt, default_llm(), current, body.n_rows)
    out: dict[str, Any] = {
        "ok": res.ok,
        "attempts": res.attempts,
        "log": res.log,
        "diagnostics": res.diagnostics,
    }
    if res.graph is not None:
        out["graph"] = res.graph.model_dump(mode="json")
        out["compile"] = compile_graph(res.graph, n_rows=body.n_rows).to_dict()
    return out


@app.websocket("/ws/research/{rid}")
async def ws_research(ws: WebSocket, rid: str) -> None:
    await _stream(ws, research_jobs.jobs.get(rid))


@app.websocket("/ws/science/{sid}")
async def ws_science(ws: WebSocket, sid: str) -> None:
    await _stream(ws, science_jobs.jobs.get(sid))


@app.websocket("/ws/compete/{cid}")
async def ws_compete(ws: WebSocket, cid: str) -> None:
    await _stream(ws, compete_jobs.jobs.get(cid))


@app.websocket("/ws/runs/{run_id}")
async def ws_run(ws: WebSocket, run_id: str) -> None:
    await _stream(ws, jobs.jobs.get(run_id))


async def _stream(ws: WebSocket, job: Job | None) -> None:
    await ws.accept()
    if job is None:
        await ws.send_json({"stage": "error", "message": "unknown run"})
        await ws.close()
        return
    sent = 0
    try:
        while True:
            for ev in job.since(sent):
                await ws.send_text(json.dumps(ev, default=str))
                sent += 1
            if job.status in ("done", "failed", "cancelled") and sent >= len(job.events):
                break
            await asyncio.sleep(0.1)
        await ws.close()
    except WebSocketDisconnect:
        return


@app.exception_handler(KeyError)
async def keyerror_handler(_: Request, exc: KeyError) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": f"not found: {exc}"})


if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")
