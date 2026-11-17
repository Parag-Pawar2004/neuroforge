"""FastAPI app: /api/compile /api/fix /api/codegen /api/export /api/datasets /api/runs /api/copilot + WebSocket telemetry."""

from __future__ import annotations

import asyncio
import os
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from neuroforge import __version__
from neuroforge.codegen.equivalence import check_equivalence
from neuroforge.codegen.export import export_all
from neuroforge.codegen.source_gen import generate_source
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
def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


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
        "files": {k: str(v) for k, v in files.files.items()},
        "errors": files.errors,
        "equivalence": {"ok": report.ok, "max_abs_diff": report.max_abs_diff, "summary": report.summary()},
    }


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
    datasets[did] = {"path": str(path), "columns": df.columns}
    prof = profile_dataset(df, target if target in df.columns else None)
    roles = detect_roles(prof) if prof.target else {}
    return {
        "dataset_id": did,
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


@app.websocket("/ws/runs/{run_id}")
async def ws_run(ws: WebSocket, run_id: str) -> None:
    await ws.accept()
    job = jobs.jobs.get(run_id)
    if job is None:
        await ws.send_json({"stage": "error", "message": "unknown run"})
        await ws.close()
        return
    sent = 0
    try:
        while True:
            for ev in job.since(sent):
                await ws.send_json(ev)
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
