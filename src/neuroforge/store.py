"""A small experiment store (SQLite): every run keeps IR snapshot + hash, dataset fingerprint, config, seed, metrics."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any

from neuroforge.ir.schema import Graph

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
  id TEXT PRIMARY KEY, name TEXT, created REAL, status TEXT, ir_hash TEXT, graph_json TEXT,
  dataset_fingerprint TEXT, config_json TEXT, seed INTEGER, git_commit TEXT, metrics_json TEXT,
  history_json TEXT, artifacts_dir TEXT
)"""


def git_commit() -> str | None:
    try:
        return (
            subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=3, check=True
            ).stdout.strip()
            or None
        )
    except Exception:
        return None


class RunStore:
    def __init__(self, path: str | Path = "neuroforge.db") -> None:
        self.path = str(path)
        with self._conn() as c:
            c.execute(_SCHEMA)

    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.path)
        c.row_factory = sqlite3.Row
        return c

    def create(
        self,
        name: str,
        graph: Graph,
        config: dict[str, Any],
        dataset_fingerprint: str = "",
        seed: int = 0,
        artifacts_dir: str = "",
    ) -> str:
        rid = uuid.uuid4().hex[:10]
        with self._conn() as c:
            c.execute(
                "INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    rid,
                    name,
                    time.time(),
                    "running",
                    graph.content_hash(),
                    graph.to_json(None),
                    dataset_fingerprint,
                    json.dumps(config, default=str),
                    seed,
                    git_commit(),
                    "{}",
                    "[]",
                    artifacts_dir,
                ),
            )
        return rid

    def update(self, rid: str, **fields: Any) -> None:
        cols = {"status", "metrics_json", "history_json", "artifacts_dir"}
        sets, vals = [], []
        for k, v in fields.items():
            key = {"metrics": "metrics_json", "history": "history_json"}.get(k, k)
            if key not in cols:
                raise KeyError(k)
            sets.append(f"{key}=?")
            vals.append(json.dumps(v, default=str) if key.endswith("_json") else v)
        with self._conn() as c:
            c.execute(f"UPDATE runs SET {', '.join(sets)} WHERE id=?", (*vals, rid))

    def get(self, rid: str) -> dict[str, Any]:
        with self._conn() as c:
            row = c.execute("SELECT * FROM runs WHERE id=?", (rid,)).fetchone()
        if row is None:
            raise KeyError(rid)
        d = dict(row)
        for k in ("graph_json", "config_json", "metrics_json", "history_json"):
            d[k.removesuffix("_json")] = json.loads(d.pop(k))
        return d

    def list(self) -> list[dict[str, Any]]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT id,name,created,status,ir_hash,seed,git_commit,metrics_json FROM runs ORDER BY created DESC"
            ).fetchall()
        return [{**dict(r), "metrics": json.loads(r["metrics_json"])} for r in rows]

    def compare(self, a: str, b: str) -> dict[str, Any]:
        ra, rb = self.get(a), self.get(b)
        return {
            "graph_diff": diff_graphs(Graph.model_validate(ra["graph"]), Graph.model_validate(rb["graph"])),
            "config_diff": {
                k: [ra["config"].get(k), rb["config"].get(k)]
                for k in sorted(set(ra["config"]) | set(rb["config"]))
                if ra["config"].get(k) != rb["config"].get(k)
            },
            "metrics": {"a": ra["metrics"], "b": rb["metrics"]},
            "curves": {
                "a": [h.get("val_loss") for h in ra["history"]],
                "b": [h.get("val_loss") for h in rb["history"]],
            },
        }


def diff_graphs(a: Graph, b: Graph) -> dict[str, Any]:
    na, nb = a.node_map(), b.node_map()
    changed = {
        i: {"from": na[i].params, "to": nb[i].params}
        for i in na.keys() & nb.keys()
        if na[i].params != nb[i].params or na[i].op != nb[i].op
    }
    ea = {(e.src.node, e.dst.node, e.dst.port) for e in a.edges}
    eb = {(e.src.node, e.dst.node, e.dst.port) for e in b.edges}
    return {
        "added_nodes": sorted(nb.keys() - na.keys()),
        "removed_nodes": sorted(na.keys() - nb.keys()),
        "changed_nodes": changed,
        "added_edges": sorted(eb - ea),
        "removed_edges": sorted(ea - eb),
        "identical": a.content_hash() == b.content_hash(),
    }
