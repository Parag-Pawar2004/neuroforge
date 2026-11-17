"""Training jobs: one worker thread per slot (default 1), cancellable, streaming events."""

from __future__ import annotations

import threading
import traceback
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Job:
    id: str
    kind: str
    status: str = "queued"  # queued | running | done | failed | cancelled
    events: list[dict[str, Any]] = field(default_factory=list)
    result: dict[str, Any] | None = None
    error: str | None = None
    cancel: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def push(self, event: dict[str, Any]) -> None:
        with self.lock:
            self.events.append(event)

    def since(self, i: int) -> list[dict[str, Any]]:
        with self.lock:
            return self.events[i:]


class JobManager:
    def __init__(self, workers: int = 1) -> None:
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="nf-worker")
        self.jobs: dict[str, Job] = {}

    def submit(self, job_id: str, kind: str, fn: Callable[[Job], dict[str, Any]]) -> Job:
        job = Job(job_id, kind)
        self.jobs[job_id] = job

        def run() -> None:
            if job.cancel.is_set():
                job.status = "cancelled"
                return
            job.status = "running"
            try:
                job.result = fn(job)
                job.status = "cancelled" if job.cancel.is_set() else "done"
            except Exception as exc:
                job.status = "failed"
                job.error = f"{type(exc).__name__}: {exc}"
                job.push({"stage": "error", "message": job.error, "trace": traceback.format_exc(limit=5)})
            job.push({"stage": "finished", "status": job.status})

        self.pool.submit(run)
        return job

    def get(self, job_id: str) -> Job:
        return self.jobs[job_id]


def ensure_dir(p: str | Path) -> Path:
    d = Path(p)
    d.mkdir(parents=True, exist_ok=True)
    return d
