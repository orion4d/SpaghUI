"""FIFO workflow execution and controls for local jobs."""

import threading
from collections import deque
from time import monotonic
from uuid import uuid4

from studio_log import log


class RunStopped(Exception):
    pass


class Run:
    active = {"running", "pausing", "paused", "stopping", "saving"}

    def __init__(self, number=1, *, label="Workflow"):
        self.id = uuid4().hex
        self.number = number
        self.label = label
        self.condition = threading.Condition()
        self.state = "running"
        self.node = None
        self.progress_total = 0
        self.progress_done = set()
        self.progress_percent = 0
        self.progress_node = None
        self.batch = None
        self.preview_versions = {}
        self.results = {}
        self.timings = []
        self.saved = []
        self.copied = False
        self.seeds = {}
        self.error = None
        self.finished_at = None
        self.history_visible = True

    def checkpoint(self, node=None):
        with self.condition:
            self.node = node
            if self.state == "pausing":
                self.state = "paused"
                log.info("Job %s paused", self.id[:8])
            self.condition.wait_for(lambda: self.state != "paused")
            if self.state == "stopping":
                raise RunStopped()

    def start_progress(self, total):
        with self.condition:
            self.progress_total = total

    def start_batch_item(self, index, total):
        if total <= 1:
            return
        with self.condition:
            if self.batch is None:
                self.batch_static = set(self.progress_done)
            self.batch = {"index": index + 1, "total": total}
            self.progress_done = set(self.batch_static)
            self.progress_node = None
            self.update_progress(0)

    def publish_preview(self, node, result):
        with self.condition:
            self.results[node] = result
            self.preview_versions[node] = self.preview_versions.get(node, 0) + 1

    def publish_files(self, files):
        with self.condition:
            self.saved.extend(files)

    def result(self, node):
        with self.condition:
            return self.results.get(node)

    def report_progress(self, node, name, fraction=0):
        with self.condition:
            self.progress_node = {"id": node, "name": name, "percent": int(100 * fraction)}
            active = fraction if node not in self.progress_done else 0
            self.update_progress(active)

    def complete_node(self, node):
        with self.condition:
            self.progress_done.add(node)
            self.update_progress(0)
            if self.progress_node and self.progress_node["id"] == node:
                self.progress_node = None

    def update_progress(self, active):
        if self.progress_total:
            fraction = (len(self.progress_done) + active) / self.progress_total
            if self.batch:
                fraction = (self.batch["index"] - 1 + min(1, fraction)) / self.batch["total"]
            self.progress_percent = max(self.progress_percent, min(99, int(100 * fraction)))

    def command(self, action):
        with self.condition:
            previous = self.state
            if action == "pause" and self.state == "running":
                self.state = "pausing"
            elif action == "resume" and self.state in {"paused", "pausing"}:
                self.state = "running"
            elif action == "stop" and self.state in {"running", "pausing", "paused"}:
                self.state = "stopping"
            if self.state != previous:
                log.info("Job %s · %s", self.id[:8], self.state)
            self.condition.notify_all()
            return self.status()

    def begin_save(self):
        # Hold the same lock across the last checkpoint and the state transition.
        with self.condition:
            self.checkpoint()
            self.state = "saving"
            self.progress_node = None

    def finish(self, state, *, results=None, timings=None, saved=None, copied=False, seeds=None, error=None):
        with self.condition:
            if self.state == "stopping":
                state = "stopped"
            self.state = state
            self.node = None
            self.finished_at = monotonic()
            self.progress_node = None
            if state == "completed":
                self.progress_percent = 100
                self.results = results or {}
                self.timings = timings or []
                self.saved = saved or []
                self.copied = copied
                self.seeds = seeds or {}
            if state == "failed":
                self.error = error

    def status(self):
        with self.condition:
            return {**self.summary(),
                    "targets": list(self.results), "timings": self.timings,
                    "saved": self.saved, "copied": self.copied, "seeds": self.seeds}

    def summary(self):
        with self.condition:
            return {"id": self.id, "label": self.label, "state": self.state, "node": self.node,
                    "number": self.number, "error": self.error, "finishedAt": self.finished_at,
                    "hasResults": bool(self.results), "progress": self.progress_percent,
                    "progressNode": self.progress_node, "batch": self.batch,
                    "previews": dict(self.preview_versions)}


class Runs:
    def __init__(self):
        self.lock = threading.Lock()
        self.current = None
        self.number = 0
        self.pending = deque()
        self.history = deque()

    def start(self, action, *, count=False, label="Workflow"):
        return self.start_many((action,), count=count, label=label)[0]

    def start_many(self, actions, *, count=False, label="Workflow"):
        with self.lock:
            if len(self.pending) + len(actions) > 64:
                raise ValueError("The queue is full (64 pending jobs).")
            runs = []
            for index, action in enumerate(actions, 1):
                if count:
                    self.number += 1
                title = f"{label} ({index}/{len(actions)})" if len(actions) > 1 else label
                run = Run(max(1, self.number), label=title)
                run.state = "queued"
                self.pending.append((run, action))
                runs.append(run)
                log.info("Queued job %s · %s (%d waiting)", run.id[:8], title, len(self.pending))
            if runs and self.current is None:
                self.current = self.pending[0][0]
                threading.Thread(target=self.work, daemon=True, name="Orion4D workflow queue").start()
            return runs

    def work(self):
        while True:
            with self.lock:
                if not self.pending:
                    self.current = None
                    return
                run, action = self.pending.popleft()
                self.current = run
                with run.condition:
                    run.state = "running"
            try:
                action(run)
            except Exception:
                run.finish("failed", error="The job failed unexpectedly.")
            if run.state in Run.active:
                run.finish("failed", error="The job ended without a result.")
            with self.lock:
                self.remember(run)

    def remember(self, run):
        self.history.appendleft(run)
        while len(self.history) > 40:
            self.history.pop()
        remaining = 128 * 1024 * 1024
        for entry in self.history:
            with entry.condition:
                size = sum(len(item[1]) for item in entry.results.values())
                if entry is not run and size > remaining:
                    entry.results = {}
                else:
                    remaining -= size

    def edit_pending(self, action, run_id=None):
        with self.lock:
            if action == "clear-history":
                for run in self.history:
                    run.history_visible = False
                if self.current and self.current.finished_at is not None:
                    self.current.history_visible = False
                return
            if action in {"clear", "stop-all"}:
                log.info("Cleared %d queued job(s)", len(self.pending))
                for run, _ in self.pending:
                    run.finish("cancelled")
                    self.remember(run)
                self.pending.clear()
                if action == "stop-all" and self.current:
                    self.current.command("stop")
                return
            match = next((item for item in self.pending if item[0].id == run_id), None)
            if match is None:
                raise ValueError("The job is no longer queued.")
            self.pending.remove(match)
            if action == "front":
                self.pending.appendleft(match)
                log.info("Moved job %s to the front of the queue", run_id[:8])
            else:
                match[0].finish("cancelled")
                self.remember(match[0])
                log.info("Cancelled queued job %s", run_id[:8])

    def find(self, run_id):
        with self.lock:
            if self.current and self.current.id == run_id:
                return self.current
            return next((run for run in (*self.history, *(item[0] for item in self.pending)) if run.id == run_id), None)

    def queue_status(self):
        with self.lock:
            current = self.current.summary() if self.current else None
            return {"active": current if current and current["state"] in Run.active else None,
                    "pending": [run.summary() for run, _ in self.pending],
                    "history": [run.summary() for run in self.history if run.history_visible],
                    "finished": [run.id for run in self.history if not run.history_visible]}

    def current_status(self):
        with self.lock:
            return self.current.status() if self.current else {"state": "idle"}
