"""Tracks what keysay is doing while it starts up, for the pill tooltip.

On a first run the app spends several minutes downloading ~7 GB of models and
then a further minute loading them, during which the only feedback was a pill
reading "loading". Two failure modes came out of that: a download that had
finished still showed "downloading" for a further 60 s, and a hard failure sat
on "loading" forever, indistinguishable from slow progress.

So this tracks each step separately — queued, downloading (with bytes and an
ETA), loading, ready, or failed with the reason — and the UI renders the whole
list rather than one word.

Thread-safe: steps are updated from the loader threads and read from the Qt
main thread.
"""

import threading
import time
from dataclasses import dataclass, field
from enum import Enum


class State(str, Enum):
    QUEUED = "queued"
    DOWNLOADING = "downloading"
    LOADING = "loading"
    READY = "ready"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class Step:
    key: str
    label: str
    state: State = State.QUEUED
    detail: str = ""
    bytes_done: int = 0
    bytes_total: int = 0
    started_at: float | None = None
    finished_at: float | None = None
    error: str = ""

    @property
    def elapsed(self) -> float:
        if self.started_at is None:
            return 0.0
        return (self.finished_at or time.time()) - self.started_at

    @property
    def eta_seconds(self) -> float | None:
        """Seconds remaining, from observed throughput. None if not knowable."""
        if self.state is not State.DOWNLOADING:
            return None
        if not self.bytes_total or self.bytes_done <= 0 or not self.started_at:
            return None
        rate = self.bytes_done / max(1e-6, time.time() - self.started_at)
        if rate <= 0:
            return None
        return max(0.0, (self.bytes_total - self.bytes_done) / rate)


def _fmt_size(n: int) -> str:
    if n <= 0:
        return "?"
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit in ("B", "KB") else f"{n:.1f} {unit}"
        n /= 1024.0
    return f"{n:.1f} GB"


def _fmt_duration(sec: float) -> str:
    sec = int(sec)
    if sec < 60:
        return f"{sec}s"
    if sec < 3600:
        return f"{sec // 60}m {sec % 60:02d}s"
    return f"{sec // 3600}h {(sec % 3600) // 60:02d}m"


class StartupProgress:
    """Ordered list of startup steps, updated by loaders, read by the UI."""

    def __init__(self):
        self._lock = threading.Lock()
        self._steps: list[Step] = []
        self._index: dict[str, Step] = {}

    def define(self, key: str, label: str) -> None:
        with self._lock:
            if key in self._index:
                return
            step = Step(key=key, label=label)
            self._steps.append(step)
            self._index[key] = step

    def update(self, key: str, *, state: State | None = None, detail: str | None = None,
               bytes_done: int | None = None, bytes_total: int | None = None,
               error: str | None = None) -> None:
        with self._lock:
            step = self._index.get(key)
            if step is None:
                return
            if state is not None:
                if state in (State.DOWNLOADING, State.LOADING) and step.started_at is None:
                    step.started_at = time.time()
                if state in (State.READY, State.FAILED, State.SKIPPED):
                    step.finished_at = time.time()
                step.state = state
            if detail is not None:
                step.detail = detail
            if bytes_done is not None:
                step.bytes_done = bytes_done
            if bytes_total is not None:
                step.bytes_total = bytes_total
            if error is not None:
                step.error = error

    @property
    def all_done(self) -> bool:
        with self._lock:
            return all(s.state in (State.READY, State.SKIPPED, State.FAILED)
                       for s in self._steps) and bool(self._steps)

    @property
    def any_failed(self) -> bool:
        with self._lock:
            return any(s.state is State.FAILED for s in self._steps)

    @property
    def current(self) -> Step | None:
        """The step being worked on right now, if any."""
        with self._lock:
            for s in self._steps:
                if s.state in (State.DOWNLOADING, State.LOADING):
                    return s
            return None

    def summary_line(self) -> str:
        """One line for the pill: what is happening right now."""
        cur = self.current
        with self._lock:
            done = sum(1 for s in self._steps
                       if s.state in (State.READY, State.SKIPPED))
            total = len(self._steps)
            failed = [s for s in self._steps if s.state is State.FAILED]
        if failed and not cur:
            return f"{failed[0].label} failed"
        if cur is None:
            return "Ready" if done == total else "Starting…"
        if cur.state is State.DOWNLOADING and cur.bytes_total:
            pct = 100.0 * cur.bytes_done / cur.bytes_total
            eta = cur.eta_seconds
            tail = f" · {_fmt_duration(eta)} left" if eta and eta > 1 else ""
            return f"Downloading {cur.label} {pct:.0f}%{tail}"
        verb = "Downloading" if cur.state is State.DOWNLOADING else "Loading"
        return f"{verb} {cur.label} ({done + 1}/{total})"

    def short_line(self) -> str:
        """Very short caption for the pill itself.

        The pill is a small floating capsule, so anything long is clipped
        mid-word — "Downloading Speech recognition 34%" rendered as
        "1 recognitio". Detail belongs in the tooltip; this stays under ~14
        characters.
        """
        cur = self.current
        with self._lock:
            failed = [s for s in self._steps if s.state is State.FAILED]
            done = sum(1 for s in self._steps
                       if s.state in (State.READY, State.SKIPPED))
            total = len(self._steps)
        if cur is None:
            if failed:
                return "Failed"
            return "Ready" if done == total and total else "Starting"
        if cur.state is State.DOWNLOADING and cur.bytes_total:
            return f"{100.0 * cur.bytes_done / cur.bytes_total:.0f}%"
        if cur.state is State.DOWNLOADING:
            return "Downloading"
        return f"Loading {done + 1}/{total}" if total > 1 else "Loading"

    def tooltip(self) -> str:
        """Multi-line breakdown for the hover tooltip.

        Shows every step, what is finished, what is running, and — for a
        download — how much is left. The point is that a first run looks like
        work in progress rather than a hang.
        """
        with self._lock:
            steps = list(self._steps)
        if not steps:
            return "Starting…"

        first_run = any(s.state is State.DOWNLOADING or
                        (s.state is State.QUEUED and s.bytes_total)
                        for s in steps)
        lines = ["First run — downloading models" if first_run else "Starting keysay"]

        for s in steps:
            if s.state is State.READY:
                mark, note = "✓", f"{_fmt_duration(s.elapsed)}" if s.elapsed >= 1 else ""
            elif s.state is State.SKIPPED:
                mark, note = "–", "not enabled"
            elif s.state is State.FAILED:
                mark, note = "✗", s.error or "failed"
            elif s.state is State.DOWNLOADING:
                mark = "⟳"
                if s.bytes_total:
                    eta = s.eta_seconds
                    note = (f"{_fmt_size(s.bytes_done)} / {_fmt_size(s.bytes_total)}"
                            + (f" · {_fmt_duration(eta)} left" if eta and eta > 1 else ""))
                else:
                    note = f"downloading · {_fmt_duration(s.elapsed)}"
            elif s.state is State.LOADING:
                mark, note = "⟳", f"loading · {_fmt_duration(s.elapsed)}"
            else:
                mark, note = "·", "waiting"
            lines.append(f"{mark} {s.label}" + (f"  {note}" if note else ""))

        if any(s.state is State.FAILED for s in steps):
            lines.append("")
            lines.append("Open Settings → Advanced for details.")
        return "\n".join(lines)
