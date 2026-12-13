"""status.json writer and overall-progress estimate. No torch: the viewer imports this on CPU."""
from __future__ import annotations

import functools
import os
import threading
import time
from pathlib import Path

from probe.atlas.store import atomic_write_json, read_json

STAGES = ("corpus", "thinking", "assemble", "record", "pilot", "layers", "research", "report")
DEFAULT_HOURS = {"corpus": 1, "thinking": 7, "assemble": 0.2, "record": 10,
                 "pilot": 3, "layers": 150, "research": 3, "report": 0.2}
MEASURE_AFTER = 0.02     # trust the measured speed once a stage is this far along
WRITE_INTERVAL_S = 1.0


def _locked(method):
    """Run `method` under the status lock: with --parallel, worker threads and heartbeats write at once (R42)."""
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return wrapper


def plan_hours(plan) -> dict[str, float]:
    """The stages and expected hours, in order: a status file's own `plan` ([[name, hours], ...]) if valid, else
    the atlas pipeline. Other pipelines (level 5's atlas_edit) write a plan so the viewer shows their stages."""
    if isinstance(plan, list) and plan and all(
            isinstance(p, (list, tuple)) and len(p) == 2 and isinstance(p[0], str)
            and isinstance(p[1], (int, float)) and not isinstance(p[1], bool) for p in plan):
        return {name: float(hours) for name, hours in plan}
    return {name: DEFAULT_HOURS[name] for name in STAGES}


def overall_fraction(stages: dict[str, dict], plan=None) -> float:
    """Progress over all stages, each weighted by its expected hours.

    Expected hours are the default (or the plan's) until a stage is MEASURE_AFTER done, then
    active_s / fraction (the stage's measured total).
    """
    total = done = 0.0
    for name, default in plan_hours(plan).items():
        st = stages.get(name) or {}
        frac = min(st.get("done", 0) / st["total"], 1.0) if st.get("total") else 0.0
        hours = default
        if frac >= MEASURE_AFTER and st.get("active_s", 0) > 0:
            hours = st["active_s"] / 3600 / frac
        total += hours
        done += hours * frac
    return done / total if total else 0.0


class Status:
    def __init__(self, path: Path, clock=time, plan: list | None = None):
        self.path = Path(path)
        self._clock = clock
        old = read_json(self.path)
        d = old if isinstance(old, dict) else {}
        now = clock.time()
        self.started_at = d.get("started_at", now)
        self.active_s = d.get("active_s", 0.0)
        self.paused_s = d.get("paused_s", 0.0)
        self.current_stage = d.get("current_stage")
        self.stages = d.get("stages", {})
        self.layers = d.get("layers", {})
        self.usage_ = d.get("usage", {"input_tokens": 0, "output_tokens": 0, "calls": 0})
        self.scores_ = d.get("scores", {"primary": {}, "ac_matched": {}})
        self.latest_ = d.get("latest", {})
        self.note_ = d.get("note")
        self.plan_ = [list(p) for p in plan] if plan is not None else d.get("plan")   # None: the atlas stages
        self.pause = None            # a restarted run is not paused
        self.call = None             # {"since": earliest start, "n": calls} while Claude calls are in flight
        self._lock = threading.RLock()
        self._calls: dict[int, float] = {}     # thread id -> start of its call in flight
        self._pauses: dict[int, dict] = {}     # thread id -> the pause it is waiting out
        self.pid = d.get("pid")      # the writing run's process id; None once it has exited
        self._last = now
        self._last_write = float("-inf")

    def _tick(self) -> float:
        now = self._clock.time()
        dt = max(now - self._last, 0.0)
        self._last = now
        if self.pause:
            self.paused_s += dt
        else:
            self.active_s += dt
            if self.current_stage in self.stages:
                self.stages[self.current_stage]["active_s"] += dt
        return now

    @_locked
    def _write(self, now: float, force: bool = False) -> None:
        if not force and now - self._last_write < WRITE_INTERVAL_S:
            return
        self._last_write = now
        atomic_write_json(self.path, {
            "updated_at": now, "started_at": self.started_at,
            "active_s": self.active_s, "paused_s": self.paused_s,
            "pause": self.pause, "call": self.call, "pid": self.pid, "current_stage": self.current_stage,
            "stages": self.stages, "layers": self.layers, "usage": self.usage_,
            "scores": self.scores_, "latest": self.latest_, "note": self.note_,
            **({"plan": self.plan_} if self.plan_ is not None else {}),
        })

    @_locked
    def flush(self) -> None:
        self._write(self._tick(), force=True)

    @_locked
    def stage(self, name: str, done: int, total: int, unit: str) -> None:
        now = self._tick()
        changed = name != self.current_stage
        self.current_stage = name
        prev = self.stages.get(name, {})
        self.stages[name] = {"done": done, "total": total, "unit": unit,
                             "active_s": prev.get("active_s", 0.0)}
        self._write(now, force=changed)

    @_locked
    def started(self) -> None:
        """A run has started in this process: record its pid and clear any pause or call a dead run left behind (M4)."""
        now = self._tick()
        self.pid, self.pause, self.call = os.getpid(), None, None
        self._calls.clear(), self._pauses.clear()
        self._write(now, force=True)

    @_locked
    def closed(self) -> None:
        """The run is exiting: the final flush (R9), and the viewer must not keep showing it as running, paused or calling."""
        self._tick()
        self.pid, self.pause, self.call = None, None, None
        self._calls.clear(), self._pauses.clear()
        self.flush()

    @_locked
    def beat(self) -> None:
        """Heartbeat during a long blocking wait: rewrite the file so the viewer knows the run is alive (M3)."""
        self._write(self._tick(), force=True)

    @_locked
    def calling(self, since: float | None) -> None:
        """Mark this thread's Claude call as in flight since `since`, or finished (None).

        status.json shows the earliest start among the calls in flight and how many there are."""
        now = self._tick()
        me = threading.get_ident()
        if since is None:
            self._calls.pop(me, None)
        else:
            self._calls[me] = since
        self.call = {"since": min(self._calls.values()), "n": len(self._calls)} if self._calls else None
        self._write(now, force=True)

    @_locked
    def paused(self, reason: str, resumes_at: float | None, since: float | None = None) -> None:
        """This thread waits (usage limit or outage). The run shows as paused while any thread waits."""
        now = self._tick()
        pause = {"reason": reason, "resumes_at": resumes_at}
        if since is not None:
            pause["since"] = since
        self._pauses[threading.get_ident()] = pause
        self.pause = pause
        self._write(now, force=True)

    @_locked
    def resumed(self) -> None:
        """This thread's wait is over; the run stays paused while another thread still waits."""
        now = self._tick()
        self._pauses.pop(threading.get_ident(), None)
        self.pause = next(reversed(self._pauses.values()), None)
        self._write(now, force=True)

    @_locked
    def layer(self, layer: int, state: str, done: int, total: int,
              mean_score: float | None) -> None:
        now = self._tick()
        self.layers[str(layer)] = {"state": state, "done": done, "total": total,
                                   "mean_score": mean_score}
        self._write(now)

    @_locked
    def usage(self, input_tokens: int, output_tokens: int) -> None:
        now = self._tick()
        self.usage_["input_tokens"] += input_tokens
        self.usage_["output_tokens"] += output_tokens
        self.usage_["calls"] += 1
        self._write(now)

    @_locked
    def scores(self, primary: dict, ac_matched: dict) -> None:
        now = self._tick()
        self.scores_ = {"primary": primary, "ac_matched": ac_matched}
        self._write(now)

    @_locked
    def latest(self, neuron: dict) -> None:
        now = self._tick()
        self.latest_ = neuron
        self._write(now)

    @_locked
    def note(self, text: str) -> None:
        now = self._tick()
        self.note_ = text
        self._write(now)
