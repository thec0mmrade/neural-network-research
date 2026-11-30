"""--parallel (R42): several Claude calls in flight at once, with the same records, files and resume behaviour."""
import threading
import time

import pytest

import probe.atlas.__main__ as cli
import probe.atlas.llm as llm
from probe.atlas import runner
from probe.atlas.batches import MASS_REFUSALS, process
from probe.atlas.llm import LimitReached, Refused, RunStopped, call_with_wait
from probe.atlas.status import Status
from probe.atlas.store import read_json


@pytest.fixture(autouse=True)
def rearm_stop():
    llm.clear_stop()
    yield
    llm.clear_stop()


def slow_work(delay=0.05, refuse=(), stop_on=None):
    """A thread-safe fake `work` that records how many calls overlap."""
    lock, state = threading.Lock(), {"now": 0, "max": 0, "calls": []}

    def work(chunk):
        nids = [x["nid"] for x in chunk]
        with lock:
            state["now"] += 1
            state["max"] = max(state["max"], state["now"])
            state["calls"].append(nids)
        try:
            if stop_on is not None and stop_on in nids:
                raise RunStopped("boom")
            time.sleep(delay)
            if any(n in refuse for n in nids):
                raise Refused("declined")
            return [{"nid": n, "v": n * 2} for n in nids]
        finally:
            with lock:
                state["now"] -= 1
    return work, state


def items(n):
    return [{"nid": i} for i in range(n)]


def names(folder):
    return sorted(p.name for p in folder.glob("*.json"))


def test_parallel_gives_the_same_records_and_files_as_serial(tmp_path):
    serial, parallel = tmp_path / "serial", tmp_path / "parallel"
    work, _ = slow_work()
    a = process(items(12), 2, serial, work)
    work, state = slow_work()
    b = process(items(12), 2, parallel, work, workers=3)
    assert a == b and [r["nid"] for r in b] == list(range(12))
    assert names(serial) == names(parallel)
    assert state["max"] == 3                       # three at once, never more


def test_one_worker_is_the_serial_path(tmp_path):
    work, state = slow_work(delay=0.01)
    process(items(6), 2, tmp_path, work, workers=1)
    assert state["max"] == 1


def test_refused_chunk_splits_inside_its_worker(tmp_path):
    work, _ = slow_work(refuse={5})
    out = process(items(8), 2, tmp_path, work, workers=3)
    assert [r["nid"] for r in out] == list(range(8))
    assert out[5] == {"nid": 5, "failed": "declined"} and out[4] == {"nid": 4, "v": 8}
    assert {"batch_4_1.json", "batch_5_1.json", "split_4_2.json"} <= set(names(tmp_path))


def test_a_stop_in_one_worker_stores_nothing_after_it_and_raises_that_error(tmp_path, monkeypatch):
    killed = []
    monkeypatch.setattr(llm, "stop_inflight", lambda: killed.append(1) or 0)
    work, state = slow_work(delay=0.3, stop_on=1)
    with pytest.raises(RunStopped, match="boom"):
        process(items(20), 1, tmp_path, work, workers=2)
    assert not list(tmp_path.glob("batch_*.json"))     # nid 0 finished after the stop: not stored
    assert len(state["calls"]) == 2 and killed           # no new call after the stop; in-flight calls killed


def test_limit_in_a_worker_propagates_and_saves_nothing(tmp_path):
    def work(chunk):
        raise LimitReached(None)
    with pytest.raises(LimitReached):
        process(items(4), 1, tmp_path, work, workers=2)
    assert not list(tmp_path.glob("batch_*.json"))


def test_mass_refusal_still_stops_and_removes_refusals_under_concurrency(tmp_path):
    work, _ = slow_work(delay=0.01, refuse=set(range(100)))
    with pytest.raises(RunStopped, match="refused"):
        process(items(MASS_REFUSALS + 10), 1, tmp_path, work, workers=3)
    assert not list(tmp_path.glob("batch_*.json"))


def test_resume_with_more_workers_pays_only_for_the_rest(tmp_path):
    work, _ = slow_work(delay=0.01)
    process(items(6), 2, tmp_path, work)                  # chunks 0-5 stored by a serial run
    work, state = slow_work(delay=0.01)
    out = process(items(12), 2, tmp_path, work, workers=3)
    assert [r["nid"] for r in out] == list(range(12))
    assert sorted(n for c in state["calls"] for n in c) == list(range(6, 12))


# ---- llm: stopping kills calls in flight

def test_stop_inflight_kills_a_running_claude_and_ends_its_call(fake_cfg, status, tmp_path):
    import os
    cfg, errors = fake_cfg("hang"), []
    state = tmp_path / "fake_state_1"

    def call():
        try:
            call_with_wait(cfg, status, "s", "p", {"type": "object"})
        except BaseException as e:
            errors.append(e)

    t = threading.Thread(target=call, daemon=True)     # never keeps pytest alive, whatever happens below
    t.start()
    try:
        deadline = time.time() + 10
        while not (state.exists() and state.read_text().strip()) and time.time() < deadline:
            time.sleep(0.05)                           # the fake writes its pid once it is running
        pid = int(state.read_text())
        assert llm.stop_inflight() == 1
        t.join(10)
        assert not t.is_alive() and isinstance(errors[0], RunStopped)
    finally:
        llm.stop_inflight()                            # a failed assert above must not leave the call running
        t.join(10)
    time.sleep(0.3)
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    assert not llm._INFLIGHT


def test_a_stop_ends_a_usage_wait_at_once(tiny_cfg, status, monkeypatch):
    monkeypatch.setattr(llm, "call_claude", lambda *a, **k: (_ for _ in ()).throw(LimitReached(time.time() + 3600)))
    threading.Timer(0.2, llm.stop_inflight).start()
    t0 = time.time()
    with pytest.raises(RunStopped):
        call_with_wait(tiny_cfg, status, "s", "p", {"type": "object"})
    assert time.time() - t0 < 5


# ---- status from several threads

def test_status_counts_calls_and_usage_from_threads(tmp_path):
    st = Status(tmp_path / "s.json")

    def worker():
        for _ in range(50):
            st.calling(time.time())
            st.usage(10, 1)
            st.calling(None)
    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads: t.start()
    for t in threads: t.join()
    st.flush()
    d = read_json(st.path)
    assert d["usage"] == {"input_tokens": 4000, "output_tokens": 400, "calls": 400} and d["call"] is None


def test_status_shows_calls_in_flight_and_pause_until_the_last_waiter_resumes(tmp_path):
    st = Status(tmp_path / "s.json")
    go = [threading.Event() for _ in range(4)]

    def a():
        st.calling(100.0); st.paused("limit A", 500.0); go[0].set(); go[1].wait(); st.resumed(); st.calling(None); go[2].set()

    def b():
        st.calling(50.0); st.paused("limit B", 600.0); go[3].set(); go[1].wait(); go[2].wait()
    ta, tb = threading.Thread(target=a), threading.Thread(target=b)
    ta.start(); go[0].wait(); tb.start(); go[3].wait()
    assert read_json(st.path)["call"] == {"since": 50.0, "n": 2} and read_json(st.path)["pause"]["reason"] == "limit B"
    go[1].set(); go[2].wait(); ta.join()
    d = read_json(st.path)
    assert d["pause"]["reason"] == "limit B" and d["call"] == {"since": 50.0, "n": 1}   # B still waits
    tb.join()


# ---- command line

@pytest.fixture
def cli_cfg(tiny_cfg, monkeypatch):
    monkeypatch.setattr(cli, "Config", lambda: tiny_cfg)
    seen = []
    monkeypatch.setattr(runner, "run", lambda cfg: seen.append(cfg) or "complete")
    return seen


def test_parallel_flag_reaches_the_run(cli_cfg):
    assert cli.main(["run", "--parallel", "3"]) == 0 and cli_cfg[-1].parallel == 3
    assert cli.main(["run"]) == 0 and cli_cfg[-1].parallel == 1


@pytest.mark.parametrize("bad", ["0", "5", "two", "-1"])
def test_parallel_flag_rejects_out_of_range(cli_cfg, bad):
    with pytest.raises(SystemExit):
        cli.main(["run", "--parallel", bad])
    assert not cli_cfg


def test_parallel_stays_out_of_the_prompt_fingerprint(tiny_cfg):
    from dataclasses import replace

    from probe.atlas import pilot
    assert pilot.prompt_parts(replace(tiny_cfg, parallel=3)) == pilot.prompt_parts(tiny_cfg)


PARALLEL_CHILD = """
import sys
from pathlib import Path
import dataclasses
import probe.atlas.llm as llm
from probe.atlas.__main__ import _install_signal_handlers
from probe.atlas.batches import process
from probe.atlas.config import Config
from probe.atlas.status import Status

llm.LLM_CWD = Path(sys.argv[2])
_install_signal_handlers()
cfg = dataclasses.replace(Config.tiny(Path(sys.argv[3])), claude_bin=sys.argv[1])
status = Status(Path(sys.argv[3]) / "status.json")
work = lambda chunk: [llm.call_with_wait(cfg, status, "s", "p", {"type": "object"}).data]
process([{"nid": i} for i in range(6)], 1, Path(sys.argv[3]) / "out", work, status=status, workers=3)
"""


def test_sigterm_kills_every_parallel_claude_child(fake_cfg, tmp_path):
    """M5 + R42: SIGTERM reaches only the main thread; the claude children of all three workers must still die."""
    import os
    import signal
    import subprocess
    import sys
    cfg = fake_cfg("hang")
    marker = str(tmp_path / "fake_state_1")

    def claudes():
        r = subprocess.run(["pgrep", "-f", marker], capture_output=True, text=True)
        return {int(p) for p in r.stdout.split()}

    child = subprocess.Popen([sys.executable, "-c", PARALLEL_CHILD, cfg.claude_bin, str(tmp_path / "llm_cwd"),
                              str(tmp_path / "root")])
    try:
        for _ in range(300):
            if len(claudes()) >= 3:
                break
            time.sleep(0.05)
        running = claudes()
        assert len(running) == 3
        os.kill(child.pid, signal.SIGTERM)
        assert child.wait(timeout=30) == 128 + signal.SIGTERM
    finally:
        if child.poll() is None:
            child.kill()
    time.sleep(0.5)
    assert not claudes()
    assert not list((tmp_path / "root" / "out").glob("batch_*.json"))
