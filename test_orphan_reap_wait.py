"""
Off-device tests for the orphan reap at server startup (issue #177, rk-sbox record C-178).

The reap runs in WorkerManager.__init__, which server.py builds at module level, so it runs
at the import of server.py, shortly before the server binds. proc.kill() only sends
SIGKILL. Without a wait, a restarted server failed to bind ("Address already in use") on
the board (rk-sbox record C-178); the probable cause is that the orphan, forked from the
old server, still holds the inherited listening socket until it exits (not proven).

Fix under test: _kill_orphaned_workers waits (bounded) with psutil.wait_procs for the
processes it killed before it returns, logs the "Reaped" line with the count of processes
that are gone after the wait, and warns about any process still alive after the bound.

psutil.process_iter, psutil.wait_procs and the module logger are replaced by recorders
that write into one shared event list, so the tests check the call order directly. No
real process is killed, no fork, no sleep.
"""
import types

import psutil
import pytest

from test_worker_pipe_guard import _install_fakes, _load_worker_module


class _FakeProc:
    def __init__(self, events, pid, ppid, cmdline, kill_raises=None):
        self.pid = pid
        self.info = {"pid": pid, "ppid": ppid, "cmdline": cmdline}
        self._events = events
        self._kill_raises = kill_raises

    def kill(self):
        if self._kill_raises is not None:
            raise self._kill_raises
        self._events.append(("kill", self.pid))


class _RecLogger:
    def __init__(self, events):
        self._events = events

    def warning(self, msg, *args):
        self._events.append(("warning", msg % args))

    def info(self, msg, *args):
        self._events.append(("info", msg % args))

    def debug(self, msg, *args):
        self._events.append(("debug", msg % args))

    def error(self, msg, *args):
        self._events.append(("error", msg % args))


@pytest.fixture
def env(monkeypatch):
    _install_fakes()
    worker_mod = _load_worker_module()
    events = []
    state = types.SimpleNamespace(procs=[], alive_pids=set(), wait_calls=[])

    def fake_process_iter(attrs=None):
        return iter(state.procs)

    def fake_wait_procs(procs, timeout=None, callback=None):
        procs = list(procs)
        state.wait_calls.append((procs, timeout))
        events.append(("wait", tuple(p.pid for p in procs), timeout))
        gone = [p for p in procs if p.pid not in state.alive_pids]
        alive = [p for p in procs if p.pid in state.alive_pids]
        return gone, alive

    monkeypatch.setattr(worker_mod.psutil, "process_iter", fake_process_iter)
    monkeypatch.setattr(worker_mod.psutil, "wait_procs", fake_wait_procs)
    monkeypatch.setattr(worker_mod, "logger", _RecLogger(events))
    state.events = events
    state.worker_mod = worker_mod
    state.proc = lambda *a, **k: _FakeProc(events, *a, **k)
    return state


def _orphan_cmd():
    return ["/venv/bin/python", "/venv/bin/rkllama_server", "--models", "/m"]


def _warnings_after_wait(events):
    # The per-process "Killing orphaned ..." WARNINGs come before the wait and are expected.
    wait_idx = next(i for i, e in enumerate(events) if e[0] == "wait")
    return [e[1] for e in events[wait_idx + 1:] if e[0] == "warning"]


def test_only_orphans_are_killed_and_waited_for_with_the_bound(env):
    a = env.proc(101, 1, _orphan_cmd())
    b = env.proc(102, 1, _orphan_cmd())
    other = env.proc(103, 1, ["/usr/bin/python3", "something_else.py"])
    child = env.proc(104, 555, _orphan_cmd())
    env.procs = [a, other, b, child]

    env.worker_mod._kill_orphaned_workers()

    kills = [e for e in env.events if e[0] == "kill"]
    assert kills == [("kill", 101), ("kill", 102)]
    assert len(env.wait_calls) == 1
    waited, timeout = env.wait_calls[0]
    assert waited == [a, b]
    assert timeout == env.worker_mod.ORPHAN_EXIT_WAIT_SECONDS
    assert timeout > 0
    kinds = [e[0] for e in env.events if e[0] in ("kill", "wait")]
    assert kinds == ["kill", "kill", "wait"]
    assert _warnings_after_wait(env.events) == []


def test_reaped_line_comes_after_the_wait(env):
    env.procs = [env.proc(101, 1, _orphan_cmd()), env.proc(102, 1, _orphan_cmd())]

    env.worker_mod._kill_orphaned_workers()

    wait_idx = next(i for i, e in enumerate(env.events) if e[0] == "wait")
    reaped = [i for i, e in enumerate(env.events)
              if e[0] == "info" and e[1] == "Reaped 2 orphaned worker(s) from previous run"]
    assert len(reaped) == 1
    assert reaped[0] > wait_idx
    assert _warnings_after_wait(env.events) == []


def test_process_alive_after_the_bound_gives_one_warning(env):
    env.procs = [env.proc(101, 1, _orphan_cmd()), env.proc(102, 1, _orphan_cmd())]
    env.alive_pids = {102}

    assert env.worker_mod._kill_orphaned_workers() is None

    warnings = _warnings_after_wait(env.events)
    assert len(warnings) == 1
    assert "102" in warnings[0]
    assert "101" not in warnings[0]
    assert str(env.worker_mod.ORPHAN_EXIT_WAIT_SECONDS) in warnings[0]
    # Only the process that is gone counts as reaped.
    reaped = [e[1] for e in env.events if e[0] == "info" and e[1].startswith("Reaped ")]
    assert reaped == ["Reaped 1 orphaned worker(s) from previous run"]


def test_no_orphan_no_wait_and_no_log(env):
    env.procs = [
        env.proc(103, 1, ["/usr/bin/python3", "something_else.py"]),
        env.proc(104, 555, _orphan_cmd()),
    ]

    env.worker_mod._kill_orphaned_workers()

    assert env.wait_calls == []
    assert env.events == []


def test_kill_of_a_vanished_process_does_not_break_the_reap(env):
    gone = env.proc(101, 1, _orphan_cmd(), kill_raises=psutil.NoSuchProcess(101))
    b = env.proc(102, 1, _orphan_cmd())
    env.procs = [gone, b]

    env.worker_mod._kill_orphaned_workers()

    assert [e for e in env.events if e[0] == "kill"] == [("kill", 102)]
    assert len(env.wait_calls) == 1
    assert env.wait_calls[0][0] == [b]
    assert ("info", "Reaped 1 orphaned worker(s) from previous run") in env.events
    assert _warnings_after_wait(env.events) == []
