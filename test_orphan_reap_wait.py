"""The fakes write into one event list, so the tests can check the order of the kills, the wait and the
log lines."""
import multiprocessing
import sys
import types

import psutil
import pytest

from test_worker_pipe_guard import _install_fakes, _load_worker_module


class _FakeProc:
    def __init__(self, events, pid, ppid, cmdline, kill_raises=None, name="rkllama-worker", environ=None,
                 status=psutil.STATUS_SLEEPING):
        self.pid = pid
        self.info = {"pid": pid, "ppid": ppid, "name": name, "status": status, "cmdline": cmdline,
                     "environ": environ}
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
        # psutil sets only the requested attributes
        for proc in state.procs:
            proc.info = {key: proc.info[key] for key in attrs}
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


def _module_cmd():
    return ["/venv/bin/python", "-m", "rkllama.server.server", "--models", "/m"]


def _killed(env):
    env.worker_mod._kill_orphaned_workers()
    return [e[1] for e in env.events if e[0] == "kill"]


def _warnings_after_wait(events):
    # The "Killing orphaned" warnings before the wait are expected
    wait_idx = next(i for i, e in enumerate(events) if e[0] == "wait")
    return [e[1] for e in events[wait_idx + 1:] if e[0] == "warning"]


def test_only_orphans_are_killed_and_waited_for_with_the_bound(env):
    a = env.proc(101, 1, _orphan_cmd())
    b = env.proc(102, 1, _orphan_cmd())
    other = env.proc(103, 1, ["/usr/bin/python3", "something_else.py"], name="python3")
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
    reaped = [e[1] for e in env.events if e[0] == "info" and e[1].startswith("Reaped ")]
    assert reaped == ["Reaped 1 orphaned worker(s) from previous run"]


def test_no_orphan_no_wait_and_no_log(env):
    env.procs = [
        env.proc(103, 1, ["/usr/bin/python3", "something_else.py"], name="python3"),
        env.proc(104, 555, _orphan_cmd()),
        env.proc(105, 1, None, status=psutil.STATUS_ZOMBIE),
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
    assert not any("Could not kill" in str(e[1]) for e in env.events)
    assert _warnings_after_wait(env.events) == []


def test_an_orphan_that_may_not_be_killed_is_named_and_the_others_are_still_reaped(env):
    denied = env.proc(101, 1, _orphan_cmd(), kill_raises=psutil.AccessDenied(101))
    b = env.proc(102, 1, _orphan_cmd())
    env.procs = [denied, b]

    env.worker_mod._kill_orphaned_workers()

    [warning] = [e[1] for e in env.events if e[0] == "warning" and "denied" in e[1]]
    assert "101" in warning
    assert env.wait_calls[0][0] == [b]
    assert ("info", "Reaped 1 orphaned worker(s) from previous run") in env.events


@pytest.mark.parametrize("cmd", [_orphan_cmd(), _module_cmd()])
def test_the_name_and_not_the_command_line_tells_a_worker_from_a_server(env, cmd):
    env.procs = [
        env.proc(1, 0, ["/sbin/init"], name="systemd"),
        env.proc(101, 1, cmd, name="rkllama_server"),
        env.proc(102, 101, cmd),
        env.proc(103, 1, cmd),
        env.proc(104, 1, cmd, name=None),
    ]

    assert _killed(env) == [103]


@pytest.mark.parametrize("cmd", [_orphan_cmd(), _module_cmd()])
def test_nothing_is_killed_if_process_1_is_a_server(env, cmd):
    env.procs = [env.proc(1, 0, cmd, name="rkllama_server"), env.proc(7, 1, cmd)]

    assert _killed(env) == []


def _llama_server(env, pid, ppid, environ):
    return env.proc(pid, ppid, ["/opt/bin/llama-server", "--model", "m.gguf", "--port", "19999"],
                    name="llama-server", environ=environ)


def test_a_llama_server_is_killed_only_with_the_mark_and_without_a_parent(env):
    # The environment of a process of another user is None
    marked = _llama_server(env, 101, 1, {"PATH": "/bin", "LLAMA_SERVER_OF_RKLLAMA": "1"})
    env.procs = [
        marked,
        _llama_server(env, 102, 1, {"PATH": "/bin"}),
        _llama_server(env, 103, 1, None),
        _llama_server(env, 104, 555, {"LLAMA_SERVER_OF_RKLLAMA": "1"}),
        env.proc(105, 1, _orphan_cmd(), name="rkllama_server", environ={"LLAMA_SERVER_OF_RKLLAMA": "1"}),
    ]

    assert _killed(env) == [101]
    assert env.wait_calls == [([marked], env.worker_mod.ORPHAN_EXIT_WAIT_SECONDS)]


def test_no_llama_server_is_killed_if_process_1_is_a_server(env):
    env.procs = [
        env.proc(1, 0, _orphan_cmd(), name="rkllama_server"),
        _llama_server(env, 7, 1, {"LLAMA_SERVER_OF_RKLLAMA": "1"}),
    ]

    assert _killed(env) == []


def test_each_kind_of_process_gets_its_name(env, monkeypatch):
    """test_forked_worker_streams.py checks that each child function calls
    _reset_inherited_signal_handlers."""
    worker_mod = env.worker_mod
    names = []
    monkeypatch.setattr(worker_mod, "_set_process_name", names.append)
    monkeypatch.setattr(worker_mod, "atexit", types.SimpleNamespace(register=lambda function: None))
    monkeypatch.setattr(worker_mod.signal, "signal", lambda signum, handler: None)
    monkeypatch.setattr(worker_mod.WorkerManager, "start_models_monitor", lambda self: None)

    worker_mod.WorkerManager()
    assert names == ["rkllama_server"]

    monkeypatch.setattr(worker_mod, "parent_process", lambda: object())
    worker_mod._reset_inherited_signal_handlers()
    assert names == ["rkllama_server", "rkllama-worker"]


def _report_own_names(worker_mod, conn):
    names = []
    for name in (worker_mod.SERVER_PROCESS_NAME, worker_mod.WORKER_PROCESS_NAME):
        worker_mod._set_process_name(name)
        names.append(psutil.Process().name())
    conn.send(names)


@pytest.mark.skipif(sys.platform != "linux", reason="prctl exists only on Linux")
def test_psutil_reads_the_names_that_the_kernel_keeps():
    _install_fakes()
    ctx = multiprocessing.get_context("fork")
    reader, writer = ctx.Pipe(duplex=False)
    child = ctx.Process(target=_report_own_names, args=(_load_worker_module(), writer), daemon=True)
    child.start()
    try:
        assert reader.poll(20), "no answer of the child"
        assert reader.recv() == ["rkllama_server", "rkllama-worker"]
    finally:
        child.kill()
        child.join(10)
