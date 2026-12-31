"""A worker process that ends, hangs or answers during the load of its model. The fork start method gives
the child the fake runtime modules of this process."""
import logging
import multiprocessing
import os
import queue
import signal
import sys
import time
import types

import pytest

from test_dead_worker import _FakeProcess
from test_model_loading import _start_load, env  # noqa: F401 (fixture)
from test_unload_busy import _worker_logs
from test_worker_signals import _wait_until_single_threaded

FORK = multiprocessing.get_context("fork")
SPAWN = multiprocessing.get_context("spawn")
MODEL = "m"


@pytest.fixture
def load(env, monkeypatch, caplog):
    """Loads a model through the real WorkerManager. ``load.make_process`` makes the process of the
    worker, and ``load.processes`` has each one that was made."""
    caplog.set_level(logging.INFO, logger="rkllama.worker")
    real_get = env.worker_mod.rkllama.config.get
    state = types.SimpleNamespace(timeout=20, processes=[], make_process=None)
    monkeypatch.setattr(env.worker_mod.rkllama.config, "get",
                        lambda section, key, *a, **k: str(state.timeout) if key == "max_seconds_waiting_worker_response"
                        else real_get(section, key, *a, **k))
    monkeypatch.setattr(env.worker_mod, "get_model_size", lambda name: 1)
    monkeypatch.setattr(env.worker_mod, "is_rkllm_model", lambda name: True)
    monkeypatch.setattr(env.worker_mod, "is_gguf_model", lambda name: False)
    monkeypatch.setattr(env.manager, "is_memory_available_for_model", lambda size: True)
    monkeypatch.setattr(env.manager, "is_memory_available_for_rknn_model", lambda size: True)

    def process(target, args):
        state.processes.append(state.make_process(target, args))
        return state.processes[-1]

    monkeypatch.setattr(env.worker_mod, "Process", process)

    def call():
        started = time.monotonic()
        loaded = env.manager.add_worker(MODEL, "m.rkllm", "unused")
        return loaded, time.monotonic() - started

    state.call = call
    yield state
    for started in state.processes:
        if isinstance(started, multiprocessing.process.BaseProcess):
            started.kill()
            started.join(10)


def _forked(target, args):
    _wait_until_single_threaded()
    return FORK.Process(target=target, args=args)


def _abort_in_rkllm(env, monkeypatch):
    monkeypatch.setattr(env.FakeRKLLM, "__init__", lambda self, *args, **kwargs: os._exit(134))


def _abort_in_rknn(env, monkeypatch):
    class AbortingRKNNLite:
        def __init__(self, verbose=False):
            pass

        def load_rknn(self, path):
            os._exit(134)

    for name, attributes in {
        "rkllama.api.models": {},
        "rkllama.api.models.audio": {},
        "rknnlite": {},
        "rknnlite.api": {},
        "rknnlite.api.rknn_lite": {"RKNNLite": AbortingRKNNLite},
        "onnxruntime": {},
    }.items():
        module = types.ModuleType(name)
        vars(module).update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(env.worker_mod, "get_rknn_onnx_files_from_model", lambda model_dir: ["model.rknn"])
    monkeypatch.setattr(env.worker_mod, "is_rkllm_model", lambda name: False)


def _reasons(caplog, loaded=False):
    """The ERROR lines of a load without the last one, which only a failed load has."""
    errors = _worker_logs(caplog, logging.ERROR)
    if not loaded:
        assert errors.pop().startswith(f"Could not load model {MODEL}: ")
    return errors


@pytest.mark.parametrize("abort", [_abort_in_rkllm, _abort_in_rknn], ids=["rkllm", "rknn"])
def test_a_worker_that_dies_during_the_load_fails_the_load_at_once(env, load, monkeypatch, caplog, abort):
    abort(env, monkeypatch)
    load.make_process = _forked

    loaded, seconds = load.call()

    assert loaded is False
    assert seconds < 2
    assert _reasons(caplog) == [f"The worker process of the model {MODEL} exited (exitcode=134) during the load."]
    assert env.manager.workers == {}


class _FakeLoad(_FakeProcess):
    def start(self):
        pass

    def terminate(self):
        pass


def test_a_dead_worker_whose_sentinel_is_not_ready_fails_the_load_at_once(load, caplog):
    """A process that another thread forks during the start of the worker can hold the sentinel open."""
    load.make_process = lambda target, args: _FakeLoad(alive=False, exitcode=134)

    loaded, seconds = load.call()

    assert loaded is False
    assert seconds < 2
    [error] = _reasons(caplog)
    assert "exitcode=134" in error


def _close_files_and_run_on(seconds):
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    os.closerange(3, 256)
    time.sleep(seconds)
    os._exit(134)


def test_the_log_has_the_exit_code_of_a_worker_that_needs_time_to_exit(load, caplog):
    """The sentinel of a killed worker can be ready while is_alive() is still true."""
    load.make_process = lambda target, args: _forked(_close_files_and_run_on, (0.7,))

    loaded, _ = load.call()

    assert loaded is False
    assert load.processes[0].exitcode == 134
    [error] = _reasons(caplog)
    assert "exitcode=134" in error


def test_a_worker_that_closed_its_files_and_runs_on_is_not_logged_as_exited(env, load, monkeypatch, caplog):
    monkeypatch.setattr(env.worker_mod, "ORPHAN_EXIT_WAIT_SECONDS", 0.2)
    load.make_process = lambda target, args: _forked(_close_files_and_run_on, (60,))

    loaded, _ = load.call()

    assert loaded is False
    process = load.processes[0]
    assert _reasons(caplog) == [
        f"The worker process of the model {MODEL} (pid {process.pid}) closed its files during the load but is still running after 0.2 s."]
    assert process.exitcode == -signal.SIGTERM


def test_a_load_that_waits_behind_a_dead_one_starts_directly_after_it(env, load):
    def make_process(target, args):
        if args[0] == "a":
            return SPAWN.Process(target=time.sleep, args=(60,))
        return types.SimpleNamespace(start=lambda: args[2].put(env.worker_mod.WORKER_TASK_FINISHED),
                                     is_alive=lambda: True)

    load.make_process = make_process
    load_a, outcome_a = _start_load(env, "a")
    deadline = time.monotonic() + 10
    while not (load.processes and load.processes[0].is_alive()):
        assert time.monotonic() < deadline, "the load of a never started"
        time.sleep(0.01)
    load_b, outcome_b = _start_load(env, "b")
    load_b.join(0.3)
    assert load_b.is_alive() and len(load.processes) == 1, "the load of b did not wait for the load of a"

    killed = time.monotonic()
    load.processes[0].kill()
    load_a.join(10)
    load_b.join(10)

    assert time.monotonic() - killed < 2
    assert (outcome_a, outcome_b) == ({"result": False}, {"result": True})
    assert set(env.manager.workers) == {"b"}


@pytest.mark.parametrize("result, expected", [("WORKER_TASK_FINISHED", True), ("WORKER_TASK_ERROR", False)])
def test_a_worker_that_sent_its_result_and_ended_is_judged_by_the_result(env, load, caplog, result, expected):
    class EndedBeforeTheFirstRead(FORK.Process):
        def start(self):
            super().start()
            self.join(10)
            assert self.exitcode == 0

    def make_process(target, args):
        _wait_until_single_threaded()
        return EndedBeforeTheFirstRead(target=args[2].put, args=(getattr(env.worker_mod, result),))

    load.make_process = make_process

    loaded, _ = load.call()

    assert loaded is expected
    assert _reasons(caplog, loaded) == []


def test_a_result_that_comes_between_the_read_and_the_exit_counts(env, load, caplog):
    process = _FakeLoad(alive=True)

    class EmptyUntilTheExit:
        def get(self, timeout):
            if process.alive:
                process.alive, process.exitcode = False, 0
                raise queue.Empty
            return env.worker_mod.WORKER_TASK_FINISHED

    worker = env.worker_mod.Worker(MODEL, 1)
    worker.process = process

    assert worker._wait_for_load_result(EmptyUntilTheExit()) == env.worker_mod.WORKER_TASK_FINISHED
    assert _worker_logs(caplog, logging.ERROR) == []


def _hang(ready, handler):
    signal.signal(signal.SIGTERM, handler)
    ready.set()
    time.sleep(60)


@pytest.mark.parametrize("handler, exitcode", [(signal.SIG_DFL, -signal.SIGTERM), (signal.SIG_IGN, -signal.SIGKILL)],
                         ids=["ends on SIGTERM", "ignores SIGTERM"])
def test_a_load_without_a_result_in_time_logs_the_timeout_and_leaves_no_process(env, load, monkeypatch, caplog,
                                                                              handler, exitcode):
    monkeypatch.setattr(env.worker_mod, "DEAD_WORKER_EXIT_WAIT_SECONDS", 1)
    load.timeout = 1
    ready = FORK.Event()

    class HangingLoad(FORK.Process):
        def start(self):
            super().start()
            assert ready.wait(10)

    def make_process(target, args):
        _wait_until_single_threaded()
        return HangingLoad(target=_hang, args=(ready, handler))

    load.make_process = make_process

    loaded, seconds = load.call()

    assert loaded is False
    assert seconds >= 1
    assert _reasons(caplog) == [f"No response received creating the Worker of the model {MODEL} in 1 seconds."]
    assert load.processes[0].exitcode == exitcode


def test_a_process_that_survives_the_kill_after_a_failed_load_is_reported(env, load, monkeypatch, caplog):
    monkeypatch.setattr(env.worker_mod, "DEAD_WORKER_EXIT_WAIT_SECONDS", 0)
    monkeypatch.setattr(env.worker_mod, "KILL_EXIT_WAIT_SECONDS", 0)
    load.timeout = 0

    load.make_process = lambda target, args: _FakeLoad(alive=True)

    loaded, _ = load.call()

    assert loaded is False
    assert load.processes[0].killed
    [_, error] = _reasons(caplog)
    assert MODEL in error and "pid 4242" in error and "still alive" in error
