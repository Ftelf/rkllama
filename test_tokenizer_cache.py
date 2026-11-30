"""
Off-device tests for the tokenizer cache (issue #67).

Every chat, generate and embed request used to reload the model's tokenizer
with AutoTokenizer.from_pretrained(): about 0.8 s on RK3588 with the GIL held,
so the whole server stalled meanwhile. The tokenizer now lives on the model's
Worker (WorkerManager.tokenizer): loaded once on the first request after each
load and dropped with the Worker on any unload.

The manager tests use the REAL worker.py with a WorkerManager built by its
real __init__ (fake-module harness of test_worker_pipe_guard.py). The end-to-end
test loads the REAL server_utils.py on top of it, so EndpointHandler.get_tokenizer
runs as on the board; only AutoTokenizer is a fake that counts its loads.
"""
import importlib.util
import signal
import sys
import threading
import types

import pytest

from test_tool_calls import SERVER_UTILS, _load_format_utils, _stub_module
from test_worker_pipe_guard import _install_fakes, _load_worker_module


@pytest.fixture
def env(monkeypatch):
    """Fresh fakes + the real worker module + a real WorkerManager, minus its host
    side effects (no orphan killing, no monitor thread). Empties the manager and
    restores signal handlers afterwards."""
    _install_fakes()
    worker_mod = _load_worker_module()
    saved = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}
    monkeypatch.setattr(worker_mod, "_kill_orphaned_workers", lambda: None)
    monkeypatch.setattr(worker_mod.WorkerManager, "start_models_monitor", lambda self, interval=60: None)
    monkeypatch.setattr(worker_mod, "get_model_size", lambda model_name: 0)
    manager = worker_mod.WorkerManager()
    yield types.SimpleNamespace(worker_mod=worker_mod, manager=manager)
    manager.workers.clear()
    for sig, handler in saved.items():
        signal.signal(sig, handler)


def _register(env, model_name="m"):
    """Register a Worker for model_name as a finished load does (no process)."""
    worker = env.worker_mod.Worker(model_name, 1)
    with env.manager._workers_cond:
        env.manager.workers[model_name] = worker
    return worker


class CountingLoad:
    """A load() callable that returns a new object on every call and counts them."""
    def __init__(self):
        self.calls = 0

    def __call__(self):
        self.calls += 1
        return object()


# --- WorkerManager.tokenizer --------------------------------------------------

def test_loaded_model_loads_its_tokenizer_once(env):
    _register(env)
    load = CountingLoad()

    first = env.manager.tokenizer("m", load)
    second = env.manager.tokenizer("m", load)

    assert load.calls == 1
    assert second is first


def test_new_worker_after_unload_loads_the_tokenizer_again(env):
    _register(env)
    load = CountingLoad()
    before = env.manager.tokenizer("m", load)

    with env.manager._workers_cond:
        del env.manager.workers["m"]   # any unload drops the Worker
    _register(env)                     # the model is loaded again
    after = env.manager.tokenizer("m", load)

    assert load.calls == 2
    assert after is not before


def test_model_without_worker_loads_uncached(env):
    load = CountingLoad()

    first = env.manager.tokenizer("m", load)
    second = env.manager.tokenizer("m", load)

    assert load.calls == 2
    assert second is not first
    assert "m" not in env.manager.workers


def test_failed_load_is_not_cached(env):
    worker = _register(env)
    calls = []

    def failing_then_working():
        calls.append(1)
        if len(calls) == 1:
            raise OSError("tokenizer.json unreadable")
        return "tokenizer"

    with pytest.raises(OSError):
        env.manager.tokenizer("m", failing_then_working)
    assert worker.tokenizer is None

    assert env.manager.tokenizer("m", failing_then_working) == "tokenizer"
    assert len(calls) == 2


def test_two_first_requests_load_once(env):
    """Thread 2 asks while thread 1 is inside the load. With the worker's lock it
    waits and gets thread 1's tokenizer; without it, it would start a second load.
    One-sided: it can only go red when the code loads twice."""
    _register(env)
    entered = threading.Event()
    second_entered = threading.Event()
    gate = threading.Event()
    loads = []

    def slow_load():
        loads.append(1)
        (second_entered if len(loads) > 1 else entered).set()
        assert gate.wait(5), "test gate never opened"
        return object()

    results = [None, None]

    def ask(i):
        results[i] = env.manager.tokenizer("m", slow_load)

    t1 = threading.Thread(target=ask, args=(0,))
    t1.start()
    assert entered.wait(5), "first load never started"
    t2 = threading.Thread(target=ask, args=(1,))
    t2.start()
    second_entered.wait(0.2)          # a second load, if the code allows one, starts here
    gate.set()
    t1.join(5)
    t2.join(5)

    assert len(loads) == 1
    assert results[0] is results[1] is not None


def test_load_runs_without_the_manager_lock(env):
    """The ~0.8 s load must not block loads, unloads or other models: the manager's
    _workers_cond is free while load() runs."""
    _register(env)
    lock_was_free = []

    def probe():
        # From another thread: _workers_cond wraps a reentrant lock, so the
        # loading thread itself could always re-acquire it
        got = env.manager._workers_cond.acquire(blocking=False)
        lock_was_free.append(got)
        if got:
            env.manager._workers_cond.release()

    def load():
        prober = threading.Thread(target=probe)
        prober.start()
        prober.join(5)
        return object()

    env.manager.tokenizer("m", load)

    assert lock_was_free == [True]


# --- end to end: EndpointHandler.get_tokenizer --------------------------------

def test_get_tokenizer_reuses_the_loaded_models_tokenizer(env, monkeypatch, tmp_path):
    """The REAL get_tokenizer on the REAL WorkerManager: two requests to a loaded
    model call AutoTokenizer.from_pretrained once, from the model's local tokenizer/."""
    (tmp_path / "m" / "tokenizer").mkdir(parents=True)

    loaded_from = []

    class FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(path, trust_remote_code=False):
            loaded_from.append(path)
            return object()

    _load_format_utils(monkeypatch, "rkllama.api.format_utils")
    _stub_module(monkeypatch, "transformers", AutoTokenizer=FakeAutoTokenizer)
    _stub_module(monkeypatch, "rkllama.api.variables", system="", global_status=-1,
                 worker_manager_rkllm=env.manager)
    spec = importlib.util.spec_from_file_location("rkllama.api.server_utils", str(SERVER_UTILS))
    server_utils = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "rkllama.api.server_utils", server_utils)
    spec.loader.exec_module(server_utils)
    monkeypatch.setattr(server_utils.rkllama.config, "get_path",
                        lambda key: str(tmp_path) if key == "models" else None)
    _register(env)

    first = server_utils.EndpointHandler.get_tokenizer("m")
    second = server_utils.EndpointHandler.get_tokenizer("m")

    assert loaded_from == [str(tmp_path / "m" / "tokenizer")]
    assert second is first
