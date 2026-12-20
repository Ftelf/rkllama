"""
Off-device tests for the single WorkerManager (issue #177).

The server builds exactly one WorkerManager, at startup (server.py), after logging is set up.
Before issue #177, importing rkllama.api.variables built a second one at import time: its
constructor ran twice (orphan reap, signal handlers, atexit, models monitor), and the orphan-kill
log lines of the first instance were written before logging was configured.

- the REAL variables.py, loaded by file path with a counting fake rkllama.api.worker: no
  construction at import, worker_manager_rkllm is None;
- the REAL server.py through test_gguf_proxy_busy._load_server with a counting factory:
  exactly one construction, stored in variables.worker_manager_rkllm;
- the REAL callback.py, loaded by file path with rkllama.api.variables blocked: it loads, so
  callback.py no longer depends on variables and the cycle callback -> variables -> worker ->
  callback is gone. (rkllama/api/__init__.py still star-imports variables when the package loads,
  but variables.py imports nothing now.)

Every stub is a monkeypatch item, so sys.modules is restored after each test. No fork, no threads.
"""
import importlib.util
import sys
import types

import test_gguf_proxy_busy
from test_gguf_proxy_busy import FakeManager, _load_server
from test_worker_pipe_guard import SRC

API = SRC / "rkllama" / "api"


def _stub_api_package(monkeypatch):
    api_pkg = types.ModuleType("rkllama.api")
    api_pkg.__path__ = []
    monkeypatch.setitem(sys.modules, "rkllama.api", api_pkg)
    return api_pkg


def _load_by_path(monkeypatch, name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, mod)
    spec.loader.exec_module(mod)
    return mod


def test_importing_variables_builds_no_worker_manager(monkeypatch):
    built = []

    class CountingWorkerManager:
        def __init__(self):
            built.append(self)

    api_pkg = _stub_api_package(monkeypatch)
    worker = types.ModuleType("rkllama.api.worker")
    worker.WorkerManager = CountingWorkerManager
    monkeypatch.setitem(sys.modules, "rkllama.api.worker", worker)
    api_pkg.worker = worker

    variables = _load_by_path(monkeypatch, "rkllama.api.variables", API / "variables.py")

    assert built == []
    assert variables.worker_manager_rkllm is None


def test_server_startup_builds_exactly_one_worker_manager(monkeypatch, tmp_path):
    manager = FakeManager()
    built = []

    def counting_factory():
        built.append(manager)
        return manager

    real_stub_module = test_gguf_proxy_busy._stub_module

    def stub_module(mp, name, **attrs):
        # _load_server's worker stub hands out ``manager`` without counting; count the calls instead
        if name == "rkllama.api.worker":
            attrs["WorkerManager"] = counting_factory
        return real_stub_module(mp, name, **attrs)

    monkeypatch.setattr(test_gguf_proxy_busy, "_stub_module", stub_module)

    _load_server(monkeypatch, tmp_path, manager)

    assert built == [manager]
    assert sys.modules["rkllama.api.variables"].worker_manager_rkllm is manager


def test_callback_loads_without_variables(monkeypatch):
    _stub_api_package(monkeypatch)
    monkeypatch.setitem(sys.modules, "rkllama.api.classes", types.ModuleType("rkllama.api.classes"))
    # numpy is only used for embeddings inside callback_impl; a stand-in keeps the real one out of sys.modules
    monkeypatch.setitem(sys.modules, "numpy", types.ModuleType("numpy"))
    # A None entry makes any import of the module raise ImportError
    monkeypatch.setitem(sys.modules, "rkllama.api.variables", None)

    callback = _load_by_path(monkeypatch, "rkllama.api.callback", API / "callback.py")

    assert callable(callback.callback_impl)
    assert sys.modules["rkllama.api.variables"] is None
