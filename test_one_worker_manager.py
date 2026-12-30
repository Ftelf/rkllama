"""The constructor of WorkerManager acts on the whole process: it kills orphaned workers, sets signal
handlers and starts the monitor thread. A second WorkerManager does all that again without an error."""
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
        # The WorkerManager stub of _load_server does not count its calls
        if name == "rkllama.api.worker":
            attrs["WorkerManager"] = counting_factory
        return real_stub_module(mp, name, **attrs)

    monkeypatch.setattr(test_gguf_proxy_busy, "_stub_module", stub_module)

    try:
        _load_server(monkeypatch, tmp_path, manager)
    finally:
        assert built == [manager]
    assert sys.modules["rkllama.api.variables"].worker_manager_rkllm is manager


def test_callback_loads_without_variables(monkeypatch):
    _stub_api_package(monkeypatch)
    monkeypatch.setitem(sys.modules, "rkllama.api.classes", types.ModuleType("rkllama.api.classes"))
    # callback.py uses numpy only inside callback_impl, which this test does not call
    monkeypatch.setitem(sys.modules, "numpy", types.ModuleType("numpy"))
    # With None in sys.modules, an import of the module raises ImportError
    monkeypatch.setitem(sys.modules, "rkllama.api.variables", None)

    callback = _load_by_path(monkeypatch, "rkllama.api.callback", API / "callback.py")

    assert callable(callback.callback_impl)
    assert sys.modules["rkllama.api.variables"] is None
