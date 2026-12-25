"""create_worker_process passes the domain as a positional argument, and base_domain_id of
run_rkllm_worker has the default 0. If the domain is missing or a new optional parameter comes before
base_domain_id, the model can load into domain 0 of the RKNN models without an error."""
import importlib.util
import inspect
import queue
import sys
import types

from test_worker_pipe_guard import SRC, _install_fakes, _load_worker_module


def _real_rkllm_signature(monkeypatch):
    try:
        import numpy  # noqa: F401  (only the signature is read)
    except ImportError:
        monkeypatch.setitem(sys.modules, "numpy", types.ModuleType("numpy"))
    spec = importlib.util.spec_from_file_location("rkllama.api.rkllm_real", str(SRC / "rkllama" / "api" / "rkllm.py"))
    rkllm_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rkllm_mod)
    return inspect.signature(rkllm_mod.RKLLM.__init__)


def test_worker_domain_reaches_rkllm_as_base_domain_id(monkeypatch):
    _install_fakes()
    worker_mod = _load_worker_module()
    monkeypatch.setattr(worker_mod, "is_rkllm_model", lambda name: True)
    monkeypatch.setattr(worker_mod, "is_gguf_model", lambda name: False)
    monkeypatch.setattr(worker_mod, "get_model_size", lambda name: 1)

    started = []

    class FakeProcess:
        """No real process, because a spawned child (the default on macOS) does not see the fake
        modules."""
        def __init__(self, target, args=(), kwargs=None):
            self.target, self.args, self.kwargs = target, args, kwargs or {}

        def start(self):
            started.append(self)
            self.args[2].put(worker_mod.WORKER_TASK_FINISHED)

        def is_alive(self):
            return True

    monkeypatch.setattr(worker_mod, "Process", FakeProcess)

    worker = worker_mod.Worker("fake-model", 1)
    assert worker.create_worker_process([3], "model.rkllm", "model-dir", options={})
    assert len(started) == 1, "no worker process was started"
    process = started[0]
    assert process.target is worker_mod.run_rkllm_worker

    target_args = inspect.signature(process.target).bind(*process.args, **process.kwargs).arguments
    assert target_args.get("base_domain_id") == 3

    rkllm_signature = _real_rkllm_signature(monkeypatch)
    rkllm_calls, bind_errors = [], []

    class RecordingRKLLM:
        """Checks the call against the signature of the real RKLLM.__init__. The error at the end lets
        run_rkllm_worker return. It catches each exception of the load, so a wrong call is recorded
        here."""
        def __init__(self, *args, **kwargs):
            try:
                rkllm_calls.append(rkllm_signature.bind(self, *args, **kwargs).arguments)
            except TypeError as e:
                bind_errors.append(str(e))
            raise RuntimeError("fake load stops the worker")

    monkeypatch.setattr(sys.modules["rkllama.api.rkllm"], "RKLLM", RecordingRKLLM)

    args = list(process.args)
    result_queue = queue.Queue()
    args[2] = result_queue
    process.target(*args, **process.kwargs)

    assert result_queue.get_nowait() == worker_mod.WORKER_TASK_ERROR
    assert not bind_errors, f"run_rkllm_worker calls RKLLM with arguments its signature rejects: {bind_errors}"
    assert len(rkllm_calls) == 1
    assert rkllm_calls[0].get("base_domain_id") == 3
