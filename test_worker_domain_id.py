"""
Off-device guard for issue #153: the NPU domain a worker is created for reaches
RKLLM.__init__ as base_domain_id.

The domain travels positionally through Worker.create_worker_process (Process
args) and run_rkllm_worker (the RKLLM call). Removing a parameter from one of
these signatures without the matching argument shifts the domain into
prompt_cache_path; RKLLM then silently loads on its default domain 1, which can
collide with another loaded model's domain.

Uses the fake-module harness from test_worker_pipe_guard.py (no NPU, no ctypes
runtime). The RKLLM call is bound against the signature of the REAL rkllm.py.
"""
import importlib.util
import inspect
import multiprocessing
import sys
import types

from test_worker_pipe_guard import SRC, _install_fakes, _load_worker_module


def _real_rkllm_signature(monkeypatch):
    try:
        import numpy  # noqa: F401  (rkllm.py imports it; only the signature is read)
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
        """Stands in for the worker process (macOS spawns, and a spawned child
        would not see the fake modules): records the target and its arguments
        and reports a successful model load."""
        def __init__(self, target, args=(), kwargs=None):
            self.target, self.args, self.kwargs = target, args, kwargs or {}

        def start(self):
            started.append(self)
            self.args[2].put(worker_mod.WORKER_TASK_FINISHED)

    monkeypatch.setattr(worker_mod, "Process", FakeProcess)

    worker = worker_mod.Worker("fake-model", 1)
    assert worker.create_worker_process([3], "model.rkllm", "model-dir", options={})
    assert len(started) == 1, "no worker process was started"
    process = started[0]
    assert process.target is worker_mod.run_rkllm_worker

    target_args = inspect.signature(process.target).bind(*process.args, **process.kwargs).arguments
    assert target_args.get("base_domain_id") == 3

    rkllm_signature = _real_rkllm_signature(monkeypatch)
    rkllm_calls = []

    class RecordingRKLLM:
        """Binds the call against the real RKLLM.__init__ signature, then fails
        the load so run_rkllm_worker returns instead of waiting for tasks."""
        def __init__(self, *args, **kwargs):
            rkllm_calls.append(rkllm_signature.bind(self, *args, **kwargs).arguments)
            raise RuntimeError("fake load stops the worker")

    monkeypatch.setattr(sys.modules["rkllama.api.rkllm"], "RKLLM", RecordingRKLLM)

    args = list(process.args)
    result_queue = multiprocessing.Queue()
    args[2] = result_queue
    process.target(*args, **process.kwargs)

    assert result_queue.get(timeout=2) == worker_mod.WORKER_TASK_ERROR
    assert len(rkllm_calls) == 1
    assert rkllm_calls[0].get("base_domain_id") == 3
