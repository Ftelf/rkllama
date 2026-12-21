"""
Off-device guard for issue #153: the NPU domain a worker is created for reaches
RKLLM.__init__ as base_domain_id.

Worker.create_worker_process passes the domain positionally in the Process
args to run_rkllm_worker, which passes it to RKLLM by keyword. If an argument
is dropped from the Process args (or a parameter is added before
base_domain_id) while the signature stays, the domain shifts into an earlier
parameter such as options; base_domain_id then takes run_rkllm_worker's default 0 and
the model silently loads on a domain another model may hold. The RKLLM half
guards the keyword hand-off against the real signature.

Uses the fake-module harness from test_worker_pipe_guard.py (no NPU, no ctypes
runtime). The RKLLM call is bound against the signature of the REAL rkllm.py.
"""
import importlib.util
import inspect
import queue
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
    rkllm_calls, bind_errors = [], []

    class RecordingRKLLM:
        """Binds the call against the real RKLLM.__init__ signature, then fails
        the load so run_rkllm_worker returns instead of waiting for tasks. A bind
        error is recorded too: run_rkllm_worker swallows it with the load error."""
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

    # The fake load failed, so the worker reported the error and returned
    assert result_queue.get_nowait() == worker_mod.WORKER_TASK_ERROR
    assert not bind_errors, f"run_rkllm_worker calls RKLLM with arguments its signature rejects: {bind_errors}"
    assert len(rkllm_calls) == 1
    assert rkllm_calls[0].get("base_domain_id") == 3
