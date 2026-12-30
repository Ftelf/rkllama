"""An import of the package rkllama.api loads librkllmrt.so (classes.py), a library for AArch64 Linux,
and fails on other machines. So the helpers here load the modules by path into a bare package, with
fakes for callback.py and rkllm.py. Other test files use the same helpers."""
import importlib.util
import logging
import multiprocessing
import queue
import sys
import threading
import time
import types
from pathlib import Path

REPO = Path(__file__).resolve().parent
SRC = REPO / "src"
sys.path.insert(0, str(SRC))

WORKER_TIMEOUT = 10


def _install_fakes():
    import ctypes

    import rkllama.config  # noqa: F401  (real, pure-python, safe to import)

    api_pkg = types.ModuleType("rkllama.api")
    api_pkg.__path__ = [str(SRC / "rkllama" / "api")]
    sys.modules["rkllama.api"] = api_pkg

    # The real classes.py, for its ctypes types. Only its load of librkllmrt.so is replaced
    real_cdll = ctypes.CDLL
    ctypes.CDLL = lambda *a, **k: types.SimpleNamespace()
    try:
        classes_spec = importlib.util.spec_from_file_location(
            "rkllama.api.classes", str(SRC / "rkllama" / "api" / "classes.py")
        )
        classes_mod = importlib.util.module_from_spec(classes_spec)
        sys.modules["rkllama.api.classes"] = classes_mod
        classes_spec.loader.exec_module(classes_mod)
    finally:
        ctypes.CDLL = real_cdll

    callback_mod = types.ModuleType("rkllama.api.callback")
    callback_mod.callback_impl = lambda *a, **k: None
    callback_mod.global_text = []
    callback_mod.last_embeddings = []
    callback_mod.global_metrics = []
    callback_mod.character_open = False
    callback_mod.utf8_decoder = types.SimpleNamespace(reset=lambda: None)
    sys.modules["rkllama.api.callback"] = callback_mod

    class FakeRKLLM:
        """run() fills global_metrics, as callback_impl does at RKLLM_RUN_FINISH. The worker reports a
        run without metrics as failed."""

        runs_started = 0
        run_duration = 0.2

        def __init__(self, callback, model_path, model_dir, options, base_domain_id):
            pass

        def run(self, inference_mode, model_input_type, model_input, options):
            self.runs_started += 1
            time.sleep(self.run_duration)
            metrics = callback_mod.global_metrics
            metrics.clear()
            metrics.extend([10, 5, 100, 50])  # prefill and generated tokens, prefill and generate ms

        def abort(self):
            pass

        def clear_cache(self):
            pass

        def release(self):
            pass

    rkllm_mod = types.ModuleType("rkllama.api.rkllm")
    rkllm_mod.RKLLM = FakeRKLLM
    sys.modules["rkllama.api.rkllm"] = rkllm_mod

    model_utils_spec = importlib.util.spec_from_file_location(
        "rkllama.api.model_utils", str(SRC / "rkllama" / "api" / "model_utils.py")
    )
    model_utils_mod = importlib.util.module_from_spec(model_utils_spec)
    sys.modules["rkllama.api.model_utils"] = model_utils_mod
    model_utils_spec.loader.exec_module(model_utils_mod)

    return FakeRKLLM


def _load_worker_module():
    spec = importlib.util.spec_from_file_location(
        "rkllama.api.worker", str(SRC / "rkllama" / "api" / "worker.py")
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["rkllama.api.worker"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_positive_control_dead_peer_send_raises():
    parent, child = multiprocessing.Pipe()
    parent.close()
    try:
        child.send("x")
    except BrokenPipeError:
        pass
    else:
        raise AssertionError(
            "positive control failed: send on a peer-closed Pipe did not raise "
            "BrokenPipeError in this environment, so the crash test below cannot "
            "be trusted until this is understood"
        )
    finally:
        child.close()


def _run_worker(worker_mod, *tasks):
    """Runs the tasks and then an unload in the worker loop. Fails if the loop does not end at the unload."""
    task_queue = queue.Queue()
    for task in (*tasks, (None, worker_mod.WORKER_TASK_UNLOAD_MODEL, None, None, None, None)):
        task_queue.put(task)
    # daemon: a worker that hangs does not block the end of pytest
    worker = threading.Thread(
        target=worker_mod.run_rkllm_worker, args=("fake-model", task_queue, queue.Queue()),
        kwargs={"model_path": "unused", "model_dir": "unused"}, daemon=True)
    worker.start()
    worker.join(WORKER_TIMEOUT)
    assert not worker.is_alive(), f"the worker still runs {WORKER_TIMEOUT} s after its start"
    assert task_queue.empty(), "the worker ended before the unload task"


def test_worker_survives_timed_out_peer(monkeypatch, caplog):
    """The reader times out, sends the abort and closes its end, as ChatEndpointHandler.handle_complete
    does. The worker stops the run and then sends its result to the closed pipe."""
    FakeRKLLM = _install_fakes()
    worker_mod = _load_worker_module()
    parent_conn, child_conn = multiprocessing.Pipe()
    aborted = threading.Event()

    def run(self, *args):
        parent_conn.send(worker_mod.WORKER_TASK_ABORT_REQUEST)
        parent_conn.close()
        aborted.wait(WORKER_TIMEOUT / 2)

    monkeypatch.setattr(FakeRKLLM, "run", run)
    monkeypatch.setattr(FakeRKLLM, "abort", lambda self: aborted.set())

    _run_worker(worker_mod, (child_conn, worker_mod.WORKER_TASK_INFERENCE, "text", "text", "hello", {}))

    assert aborted.is_set(), "the worker did not abort the run"
    problems = [(r.levelname, r.getMessage()) for r in caplog.records
                if r.name == "rkllama.worker" and r.levelno >= logging.WARNING]
    assert len(problems) == 1, problems
    assert problems[0][0] == "WARNING" and problems[0][1].startswith("Could not deliver inference result"), problems


def test_worker_still_delivers_result_on_the_happy_path():
    FakeRKLLM = _install_fakes()
    worker_mod = _load_worker_module()
    FakeRKLLM.run_duration = 0.05
    parent_conn, child_conn = multiprocessing.Pipe()

    _run_worker(worker_mod, (child_conn, worker_mod.WORKER_TASK_INFERENCE, "text", "text", "hello", {}))

    assert parent_conn.poll(0), "client never received the finished signal"
    finished = parent_conn.recv()
    assert isinstance(finished, tuple) and finished[0] == worker_mod.WORKER_TASK_FINISHED, finished
    parent_conn.close()
