"""Only a forked child inherits the SIGTERM handler of the server, so the test asks for the fork start
method, which macOS does not use by default."""
import atexit
import gc
import multiprocessing
import queue
import signal
import sys
import threading
import time
import types
from multiprocessing import resource_sharer

import pytest

from test_worker_pipe_guard import _install_fakes, _load_worker_module


def _fresh_worker_module():
    FakeRKLLM = _install_fakes()
    return FakeRKLLM, _load_worker_module()


@pytest.fixture
def env(monkeypatch):
    """A WorkerManager from the real __init__, which sets the SIGTERM handler, without the kill of
    orphans and the monitor thread. Its atexit handler is removed at the end, because it kills
    all child processes of pytest."""
    FakeRKLLM, worker_mod = _fresh_worker_module()
    saved = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}
    monkeypatch.setattr(worker_mod, "_kill_orphaned_workers", lambda: None)
    monkeypatch.setattr(worker_mod.WorkerManager, "start_models_monitor", lambda self, interval=60: None)
    manager = worker_mod.WorkerManager()
    yield types.SimpleNamespace(FakeRKLLM=FakeRKLLM, worker_mod=worker_mod, manager=manager)
    atexit.unregister(manager.stop_all)
    for sig, handler in saved.items():
        signal.signal(sig, handler)



def _slow_rkllm_child(env, monkeypatch, ctx, loading):
    def slow_load(self, *args, **kwargs):
        loading.set()
        time.sleep(30)

    monkeypatch.setattr(env.FakeRKLLM, "__init__", slow_load)
    return env.worker_mod.run_rkllm_worker, (
        "failing-model", ctx.Queue(), ctx.Queue(), "unused", "unused")


def _slow_rknn_child(env, monkeypatch, ctx, loading):
    class SlowRKNNLite:
        def __init__(self, verbose=False):
            pass

        def load_rknn(self, path):
            loading.set()
            time.sleep(30)

        def init_runtime(self):
            pass

    rknn_lite = types.ModuleType("rknnlite.api.rknn_lite")
    rknn_lite.RKNNLite = SlowRKNNLite
    for name, module in {
        # The real audio models need torch
        "rkllama.api.models": types.ModuleType("rkllama.api.models"),
        "rkllama.api.models.audio": types.ModuleType("rkllama.api.models.audio"),
        "rknnlite": types.ModuleType("rknnlite"),
        "rknnlite.api": types.ModuleType("rknnlite.api"),
        "rknnlite.api.rknn_lite": rknn_lite,
        "onnxruntime": types.ModuleType("onnxruntime"),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(env.worker_mod, "get_rknn_onnx_files_from_model", lambda model_dir: ["model.rknn"])
    return env.worker_mod.run_rknn_worker, ("failing-rknn-model", ctx.Queue(), ctx.Queue(), "unused")


def _slow_image_child(env, monkeypatch, ctx, loading):
    def slow_generate(*args):
        loading.set()
        time.sleep(30)

    image_generator = types.ModuleType("rkllama.api.image_generator")
    image_generator.generate_image = slow_generate
    monkeypatch.setitem(sys.modules, "rkllama.api.image_generator", image_generator)
    _, child_conn = ctx.Pipe()
    return env.worker_mod.run_image_generator, (("sd-model", "a cat", "512x512", 1, 1, 7.5), child_conn)


def _wait_until_single_threaded():
    """A fork while another thread is alive can deadlock the child. A connection that an earlier test
    put on a queue leaves the resource sharer thread, and the feeder thread of a queue ends only after
    the queue is garbage collected."""
    gc.collect()
    resource_sharer.stop(timeout=5)
    deadline = time.monotonic() + 5
    while others := [t.name for t in threading.enumerate() if t is not threading.main_thread()]:
        assert time.monotonic() < deadline, f"threads of earlier tests are still alive: {others}"
        time.sleep(0.01)


@pytest.mark.parametrize("make_child", [_slow_rkllm_child, _slow_rknn_child, _slow_image_child],
                         ids=["rkllm-worker", "rknn-worker", "image-generator"])
def test_terminated_child_does_not_unload_other_models(env, monkeypatch, make_child):
    ctx = multiprocessing.get_context("fork")

    # The child gets a copy of the workers dict, but it shares this queue with the parent
    other_queue = ctx.Queue()
    env.manager.workers["other-model"] = types.SimpleNamespace(process=None, task_queue=other_queue)

    loading = ctx.Event()
    target, args = make_child(env, monkeypatch, ctx, loading)
    child = ctx.Process(target=target, args=args)
    _wait_until_single_threaded()
    child.start()
    assert loading.wait(10), "child never reached its slow load"
    child.terminate()
    child.join(10)

    assert child.exitcode == -signal.SIGTERM, (
        f"child exit code {child.exitcode}: it ran a SIGTERM handler instead of dying on the signal"
    )
    try:
        leaked = other_queue.get(timeout=1)
    except queue.Empty:
        leaked = None
    assert leaked is None, f"terminated child sent {leaked!r} to another model's worker"
