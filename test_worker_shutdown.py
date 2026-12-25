"""The model folders do not exist in these tests: a user can remove the folder of a loaded model, and
the unload must still find the right way to stop its process."""
import logging
import multiprocessing
import subprocess
import sys
from datetime import datetime, timedelta

import pytest

from test_model_loading import env, _ListQueue, _loaded
from test_unload_busy import _FakeProcess, _worker_logs
from test_worker_signals import _wait_until_single_threaded


@pytest.fixture
def llama_server():
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    yield process
    process.kill()
    process.wait(timeout=10)


@pytest.fixture
def models_dir(env, monkeypatch, tmp_path):
    monkeypatch.setattr(env.worker_mod.rkllama.config, "get_path", lambda key, *args: str(tmp_path))


def _load(env, name, process, domain=1, queue=None):
    _loaded(env, name, domain, 5)
    worker = env.manager.workers[name]
    worker.process = process
    if queue is not None:
        worker.task_queue = queue
    return worker


def _expire(env):
    for worker in env.manager.workers.values():
        worker.worker_model_info.expires_at = datetime.now() - timedelta(minutes=1)
    env.manager.unload_expired_models()


@pytest.mark.parametrize("unload", [_expire, lambda env: env.manager.unload_when_idle("m")],
                         ids=["idle expiry", "unload route"])
def test_a_llama_server_without_its_model_folder_is_killed_at_once(env, models_dir, llama_server, monkeypatch, caplog, unload):
    caplog.set_level(logging.INFO, logger="rkllama.worker")
    waits = []
    real_wait = llama_server.wait
    monkeypatch.setattr(llama_server, "wait", lambda timeout=None: waits.append(timeout) or real_wait(timeout))
    worker = _load(env, "m", llama_server)

    unload(env)

    assert llama_server.returncode == -9
    assert waits == [5], "only the wait after the kill"
    assert worker.task_queue.items == []
    assert env.manager.workers == {}
    assert "Worker m stopped." in _worker_logs(caplog, logging.INFO)
    assert _worker_logs(caplog, logging.WARNING) == [] and _worker_logs(caplog, logging.ERROR) == []


def test_an_rkllm_worker_without_its_model_folder_releases_the_model_and_ends(env, models_dir, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="rkllama.worker")
    ctx = multiprocessing.get_context("fork")   # the child needs the fake runtime of this process
    released = ctx.Event()
    monkeypatch.setattr(env.FakeRKLLM, "release", lambda self: released.set())
    tasks, results = ctx.Queue(), ctx.Queue()
    process = ctx.Process(target=env.worker_mod.run_rkllm_worker, args=("m", tasks, results, "unused", "unused", {}, 1))
    _wait_until_single_threaded()
    process.start()
    try:
        assert results.get(timeout=20) == env.worker_mod.WORKER_TASK_FINISHED
        _load(env, "m", process, queue=tasks)

        env.manager.unload_when_idle("m")

        assert process.exitcode == 0
        assert released.is_set()
        assert "Worker m stopped." in _worker_logs(caplog, logging.INFO)
        assert _worker_logs(caplog, logging.WARNING) == [] and _worker_logs(caplog, logging.ERROR) == []
    finally:
        process.kill()
        process.join(10)


def test_an_rknn_worker_gets_the_short_unload_task_and_time_to_end(env, models_dir, monkeypatch):
    process = _FakeProcess()

    def create_worker_process(worker, *args):
        worker.process, worker.task_queue = process, _ListQueue()
        return True

    monkeypatch.setattr(env.worker_mod.Worker, "create_worker_process", create_worker_process)
    monkeypatch.setattr(env.worker_mod, "get_model_size", lambda name: 1)
    monkeypatch.setattr(env.manager, "is_memory_available_for_model", lambda size: True)
    assert env.manager.add_worker("m", None, "unused")
    worker = env.manager.workers["m"]

    env.manager.stop_worker("m", timeout=7)

    assert worker.task_queue.items == [(None, env.worker_mod.WORKER_TASK_UNLOAD_MODEL, None)]
    assert process.joins[0] == 7


@pytest.mark.parametrize("step", ["put", "join"])
def test_an_error_before_the_kill_does_not_prevent_it(env, models_dir, monkeypatch, caplog, step):
    caplog.set_level(logging.INFO, logger="rkllama.worker")
    process = _FakeProcess()
    worker = _load(env, "m", process)
    closed = []
    monkeypatch.setattr(worker.task_queue, "close", lambda: closed.append(True), raising=False)

    def fail(*args, **kwargs):
        raise OSError("broken step")

    if step == "put":
        monkeypatch.setattr(worker.task_queue, "put", fail)
    else:
        real_join = process.join
        monkeypatch.setattr(process, "join", lambda timeout=None: real_join(timeout) if process.kills else fail())

    env.manager.stop_worker("m", timeout=0)

    assert process.kills == 1
    assert closed == [True]
    problems = _worker_logs(caplog, logging.WARNING) + _worker_logs(caplog, logging.ERROR)
    assert len(problems) == 1 and "broken step" in problems[0]


def test_a_failed_unload_does_not_stop_the_expiry_of_the_other_models(env, models_dir, monkeypatch, caplog):
    stopped = []

    def shut_down(model_name, worker, timeout, reason):
        stopped.append(model_name)
        if model_name == "a":
            raise RuntimeError("shutdown failed")

    monkeypatch.setattr(env.manager, "_shut_down_worker", shut_down)
    _load(env, "a", None, domain=1)
    _load(env, "b", None, domain=2)

    _expire(env)

    assert stopped == ["a", "b"]
    assert env.manager.workers == {}
    assert _worker_logs(caplog, logging.ERROR) == ["Failed to stop expired worker a: shutdown failed"]
