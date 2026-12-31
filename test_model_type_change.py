"""The file type of a model folder changes while the model is loaded. The llama-server stand-in is a real
subprocess.Popen, because the manager tells the two kinds of worker apart by this type."""
import subprocess
import sys
import threading
import types

import pytest

from test_model_loading import env, _ListQueue, _run_concurrently
from test_unload_busy import _FakeProcess

RKLLM, GGUF = "x.rkllm", "y.gguf"


@pytest.fixture
def model(env, monkeypatch, tmp_path):
    """The folder of model m, with a real manager. `loads` has the process of each load."""
    loads = []

    def create_worker_process(worker, *args):
        if env.worker_mod.is_gguf_model("m"):
            worker.process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        else:
            worker.process = _FakeProcess()
        worker.task_queue = _ListQueue()
        loads.append(worker.process)
        return True

    def loader(model_name, options):
        return None if env.manager.add_worker(model_name, None, str(tmp_path / model_name)) else "load failed"

    monkeypatch.setattr(env.worker_mod.rkllama.config, "get_path", lambda key, *args: str(tmp_path))
    monkeypatch.setattr(env.worker_mod.Worker, "create_worker_process", create_worker_process)
    monkeypatch.setattr(env.manager, "is_memory_available_for_model", lambda size: True)
    monkeypatch.setattr(env.manager, "_domain_wait_timeout", lambda: 10)
    env.manager.set_model_loader(loader)
    (tmp_path / "m").mkdir()

    def set_file(name):
        for file in (tmp_path / "m").iterdir():
            file.unlink()
        (tmp_path / "m" / name).touch()

    yield types.SimpleNamespace(manager=env.manager, loads=loads, set_file=set_file, folder=tmp_path / "m",
                                worker_mod=env.worker_mod)
    for process in loads:
        process.kill()
        if isinstance(process, subprocess.Popen):
            process.wait(timeout=10)


def _request(model):
    assert model.manager.load_and_begin_request("m") is None


def _is_llama_server(process):
    return isinstance(process, subprocess.Popen)


@pytest.mark.parametrize("before, after", [(GGUF, RKLLM), (RKLLM, GGUF)])
def test_the_next_request_replaces_a_process_of_the_other_type(model, before, after):
    model.set_file(before)
    _request(model)
    model.manager.end_request("m")
    _request(model)
    model.manager.end_request("m")
    [old] = model.loads  # the unchanged folder reused the worker

    model.set_file(after)
    _request(model)

    assert not model.manager.is_process_alive(old)
    [_, new] = model.loads
    assert _is_llama_server(new) is (after == GGUF)
    assert model.manager.workers["m"].process is new
    assert model.manager._busy == {"m": 1}


def test_parallel_requests_wait_for_the_running_one_and_give_one_load(model, monkeypatch):
    model.set_file(GGUF)
    _request(model)
    [old] = model.loads
    (model.folder / RKLLM).touch()
    alive_at_the_end = []
    waiting = []
    real_wait = model.manager._workers_cond.wait

    def wait(timeout=None):
        # Runs with the condition held. The running request can end only after the second waiter sleeps
        waiting.append(threading.get_ident())
        if len(set(waiting)) == 2 and not alive_at_the_end:
            alive_at_the_end.append(model.manager.is_process_alive(old))
            threading.Thread(target=model.manager.end_request, args=("m",), daemon=True).start()
        return real_wait(timeout)

    monkeypatch.setattr(model.manager._workers_cond, "wait", wait)

    # The two requests stay open, so a wait for the busy mark of each other would never end
    results = _run_concurrently(*[lambda: model.manager.load_and_begin_request("m")] * 2, timeout=15)

    assert results == [None, None]
    assert alive_at_the_end == [True]
    assert not model.manager.is_process_alive(old)
    assert len(model.loads) == 2
    assert model.manager.workers["m"].process is model.loads[1]
    assert model.manager.is_process_alive(model.loads[1])
    assert model.manager._busy == {"m": 2}


def test_a_worker_that_another_request_loaded_since_the_check_stays(model, monkeypatch):
    model.set_file(GGUF)
    _request(model)
    model.manager.end_request("m")
    model.set_file(RKLLM)
    real_is_gguf_model = model.worker_mod.is_gguf_model

    def is_gguf_model(name):
        monkeypatch.setattr(model.worker_mod, "is_gguf_model", real_is_gguf_model)
        _request(model)
        model.manager.end_request("m")
        return real_is_gguf_model(name)

    monkeypatch.setattr(model.worker_mod, "is_gguf_model", is_gguf_model)
    _request(model)

    assert len(model.loads) == 2
    assert model.manager.workers["m"].process is model.loads[1]


def test_a_request_that_does_not_end_in_time_keeps_its_process(model, monkeypatch, caplog):
    model.set_file(GGUF)
    _request(model)
    model.set_file(RKLLM)
    # The clock passes the limit of 10 s only after the second wake-up
    clock_offsets = iter([0, 11])
    offset = [0]
    real_monotonic = model.worker_mod.time.monotonic

    def wait(timeout=None):
        offset[0] = next(clock_offsets)

    monkeypatch.setattr(model.worker_mod.time, "monotonic", lambda: real_monotonic() + offset[0])
    monkeypatch.setattr(model.manager._workers_cond, "wait", wait)

    with caplog.at_level("INFO"), pytest.raises(model.worker_mod.ModelSlotsBusy, match="'m'"):
        model.manager.load_and_begin_request("m")

    assert caplog.text.count("The file type of model m changed: a request waits") == 1

    assert [model.manager.is_process_alive(process) for process in model.loads] == [True]
    assert model.manager._busy == {"m": 1}
    assert model.manager._loading == []


def test_an_rknn_worker_stays(model):
    model.set_file("a.rknn")
    _request(model)
    model.set_file(GGUF)
    _request(model)
    assert len(model.loads) == 1
