import threading
import types
from datetime import datetime

import pytest

from test_model_loading import env, _loaded

GB = 1_000_000_000
RKNN_DOMAIN = 0
LLM_DOMAIN = 9  # a GGUF or RKLLM worker: domains 1 and up


@pytest.fixture
def stops(env, monkeypatch):
    recorded = []
    monkeypatch.setattr(env.manager, "_shut_down_worker",
                        lambda model_name, worker, timeout, reason: recorded.append((model_name, reason)))
    monkeypatch.setattr(env.worker_mod.time, "sleep", lambda seconds: None)  # an eviction waits 1 s per model
    return recorded


def _worker(env, name, domain, size, minutes_ago):
    _loaded(env, name, domain, minutes_ago)
    env.manager.workers[name].worker_model_info.size = size


def test_a_loaded_gguf_model_does_not_use_the_rknn_budget(env):
    _worker(env, "gguf", LLM_DOMAIN, int(4.5 * GB), 1)  # more than the whole budget of 4 GB

    assert env.manager.is_memory_available_for_rknn_model(300_000_000)


def test_a_loaded_rkllm_model_does_not_use_the_rknn_budget(env):
    _worker(env, "llm", 1, int(3 * GB), 1)

    assert env.manager.is_memory_available_for_rknn_model(2 * GB)


def test_loaded_rknn_models_still_use_the_rknn_budget(env):
    _worker(env, "tts", RKNN_DOMAIN, int(3.5 * GB), 1)

    assert env.manager.is_memory_available_for_rknn_model(int(0.4 * GB))
    assert not env.manager.is_memory_available_for_rknn_model(int(0.6 * GB))


def test_the_rknn_budget_adds_the_rknn_models_only(env):
    _worker(env, "gguf", LLM_DOMAIN, int(4.5 * GB), 1)
    _worker(env, "tts", RKNN_DOMAIN, int(3.5 * GB), 1)

    assert env.manager.is_memory_available_for_rknn_model(int(0.4 * GB))
    assert not env.manager.is_memory_available_for_rknn_model(int(0.6 * GB))


def test_no_model_is_removed_while_the_rknn_budget_is_added_up(env):
    _worker(env, "tts", RKNN_DOMAIN, int(1.5 * GB), 10)
    _worker(env, "stt", RKNN_DOMAIN, int(1.5 * GB), 5)

    def remove_stt():
        if env.manager._workers_cond.acquire(blocking=False):
            env.manager.workers.pop("stt", None)
            env.manager._workers_cond.release()

    class Info:
        size = int(1.5 * GB)

        @property
        def base_domain_id(self):
            other_request = threading.Thread(target=remove_stt)
            other_request.start()
            other_request.join()
            return [RKNN_DOMAIN]

    env.manager.workers["tts"].worker_model_info = Info()

    assert not env.manager.is_memory_available_for_rknn_model(2 * GB)


def test_the_oldest_rknn_eviction_never_picks_a_gguf_model(env, stops, monkeypatch):
    _worker(env, "gguf", LLM_DOMAIN, int(4.5 * GB), 30)
    _worker(env, "tts", RKNN_DOMAIN, GB, 10)
    _worker(env, "stt", RKNN_DOMAIN, GB, 5)
    # Never enough memory, so the method tries each candidate
    monkeypatch.setattr(env.manager, "is_memory_available_for_rknn_model", lambda size: False)

    env.manager.unload_oldest_rknn_models_from_memory(GB)

    assert stops == [("tts", "memory"), ("stt", "memory")]
    assert set(env.manager.workers) == {"gguf"}


def test_unload_all_rknn_never_picks_a_gguf_or_rkllm_model(env, stops):
    _worker(env, "gguf", LLM_DOMAIN, int(4.5 * GB), 30)
    _worker(env, "llm", 1, 3 * GB, 20)
    _worker(env, "tts", RKNN_DOMAIN, GB, 10)

    env.manager.unload_all_rknn_models_from_memory()

    assert stops == [("tts", "memory")]
    assert set(env.manager.workers) == {"gguf", "llm"}


def _fake_load(env, monkeypatch, size):
    created = []

    class FakeWorker:
        def __init__(self, model_name, base_domain_id, loaded_by=None):
            self.worker_model_info = types.SimpleNamespace(
                model=model_name, size=size, num_ctx=None, base_domain_id=[base_domain_id],
                last_call=datetime.now(), keep_alive=None)

        def create_worker_process(self, *args, **kwargs):
            created.append(self)
            return True

    monkeypatch.setattr(env.worker_mod, "Worker", FakeWorker)
    monkeypatch.setattr(env.worker_mod, "is_rkllm_model", lambda name: False)
    monkeypatch.setattr(env.worker_mod, "is_gguf_model", lambda name: name == "gguf")
    monkeypatch.setattr(env.manager, "is_memory_available_for_model", lambda size: True)
    return created


def test_loading_an_rknn_model_next_to_a_big_gguf_model_evicts_nothing(env, stops, monkeypatch):
    _worker(env, "gguf", LLM_DOMAIN, int(4.5 * GB), 30)
    created = _fake_load(env, monkeypatch, 300_000_000)

    assert env.manager._create_worker("tts", [RKNN_DOMAIN], "/m/tts", "/m", None, "test")

    assert stops == []
    assert set(env.manager.workers) == {"gguf", "tts"}
    assert len(created) == 1


def test_loading_an_rknn_model_that_does_not_fit_evicts_the_rknn_model_and_keeps_the_gguf_model(env, stops, monkeypatch):
    _worker(env, "gguf", LLM_DOMAIN, int(4.5 * GB), 30)
    _worker(env, "old-tts", RKNN_DOMAIN, int(3.5 * GB), 10)
    created = _fake_load(env, monkeypatch, int(0.6 * GB))

    assert env.manager._create_worker("new-tts", [RKNN_DOMAIN], "/m/new-tts", "/m", None, "test")

    assert stops == [("old-tts", "memory")]
    assert set(env.manager.workers) == {"gguf", "new-tts"}
    assert len(created) == 1
