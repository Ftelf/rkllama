"""
Off-device tests: the RKNN memory budget and its evictions ignore GGUF workers (issue #95).

Before: every loaded model without a .rkllm file counted as RKNN. A loaded GGUF
model (llama-server on its own NPU domain) used up part of the 4 GB budget of
domain 0, and an RKNN load that did not fit then evicted that GGUF model.

Now: only a worker on domain 0 (RKNN) counts against the budget and can be a
victim of the RKNN evictions. RKLLM and GGUF workers hold domains 1 and up.

Uses the real WorkerManager of test_model_loading.py (fake workers, no NPU). The
process part of an unload is replaced by a recorder, so each test sees exactly
which workers were stopped.
"""
import types
from datetime import datetime

import pytest

from test_model_loading import env, _loaded

GB = 1_000_000_000
RKNN_DOMAIN = 0
LLM_DOMAIN = 9  # a GGUF or RKLLM worker: domains 1 and up


@pytest.fixture
def stops(env, monkeypatch):
    """The unloads that reached the process part: (model name, reason)."""
    recorded = []
    monkeypatch.setattr(env.manager, "_shut_down_worker",
                        lambda model_name, worker, timeout, reason: recorded.append((model_name, reason)))
    monkeypatch.setattr(env.worker_mod.time, "sleep", lambda seconds: None)  # an eviction waits 1 s per model
    return recorded


def _worker(env, name, domain, size, minutes_ago):
    _loaded(env, name, domain, minutes_ago)
    env.manager.workers[name].worker_model_info.size = size


# --- the budget -----------------------------------------------------------------------------

def test_a_loaded_gguf_model_does_not_use_the_rknn_budget(env):
    _worker(env, "gguf", LLM_DOMAIN, int(4.5 * GB), 1)  # alone it is above the whole 4 GB

    assert env.manager.is_memory_available_for_rknn_model(300_000_000)


def test_a_loaded_rkllm_model_does_not_use_the_rknn_budget(env):
    _worker(env, "llm", 1, int(3 * GB), 1)

    assert env.manager.is_memory_available_for_rknn_model(2 * GB)


def test_loaded_rknn_models_still_use_the_rknn_budget(env):
    _worker(env, "tts", RKNN_DOMAIN, int(3.5 * GB), 1)

    assert env.manager.is_memory_available_for_rknn_model(int(0.4 * GB))  # 0.4 <= 4 - 3.5
    assert not env.manager.is_memory_available_for_rknn_model(int(0.6 * GB))


def test_the_rknn_budget_adds_the_rknn_models_only(env):
    _worker(env, "gguf", LLM_DOMAIN, int(4.5 * GB), 1)
    _worker(env, "tts", RKNN_DOMAIN, int(3.5 * GB), 1)

    assert env.manager.is_memory_available_for_rknn_model(int(0.4 * GB))  # the GGUF model adds nothing
    assert not env.manager.is_memory_available_for_rknn_model(int(0.6 * GB))


# --- the evictions ----------------------------------------------------------------------------

def test_the_oldest_rknn_eviction_never_picks_a_gguf_model(env, stops, monkeypatch):
    _worker(env, "gguf", LLM_DOMAIN, int(4.5 * GB), 30)  # the oldest: it would be the first victim
    _worker(env, "tts", RKNN_DOMAIN, GB, 10)
    _worker(env, "stt", RKNN_DOMAIN, GB, 5)
    monkeypatch.setattr(env.manager, "is_memory_available_for_rknn_model", lambda size: False)  # never enough: tries every victim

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


# --- the load that triggers them ----------------------------------------------------------------

def _fake_load(env, monkeypatch, size):
    """Replace Worker by a fake of the given size, so _create_worker runs its real budget check and evictions."""
    created = []

    class FakeWorker:
        def __init__(self, model_name, base_domain_id, loaded_by=None):
            self.worker_model_info = types.SimpleNamespace(
                model=model_name, size=size, base_domain_id=[base_domain_id], last_call=datetime.now())

        def create_worker_process(self, *args, **kwargs):
            created.append(self)
            return True

    monkeypatch.setattr(env.worker_mod, "Worker", FakeWorker)
    monkeypatch.setattr(env.worker_mod, "is_rkllm_model", lambda name: False)
    monkeypatch.setattr(env.worker_mod, "is_gguf_model", lambda name: name == "gguf")
    monkeypatch.setattr(env.manager, "is_memory_available_for_model", lambda size: True)  # RAM is not the subject
    return created


def test_loading_an_rknn_model_next_to_a_big_gguf_model_evicts_nothing(env, stops, monkeypatch):
    """The whole chain at 4 GB: _create_worker checks the RKNN budget, and the GGUF model counts for nothing."""
    _worker(env, "gguf", LLM_DOMAIN, int(4.5 * GB), 30)
    created = _fake_load(env, monkeypatch, 300_000_000)

    assert env.manager._create_worker("tts", [RKNN_DOMAIN], "/m/tts", "/m", None, None, "test")

    assert stops == []
    assert set(env.manager.workers) == {"gguf", "tts"}
    assert len(created) == 1


def test_loading_an_rknn_model_that_does_not_fit_evicts_the_rknn_model_and_keeps_the_gguf_model(env, stops, monkeypatch):
    """The real budget check, then the real eviction: 3.5 + 0.6 GB of RKNN models exceed 4 GB, the GGUF model is the oldest."""
    _worker(env, "gguf", LLM_DOMAIN, int(4.5 * GB), 30)
    _worker(env, "old-tts", RKNN_DOMAIN, int(3.5 * GB), 10)
    created = _fake_load(env, monkeypatch, int(0.6 * GB))

    assert env.manager._create_worker("new-tts", [RKNN_DOMAIN], "/m/new-tts", "/m", None, None, "test")

    assert stops == [("old-tts", "memory")]
    assert set(env.manager.workers) == {"gguf", "new-tts"}
    assert len(created) == 1
