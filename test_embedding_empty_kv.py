"""
Off-device tests for issue #266: the vector of a text depended on the requests before it.

Seen on RK3588 (TinyLlama, Llama 3.2 3B, Granite 4.2 3B): an embedding run started on the KV
cache of the run before it. The runtime reused the common prefix and returned another vector
for the same text. With an empty cache, the vector was identical each time.

Under test: the worker clears the cache right before each embedding run. The fake runtime here
keeps a "cache" (the tag of the last run, None after a clear) and records what each run found.
That an empty cache gives equal vectors is a fact of the real runtime: only the board shows it.

Uses the in-process worker harness of test_client_drop.py (fake runtime, no NPU, no fork).
"""
import logging
import multiprocessing
import sys
import types

import pytest

from test_client_drop import (  # noqa: F401  (env: fixture of the in-process worker harness)
    READ_TIMEOUT, SHORT_RUN, _assert_complete_answer, _read_answer, _recv, _start_worker, env)
from test_embedding_abort import _embedding, _problems, vectors  # noqa: F401  (vectors: fixture)
from test_request_abort import _reader


@pytest.fixture
def kv(env, vectors, monkeypatch):
    """``found``: per run its tag and the tag of the run whose cache it started on (None: empty)."""
    rkllm_class = sys.modules["rkllama.api.rkllm"].RKLLM
    state = types.SimpleNamespace(cache=None, found=[], clear_result=0)
    original_run, original_clear = rkllm_class.run, rkllm_class.clear_cache

    def run(self, inference_mode, model_input_type, model_input, options):
        state.found.append((model_input[1], state.cache))
        state.cache = model_input[1]
        original_run(self, inference_mode, model_input_type, model_input, options)

    def clear_cache(self):
        original_clear(self)
        if state.clear_result == 0:
            state.cache = None
        return state.clear_result

    monkeypatch.setattr(rkllm_class, "run", run)
    monkeypatch.setattr(rkllm_class, "clear_cache", clear_cache)
    return state


def test_an_embedding_after_an_embedding_starts_on_an_empty_cache(env, kv):
    readers = [_embedding(env, SHORT_RUN, tag, f"eeee026{tag}") for tag in "abc"]
    _start_worker(env)
    assert [_recv(reader)["tag"] for reader in readers] == ["a", "b", "c"]
    env.worker_thread.join(READ_TIMEOUT)
    assert kv.found == [("a", None), ("b", None), ("c", None)]
    assert env.runtime.clear_cache_calls == [0, 0, 0], "a clear while a run was active"


def test_an_embedding_queued_before_the_clear_of_an_inference_starts_on_an_empty_cache(env, kv):
    """WorkerManager.inference queues its task and then CLEAR_CACHE; another request thread can
    queue an embedding between the two."""
    parent_conn, child_conn = multiprocessing.Pipe()
    env.tasks.put((child_conn, env.worker_mod.WORKER_TASK_INFERENCE, "mode", "type", (SHORT_RUN, "n"), {}))
    embedding = _embedding(env, SHORT_RUN + 1, "e", "eeee0266")
    env.tasks.put((None, env.worker_mod.WORKER_TASK_CLEAR_CACHE, None, None, None, None))
    _start_worker(env)
    _assert_complete_answer(env, _read_answer(env, _reader(env, parent_conn)), "n", SHORT_RUN)
    assert _recv(embedding)["tag"] == "e"
    env.worker_thread.join(READ_TIMEOUT)
    assert kv.found == [("n", None), ("e", None)]


@pytest.mark.parametrize("clear_result, warnings", [
    (0, []),
    (-1, ["KV cache of model fake-model not cleared before an embedding (rkllm_clear_kv_cache returned -1): "
          "the vector can depend on earlier requests"]),
], ids=["cleared", "clear-failed"])
def test_a_failed_clear_is_logged_and_the_embedding_still_answers(env, kv, caplog, clear_result, warnings):
    caplog.set_level(logging.WARNING, logger="rkllama.worker")
    kv.clear_result = clear_result
    embedding = _embedding(env, SHORT_RUN, "e", "eeee0366")
    _start_worker(env)
    assert _recv(embedding)["tag"] == "e"
    env.worker_thread.join(READ_TIMEOUT)
    assert _problems(caplog) == warnings
