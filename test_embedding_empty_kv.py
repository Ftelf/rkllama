"""The fake runtime records only which cache a run starts on. That an empty cache gives the same
vector or answer for the same text is a property of the real runtime, and only the board shows it."""
import logging
import multiprocessing
import sys
import types

import pytest

from test_client_drop import (  # noqa: F401  (env: fixture)
    READ_TIMEOUT, SHORT_RUN, _assert_complete_answer, _read_answer, _recv, _start_worker, env)
from test_embedding_abort import _embedding, _problems, vectors  # noqa: F401  (vectors: fixture)
from test_request_abort import _reader


@pytest.fixture
def kv(env, vectors, monkeypatch):
    """``found`` has one entry for each run: its tag, and the tag of the run whose cache it started on
    (None: empty)."""
    rkllm_class = sys.modules["rkllama.api.rkllm"].RKLLM
    state = types.SimpleNamespace(cache=None, found=[], clear_result=0)
    original_run, original_clear = rkllm_class.run, rkllm_class.clear_cache

    def run(self, inference_mode, model_input_type, model_input, options):
        tokens, tag = model_input
        if isinstance(tokens, list):
            # The reset run of the worker after an embedding has no tag
            tokens, tag = len(tokens), tag or "reset"
        state.found.append((tag, state.cache))
        state.cache = tag
        original_run(self, inference_mode, model_input_type, (tokens, tag), options)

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
    """WorkerManager.inference queues its task and then CLEAR_CACHE. The thread of another request can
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


def _inference_without_clear_task(env, n_tokens, tag):
    parent_conn, child_conn = multiprocessing.Pipe()
    token_input = sys.modules["rkllama.api.classes"].RKLLMInputType.RKLLM_INPUT_TOKEN
    env.tasks.put((child_conn, env.worker_mod.WORKER_TASK_INFERENCE, "mode", token_input,
                   (list(range(n_tokens)), tag), {}))
    return _reader(env, parent_conn)


def test_an_inference_starts_on_an_empty_cache(env, kv, caplog):
    """Directly after an embedding, and before the CLEAR_CACHE task of the inference before it. The
    prompts are token input of another length than the embedding, so no reset run comes between."""
    caplog.set_level(logging.WARNING, logger="rkllama.worker")
    embedding = _embedding(env, SHORT_RUN, "e", "eeee0466")
    first = _inference_without_clear_task(env, SHORT_RUN + 1, "n")
    second = _inference_without_clear_task(env, SHORT_RUN + 2, "m")
    _start_worker(env)
    assert _recv(embedding)["tag"] == "e"
    _assert_complete_answer(env, _read_answer(env, first), "n", SHORT_RUN + 1)
    _assert_complete_answer(env, _read_answer(env, second), "m", SHORT_RUN + 2)
    env.worker_thread.join(READ_TIMEOUT)
    assert kv.found == [("e", None), ("n", None), ("m", None)]
    assert env.runtime.clear_cache_calls == [0, 0, 0], "a clear while a run was active"
    assert _problems(caplog) == []


def test_an_inference_after_a_reset_run_starts_on_an_empty_cache(env, kv):
    embedding = _embedding(env, SHORT_RUN, "e", "eeee0467")
    inference = _inference_without_clear_task(env, SHORT_RUN, "n")
    _start_worker(env)
    assert _recv(embedding)["tag"] == "e"
    _assert_complete_answer(env, _read_answer(env, inference), "n", SHORT_RUN)
    env.worker_thread.join(READ_TIMEOUT)
    assert kv.found == [("e", None), ("reset", None), ("n", None)]


def test_a_failed_clear_is_logged_and_the_inference_still_answers(env, kv, caplog):
    caplog.set_level(logging.WARNING, logger="rkllama.worker")
    kv.clear_result = -1
    inference = _inference_without_clear_task(env, SHORT_RUN, "n")
    _start_worker(env)
    _assert_complete_answer(env, _read_answer(env, inference), "n", SHORT_RUN)
    env.worker_thread.join(READ_TIMEOUT)
    assert _problems(caplog) == [
        "KV cache of model fake-model not cleared before an inference (rkllm_clear_kv_cache returned -1): "
        "the answer can depend on earlier requests"]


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
