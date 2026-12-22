"""
Off-device tests for issue #88: a worker kept every embedding vector it had produced.

The callback appends each vector to the module list ``last_embeddings``. The worker sent the
newest entry and never removed it, so the memory of a worker grew with each embedding.

Under test: the worker takes the vector of a run out of the list, whether it is sent or not, and
an inference drops and reports a vector that is still there.

Uses the in-process worker harness of test_client_drop.py (fake runtime, no NPU, no fork).
"""
import logging

from test_client_drop import (  # noqa: F401  (env: fixture of the in-process worker harness)
    READ_TIMEOUT, SHORT_RUN, _assert_complete_answer, _inference, _read_answer, _recv, _start_worker, env)
from test_embed_over_context import _embedding as _tagged_embedding, rejecting_runtime  # noqa: F401  (fixture)
from test_embedding_abort import _embedding, _problems, vectors  # noqa: F401  (vectors: fixture)
from test_request_abort import EMBED_RUN, _reader, _time_out, _wait_for_runs


def test_each_embedding_gets_its_own_vector_and_none_is_kept(env, vectors):
    readers = [_embedding(env, SHORT_RUN, tag, f"eeee088{tag}") for tag in "abc"]
    _start_worker(env)
    assert [_recv(reader)["tag"] for reader in readers] == ["a", "b", "c"]
    env.worker_thread.join(READ_TIMEOUT)
    assert vectors == []


def test_a_vector_that_nobody_reads_is_not_kept(env, vectors):
    embedding = _embedding(env, EMBED_RUN, "e", "eeee0088")
    _start_worker(env)
    _wait_for_runs(env, 1)
    _time_out(embedding)
    env.worker_thread.join(READ_TIMEOUT)
    assert env.runtime.runs[0]["produced"] == EMBED_RUN, "the run must end normally, so it stored a vector"
    assert vectors == []


def test_a_run_without_a_vector_leaves_an_empty_list_and_an_error(env, rejecting_runtime):
    first, rejected = _tagged_embedding(env, "short", "eeee0188"), _tagged_embedding(env, "toolong", "eeee0288")
    _start_worker(env)
    assert _recv(first)["tag"] == "short"
    assert env.worker_mod.worker_error_message(_recv(rejected)) is not None
    env.worker_thread.join(READ_TIMEOUT)
    assert rejecting_runtime == []


def test_a_rejected_embedding_neither_sends_nor_keeps_a_vector_left_behind(env, rejecting_runtime):
    rejecting_runtime.append({"embedding": [0.5], "embd_size": 1, "num_tokens": 1, "tag": "stale"})
    rejected = _tagged_embedding(env, "toolong", "eeee0488")
    _start_worker(env)
    assert env.worker_mod.worker_error_message(_recv(rejected)) is not None
    env.worker_thread.join(READ_TIMEOUT)
    assert rejecting_runtime == []


def test_an_inference_drops_and_reports_a_vector_left_behind(env, vectors, caplog):
    caplog.set_level(logging.WARNING, logger="rkllama.worker")
    vectors.append({"embedding": [0.5], "embd_size": 1, "num_tokens": 1, "tag": "stale"})
    inference = _reader(env, _inference(env, SHORT_RUN, "n"))
    _start_worker(env)
    _assert_complete_answer(env, _read_answer(env, inference), "n", SHORT_RUN)
    env.worker_thread.join(READ_TIMEOUT)
    assert vectors == []
    assert _problems(caplog) == ["Dropped 1 embedding vector(s) that an earlier run of model fake-model left behind"]


def test_an_inference_after_an_embedding_reports_nothing(env, vectors, caplog):
    """Also when the reset run of issue #39 comes between them and makes a vector of its own."""
    caplog.set_level(logging.WARNING, logger="rkllama.worker")
    embedding = _embedding(env, SHORT_RUN, "e", "eeee0388")
    inference = _reader(env, _inference(env, SHORT_RUN, "n"))
    _start_worker(env)
    assert _recv(embedding)["tag"] == "e"
    _assert_complete_answer(env, _read_answer(env, inference), "n", SHORT_RUN)
    env.worker_thread.join(READ_TIMEOUT)
    assert [run["tag"] for run in env.runtime.runs] == ["e", "reset", "n"]
    assert vectors == []
    assert _problems(caplog) == []
