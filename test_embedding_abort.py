"""The reader of an embedding leaves during the run. The worker does not stop the run, so it still
gets a vector that it must not send into the closed pipe."""
import logging
import multiprocessing
import sys

import pytest

from test_client_drop import (  # noqa: F401  (env: fixture)
    READ_TIMEOUT, SHORT_RUN, _assert_complete_answer, _inference, _read_answer, _recv, _start_worker, env)
from test_request_abort import EMBED_RUN, _reader, _time_out, _wait_for_runs, _worker_lines


@pytest.fixture
def vectors(env, monkeypatch):
    """An embedding run also appends a vector to last_embeddings, as callback_impl does."""
    classes = sys.modules["rkllama.api.classes"]
    hidden = classes.RKLLMInferMode.RKLLM_INFER_GET_LAST_HIDDEN_LAYER
    callback = sys.modules["rkllama.api.callback"]
    rkllm_class = sys.modules["rkllama.api.rkllm"].RKLLM
    original_run = rkllm_class.run
    env.runtime.vector_tags = []     # a record of its own, because the worker empties last_embeddings

    def run(self, inference_mode, model_input_type, model_input, options):
        original_run(self, inference_mode, model_input_type, model_input, options)
        if inference_mode == hidden:
            callback.global_text.clear()
            callback.global_metrics.clear()
            n_tokens, tag = model_input
            callback.last_embeddings.append({"embedding": [0.5], "embd_size": 1, "num_tokens": n_tokens, "tag": tag})
            env.runtime.vector_tags.append(tag)

    monkeypatch.setattr(rkllm_class, "run", run)
    callback.last_embeddings.clear()
    yield callback.last_embeddings
    callback.last_embeddings.clear()


def _embedding(env, n_tokens, tag, request_id):
    hidden = sys.modules["rkllama.api.classes"].RKLLMInferMode.RKLLM_INFER_GET_LAST_HIDDEN_LAYER
    parent_conn, child_conn = multiprocessing.Pipe()
    env.tasks.put((child_conn, env.worker_mod.WORKER_TASK_EMBEDDING, hidden, "type", (n_tokens, tag), {}, request_id))
    return _reader(env, parent_conn, request_id)


def _problems(caplog):
    return [r.getMessage() for r in caplog.records if r.name == "rkllama.worker" and r.levelno >= logging.WARNING]


@pytest.mark.parametrize("leave, outcome", [
    (_time_out, "aborted"),
    (lambda reader: reader.close(), "client gone"),
], ids=["timed-out", "reader-left"])
def test_an_embedding_whose_reader_left_during_its_run_sends_nothing_and_logs_no_error(env, vectors, caplog, leave, outcome):
    caplog.set_level(logging.INFO, logger="rkllama.worker")
    embedding = _embedding(env, EMBED_RUN, "e", "eeee0045")
    inference = _reader(env, _inference(env, SHORT_RUN, "n"))
    _start_worker(env)
    _wait_for_runs(env, 1)
    leave(embedding)
    assert env.runtime.active == 1, "the embedding was not running when its reader left: the test proves nothing"
    answer = _read_answer(env, inference)
    env.worker_thread.join(READ_TIMEOUT)

    assert env.runtime.vector_tags[:1] == ["e"], "the fake embedding produced no vector: nothing could be sent"
    assert _worker_lines(caplog, "eeee0045") == [
        "request eeee0045 run started task=embedding model=fake-model",
        f"request eeee0045 run ended outcome={outcome} model=fake-model",
    ]
    assert _problems(caplog) == []
    _assert_complete_answer(env, answer, "n", SHORT_RUN)


def test_an_embedding_whose_reader_waits_gets_its_vector_once(env, vectors, caplog):
    caplog.set_level(logging.INFO, logger="rkllama.worker")
    embedding = _embedding(env, EMBED_RUN, "e", "eeee0046")
    _start_worker(env)
    result = _recv(embedding)
    env.worker_thread.join(READ_TIMEOUT)

    assert result["tag"] == "e" and result["num_tokens"] == EMBED_RUN, result
    with pytest.raises(EOFError):
        embedding.recv()
    assert _worker_lines(caplog, "eeee0046") == [
        "request eeee0046 run started task=embedding model=fake-model",
        "request eeee0046 run ended outcome=finished model=fake-model",
    ]
    assert _problems(caplog) == []


def test_a_send_that_fails_after_the_check_saw_nothing_ends_as_client_gone(env, vectors, caplog, monkeypatch):
    """The reader can close its end between the check of the worker and the send."""
    caplog.set_level(logging.INFO, logger="rkllama.worker")
    monkeypatch.setattr(env.worker_mod, "_requester_signal", lambda conn: None)
    embedding = _embedding(env, EMBED_RUN, "e", "eeee0047")
    _start_worker(env)
    _wait_for_runs(env, 1)
    embedding.close()
    assert env.runtime.active == 1, "the embedding was not running when its reader left: the test proves nothing"
    env.worker_thread.join(READ_TIMEOUT)

    assert env.runtime.vector_tags[:1] == ["e"], "the fake embedding produced no vector: nothing could be sent"
    assert _worker_lines(caplog, "eeee0047") == [
        "request eeee0047 run started task=embedding model=fake-model",
        "request eeee0047 run ended outcome=client gone model=fake-model",
    ]
    assert _problems(caplog) == []
