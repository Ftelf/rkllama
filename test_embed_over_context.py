import json
import logging
import multiprocessing
import sys

import pytest

from test_client_drop import READ_TIMEOUT, _recv, _start_worker, env  # noqa: F401  (env: fixture)
from test_embed_timeout import FakeVector, ScriptedEmbeddingManager, sm  # noqa: F401  (sm: fixture)
from test_request_abort import _reader, _worker_lines
from test_request_log import one_start_and_one_end
from test_tool_calls import answer_of, embed_route_answer

CONTEXT = 12
MARGIN = 2
FIT = CONTEXT - MARGIN


class WordTokenizer:
    def encode(self, text, add_special_tokens=True):
        return text.split()

    def decode(self, ids):
        return " ".join(ids)


def words(n, tag="w"):
    return " ".join(f"{tag}{i}" for i in range(n))


class ContextManager(ScriptedEmbeddingManager):
    """``errors`` has the indexes of the inputs that get a worker error and no vector."""

    def __init__(self, n_inputs, errors=()):
        super().__init__(["answer"] * n_inputs)
        self.errors = set(errors)

    def loaded_context_length(self, model_name):
        return CONTEXT

    def embedding(self, model_name, text, prompt_cache_file, options, request_id=None):
        pipe = super().embedding(model_name, text, prompt_cache_file, options, request_id)
        if len(self.pipes) - 1 in self.errors:
            pipe.recv = lambda: (sys.modules["rkllama.api.worker"].WORKER_TASK_ERROR, "the runtime returned no embedding")
        return pipe


@pytest.fixture
def handler(sm, monkeypatch):  # noqa: F811
    monkeypatch.setattr(sm, "EMBED_TEMPLATE_MARGIN", MARGIN)
    monkeypatch.setattr(sm.EmbedEndpointHandler, "get_tokenizer", staticmethod(lambda model_name: WordTokenizer()))
    return sm


def embed(sm, manager, input_text, openai=False, **kwargs):
    sm.variables.worker_manager_rkllm = manager
    response, code = answer_of(sm, lambda: embed_route_answer(sm.EmbedEndpointHandler.handle_request(
        "qwen-test", input_text, api="openai" if openai else "ollama", **kwargs), openai), openai)
    return response, code, json.loads(response.get_data())


def test_an_input_that_fits_is_sent_unchanged(handler):
    text = words(FIT) + "  \n"          # decode() of the tokens would drop the spaces at the end
    manager = ContextManager(1)
    _, code, body = embed(handler, manager, text)
    assert code == 200, body
    assert manager.sent == [text]


@pytest.mark.parametrize("truncate", [None, True], ids=["default", "true"])
def test_a_too_long_input_is_cut_to_fit_as_ollama_does(handler, truncate):
    manager = ContextManager(1)
    kwargs = {} if truncate is None else {"truncate": truncate}
    _, code, body = embed(handler, manager, words(FIT + 5), **kwargs)
    assert code == 200, body
    assert manager.sent == [words(FIT)], "the end of the input must be cut to the tokens that fit"
    assert len(body["embeddings"]) == 1


@pytest.mark.parametrize("openai", [False, True], ids=["ollama", "openai"])
def test_a_too_long_input_with_truncate_false_answers_400_and_sends_nothing(handler, openai):
    manager = ContextManager(1)
    _, code, body = embed(handler, manager, words(FIT + 1), openai=openai, truncate=False)
    assert code == 400
    assert manager.sent == [], "nothing may reach the worker"
    assert list(body) == ["error"], body
    if openai:
        error = body["error"]
        assert error["type"] == "invalid_request_error" and error["param"] == "input" and error["code"] is None, error
        message = error["message"]
    else:
        message = body["error"]
    assert f"{FIT + 1} tokens" in message and f"{CONTEXT} tokens" in message, message


def test_one_too_long_entry_with_truncate_false_fails_the_whole_list_before_any_is_sent(handler):
    manager = ContextManager(3)
    _, code, _ = embed(handler, manager, [words(3, "a"), words(FIT + 1, "b"), words(3, "c")], truncate=False)
    assert code == 400
    assert manager.sent == []


def test_each_too_long_entry_of_a_list_is_cut_on_its_own(handler):
    manager = ContextManager(3)
    entries = [words(3, "a"), words(FIT + 4, "b"), words(FIT + 9, "c")]
    _, code, body = embed(handler, manager, entries)
    assert code == 200, body
    assert manager.sent == [words(3, "a"), words(FIT, "b"), words(FIT, "c")]
    assert len(body["embeddings"]) == 3


@pytest.mark.parametrize("openai", [False, True], ids=["ollama", "openai"])
@pytest.mark.parametrize("failing", [0, 1], ids=["first-entry", "later-entry"])
def test_a_worker_error_fails_the_whole_request_without_vectors(handler, caplog, openai, failing):
    caplog.set_level(logging.INFO, logger="rkllama.request")
    manager = ContextManager(2, errors={failing})
    _, code, body = embed(handler, manager, [words(3, "a"), words(3, "b")], openai=openai)
    assert code == 500
    assert list(body) == ["error"], body    # no vectors of the entries before the failure
    message = body["error"]["message"] if openai else body["error"]
    assert "the runtime returned no embedding" in message
    assert manager.sent == [words(3, "a"), words(3, "b")][:failing + 1], "the entries after the failure must not be sent"
    _, end = one_start_and_one_end(caplog)
    assert (end["outcome"], end["tokens"]) == ("error", str(3 * failing))


@pytest.mark.parametrize("context_length", [MARGIN, MARGIN - 1], ids=["zero-tokens", "below-zero"])
@pytest.mark.parametrize("truncate", [True, False], ids=["on", "off"])
def test_a_context_without_room_for_one_token_answers_400_and_sends_nothing(handler, monkeypatch, truncate, context_length):
    monkeypatch.setattr(ContextManager, "loaded_context_length", lambda self, model_name: context_length)
    manager = ContextManager(2)
    _, code, body = embed(handler, manager, ["", "one"], truncate=truncate)
    assert (code, manager.sent) == (400, [])
    assert f"context length of {context_length} tokens" in body["error"]

    _, code, _ = embed(handler, manager, [""], truncate=truncate)
    assert (code, manager.sent) == (200, [""]), "a text without tokens fits"


def test_a_context_with_room_for_one_token_cuts_to_it(handler, monkeypatch):
    monkeypatch.setattr(ContextManager, "loaded_context_length", lambda self, model_name: MARGIN + 1)
    manager = ContextManager(1)
    _, code, _ = embed(handler, manager, "one two")
    assert (code, manager.sent) == (200, ["one"])


def test_without_a_tokenizer_the_input_is_sent_unchanged(handler, monkeypatch):
    def no_tokenizer(model_name):
        raise OSError("no tokenizer")
    monkeypatch.setattr(handler.EmbedEndpointHandler, "get_tokenizer", staticmethod(no_tokenizer))
    manager = ContextManager(1)
    _, code, _ = embed(handler, manager, words(FIT + 5))
    assert code == 200
    assert manager.sent == [words(FIT + 5)]


@pytest.fixture
def rejecting_runtime(env, monkeypatch):  # noqa: F811
    """An embedding with the tag "toolong" stores no vector. On RK3588, rkllm_run does the same for a
    text that is longer than the context: it returns -1 and gives the reason only in its log."""
    classes = sys.modules["rkllama.api.classes"]
    hidden = classes.RKLLMInferMode.RKLLM_INFER_GET_LAST_HIDDEN_LAYER
    callback = sys.modules["rkllama.api.callback"]
    rkllm_class = sys.modules["rkllama.api.rkllm"].RKLLM
    original_run = rkllm_class.run

    def run(self, inference_mode, model_input_type, model_input, options):
        n_tokens, tag = model_input
        if inference_mode == hidden and tag == "toolong":
            self.last_run_error = "The RKLLM runtime failed to run the inference (rkllm_run returned -1)."
            return
        original_run(self, inference_mode, model_input_type, model_input, options)
        if inference_mode == hidden:
            callback.global_text.clear()
            callback.global_metrics.clear()
            callback.last_embeddings.append({"embedding": [0.5], "embd_size": 1, "num_tokens": n_tokens, "tag": tag})

    monkeypatch.setattr(rkllm_class, "run", run)
    callback.last_embeddings.clear()
    yield callback.last_embeddings
    callback.last_embeddings.clear()


def _embedding(env, tag, request_id):
    hidden = sys.modules["rkllama.api.classes"].RKLLMInferMode.RKLLM_INFER_GET_LAST_HIDDEN_LAYER
    parent_conn, child_conn = multiprocessing.Pipe()
    env.tasks.put((child_conn, env.worker_mod.WORKER_TASK_EMBEDDING, hidden, "type", (5, tag), {}, request_id))
    return _reader(env, parent_conn, request_id)


@pytest.mark.parametrize("earlier_vector", [True, False], ids=["after-a-vector", "fresh-worker"])
def test_a_rejected_embedding_gets_an_error_never_an_earlier_vector(env, rejecting_runtime, caplog, earlier_vector):
    caplog.set_level(logging.INFO, logger="rkllama.worker")
    first = _embedding(env, "short", "eeee0048") if earlier_vector else None
    rejected = _embedding(env, "toolong", "eeee0049")
    _start_worker(env)
    if first is not None:
        assert _recv(first)["tag"] == "short"
    message = _recv(rejected)
    env.worker_thread.join(READ_TIMEOUT)

    error = env.worker_mod.worker_error_message(message)
    assert error is not None, f"the rejected input got a vector: {message}"
    assert "rkllm_run returned -1" in error
    assert _worker_lines(caplog, "eeee0049")[-1] == "request eeee0049 run ended outcome=error model=fake-model"
