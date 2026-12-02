"""
Off-device tests for issue #43: an /api/embed (or /v1/embeddings) whose worker does not
answer within max_seconds_waiting_worker_response.

Before the fix the timeout branch raised AttributeError ('list' object has no attribute
'tolist'), which the route turned into HTTP 500; with only that guarded it answered 200
with an empty vector. Now it answers the worker timeout error: status 504, Ollama's
{"error": ...} or OpenAI's ErrorResponse, and `x-should-retry: false`. A timeout on any
entry of a list input fails the whole request, and the entries after it are not sent.

The REAL server_utils.py runs on the harness of test_tool_calls.py (flask stubbed); the
worker manager is scripted per input: "answer" returns a vector, "silent" never answers.
"""
import json
import sys

import pytest

from test_tool_calls import _server_utils, answer_of, embed_route_answer


class FakeVector:
    def __init__(self, values):
        self.values = values

    def tolist(self):
        return list(self.values)


class ScriptedEmbeddingPipe:
    def __init__(self, behaviour, vector):
        self.behaviour = behaviour
        self.vector = vector
        self.aborted = False
        self.closed = False

    def poll(self, timeout=None):
        return self.behaviour == "answer"

    def recv(self):
        return {"embedding": FakeVector(self.vector), "embd_size": len(self.vector), "num_tokens": 3}

    def request_abort(self):
        self.aborted = True

    def close(self):
        self.closed = True


class ScriptedEmbeddingManager:
    """Hands out one pipe per input, in order, following ``script``."""
    def __init__(self, script):
        self.script = list(script)
        self.sent = []
        self.pipes = []

    def load_and_begin_request(self, model_name, options=None, request_id=None):
        return None

    def end_request(self, model_name):
        pass

    def loaded_context_length(self, model_name):
        return None     # unknown: no length check (issue #48 has its own tests)

    def embedding(self, model_name, text, prompt_cache_file, options, request_id=None):
        self.sent.append(text)
        pipe = ScriptedEmbeddingPipe(self.script[len(self.pipes)], [0.1 * len(self.pipes), 0.2])
        self.pipes.append(pipe)
        return pipe


@pytest.fixture
def sm(monkeypatch):
    module = _server_utils(monkeypatch, [])
    module.variables = sys.modules["rkllama.api.variables"]
    return module


def embed(sm, script, input_text, openai=False):
    manager = ScriptedEmbeddingManager(script)
    sm.variables.worker_manager_rkllm = manager
    response, code = answer_of(sm, lambda: embed_route_answer(sm.EmbedEndpointHandler.handle_request(
        "qwen-test", input_text, api="openai" if openai else "ollama"), openai), openai)
    return manager, response, code, json.loads(response.get_data())


def assert_timeout_answer(response, code, body, openai):
    assert code == 504
    assert response.headers.get("x-should-retry") == "false"
    assert list(body) == ["error"], body    # no "embeddings" / "data" next to the error
    if openai:
        error = body["error"]
        assert set(error) >= {"message", "type", "param", "code"}, error
        assert error["type"] == "server_error" and error["code"] == "timeout" and error["param"] is None
        message = error["message"]
    else:
        message = body["error"]
    assert isinstance(message, str) and "did not answer within" in message and "qwen-test" in message


@pytest.mark.parametrize("openai", [False, True], ids=["ollama", "openai"])
def test_a_timed_out_embed_answers_the_worker_timeout_error(sm, openai):
    manager, response, code, body = embed(sm, ["silent"], "a long text", openai)
    assert_timeout_answer(response, code, body, openai)
    pipe = manager.pipes[0]
    assert pipe.aborted and pipe.closed


@pytest.mark.parametrize("openai", [False, True], ids=["ollama", "openai"])
def test_a_timeout_on_the_first_entry_fails_the_list_and_sends_no_more(sm, openai):
    manager, response, code, body = embed(sm, ["silent", "answer"], ["long", "short"], openai)
    assert_timeout_answer(response, code, body, openai)
    assert manager.sent == ["long"]


@pytest.mark.parametrize("openai", [False, True], ids=["ollama", "openai"])
def test_a_timeout_on_a_later_entry_fails_the_whole_list(sm, openai):
    manager, response, code, body = embed(sm, ["answer", "silent", "answer"], ["short", "long", "short2"], openai)
    assert_timeout_answer(response, code, body, openai)
    assert manager.sent == ["short", "long"]


def test_an_embed_that_answers_in_time_is_unchanged_ollama(sm):
    _, response, code, body = embed(sm, ["answer", "answer"], ["a", "b"])
    assert code == 200
    assert "x-should-retry" not in response.headers
    assert body["embeddings"] == [[0.0, 0.2], [0.1, 0.2]]
    assert body["prompt_eval_count"] == 6
    assert body["model"] == "qwen-test"


def test_an_embed_that_answers_in_time_is_unchanged_openai(sm):
    _, _, code, body = embed(sm, ["answer"], "a", openai=True)
    assert code == 200
    assert body["object"] == "list"
    assert [d["embedding"] for d in body["data"]] == [[0.0, 0.2]]


def test_a_list_input_answers_one_openai_item_per_input(sm):
    """Issue #74: N inputs give N data items in input order, not one merged vector."""
    _, _, code, body = embed(sm, ["answer", "answer"], ["a", "b"], openai=True)
    assert code == 200
    assert body["data"] == [
        {"object": "embedding", "embedding": [0.0, 0.2], "index": 0},
        {"object": "embedding", "embedding": [0.1, 0.2], "index": 1},
    ]
    assert body["usage"] == {"prompt_tokens": 6, "total_tokens": 6}
