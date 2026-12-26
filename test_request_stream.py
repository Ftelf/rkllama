"""The `stream` field of the chat and generate routes, for both model types. On /api it is true by
default, and only false turns it off (Ollama server/routes.go, GenerateHandler and ChatHandler). On /v1
it is false by default (openai/openai.go, ChatCompletionRequest and CompletionRequest)."""
import json

import pytest

from test_empty_prompt import _client, ask
from test_gguf_generate_embed import STREAM, STREAM_ROUTES, LlamaServerAnswer, _completion, proxy

CASES = [({}, None), ({"stream": None}, None), ({"stream": True}, True), ({"stream": False}, False)]
WRONG_TYPES = ["false", "", 0, 1, [], {}]


def _streams(path, value):
    return value if value is not None else path.startswith("/api/")


@pytest.mark.parametrize("path", STREAM_ROUTES)
def test_llama_server_gets_the_stream_that_the_client_gets(proxy, path):
    for field, value in CASES:
        streams = _streams(path, value)
        upstream = LlamaServerAnswer(chunks=STREAM) if streams else LlamaServerAnswer(_completion(content="Hello"))
        answer = proxy.ask(path, {**STREAM_ROUTES[path], **field}, upstream)
        sent = proxy.sent[-1][1]
        if streams:
            assert answer.mimetype == ("application/x-ndjson" if path.startswith("/api/") else "text/event-stream"), field
            assert len(list(answer.response)) > 1, field
        else:
            assert (type(answer[0]), answer[1]) == (dict, 200), field
        assert bool(proxy.streamed[-1]) is streams, field
        if path.startswith("/api/"):
            assert sent["stream"] is streams, field
        else:
            assert {key: sent[key] for key in sent if key == "stream"} == field


@pytest.mark.parametrize("path", STREAM_ROUTES)
def test_an_rkllm_model_streams_by_the_same_rule(monkeypatch, tmp_path, path):
    for number, (field, value) in enumerate(CASES):
        folder = tmp_path / str(number)
        folder.mkdir()
        status, text = _client(monkeypatch, folder)(path, {**STREAM_ROUTES[path], **field})
        lines = text.splitlines()
        assert (status, len(lines) > 1) == (200, _streams(path, value)), field
        assert text.startswith("data: ") is (_streams(path, value) and path.startswith("/v1/")), field


def test_v1_completions_without_a_prompt_does_not_stream_for_null(ask):
    status, text = ask("/v1/completions", {"stream": None})
    assert (status, json.loads(text)["object"]) == (200, "text_completion")


@pytest.mark.parametrize("path, body", [
    ("/api/chat", STREAM_ROUTES["/api/chat"]), ("/api/chat", {"keep_alive": 0}),
    ("/api/generate", STREAM_ROUTES["/api/generate"]), ("/api/generate", {"keep_alive": 0}),
    ("/v1/completions", {}),
], ids=["chat", "chat-unload", "generate", "generate-unload", "v1-completions-load"])
def test_a_stream_that_is_no_boolean_is_400_before_any_load_or_unload(ask, path, body):
    _assert_refused(ask, path, body)


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/completions"])
def test_a_v1_stream_that_is_no_boolean_is_400_for_an_rkllm_model(monkeypatch, tmp_path, path):
    _assert_refused(_client(monkeypatch, tmp_path), path, STREAM_ROUTES[path])


def _assert_refused(ask, path, body):
    message = "stream must be a boolean"
    error = {"error": message} if path.startswith("/api/") else {"error": {
        "message": message, "type": "invalid_request_error", "param": "stream", "code": None}}
    for value in WRONG_TYPES:
        status, text = ask(path, {**body, "stream": value})
        assert (status, json.loads(text)) == (400, error), value
    assert ask.manager.events == []
