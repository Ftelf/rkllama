"""The answers of the chat, generate and embed routes, most of them byte for byte.

The real route, endpoint handler and converters run. Only the model worker is a scripted pipe, and the
clock and the ids are fixed. jsonify is json.dumps here, so the bytes are not those of Flask.
"""
import base64
import datetime
import itertools
import json
import logging
import math
import struct
import sys
import time
import types
import uuid

import pytest

from test_embed_over_context import WordTokenizer
from test_gguf_proxy_busy import FakeManager, FakeRequest, _load_server
from test_ps_context_length import summer_offset  # noqa: F401  (fixture)
from test_request_log import EmbeddingManager, ScriptedManager, one_start_and_one_end
from test_tool_calls import _server_utils

MODEL = "qwen-test"


class FixedNow:
    @staticmethod
    def now(tz=None):
        moment = datetime.datetime(2026, 1, 2, 3, 4, 5, 678901, tzinfo=datetime.timezone.utc)
        return moment.astimezone(tz) if tz else moment.astimezone().replace(tzinfo=None)


class RecordedResponse:
    def __init__(self, response=None, status=None, mimetype=None, content_type=None, **kwargs):
        self.response = response
        self.headers = {}
        built = dict(status=status, mimetype=mimetype, content_type=content_type, **kwargs)
        self.kwargs = {key: value for key, value in built.items() if value is not None}

    def get_data(self):
        return self.response


class WithContext:
    def __init__(self, generator):
        self.generator = generator

    def __iter__(self):
        return iter(self.generator)


def _route(monkeypatch, tmp_path, worker, client_gone=False):
    """server.py with the real handlers and converters. Returns (server, the list of the WithContext
    objects).

    ``worker`` is the worker manager of the handlers only. server.py has its own stub of
    rkllama.api.variables, with a FakeManager. A test in which the route itself uses the manager, for
    example for an unload, must also set server.variables.worker_manager_rkllm.

    time.time() and time.monotonic() are frozen for the whole process, because server_utils uses the
    shared ``time`` module. With client_gone, monotonic() moves on by 1 s at each call, so that a wait
    reaches its time limit. A test that needs a moving clock patches the clock after this call."""
    sm = _server_utils(monkeypatch, [])
    fu = sys.modules["rkllama.api.format_utils"]     # the real one, until _load_server stubs it
    sys.modules["rkllama.api.variables"].worker_manager_rkllm = worker
    monkeypatch.setattr(sm, "datetime", types.SimpleNamespace(datetime=FixedNow, timezone=datetime.timezone))
    monkeypatch.setattr(sm.time, "time", lambda: 1700000000.0)
    monkeypatch.setattr(sm.time, "monotonic", lambda: 1000.0)
    ids = itertools.count()
    monkeypatch.setattr(fu.uuid, "uuid4", lambda: uuid.UUID(int=next(ids)))
    if client_gone:
        ticks = itertools.count(1000)
        monkeypatch.setattr(sm.time, "monotonic", lambda: float(next(ticks)))
        monkeypatch.setattr(sm, "_client_socket", lambda: object())
        monkeypatch.setattr(sm, "_peer_closed", lambda sock: True)

    server = _load_server(monkeypatch, tmp_path, FakeManager())
    stub_server_utils = sys.modules["rkllama.api.server_utils"]
    for name in ("ChatEndpointHandler", "GenerateEndpointHandler", "EmbedEndpointHandler"):
        monkeypatch.setattr(stub_server_utils, name, getattr(sm, name), raising=False)
    # server.py imported the names of the stub, so give it the real function for each of them
    stub_format_utils = sys.modules["rkllama.api.format_utils"]
    for name, value in vars(stub_format_utils).items():
        if not name.startswith("__") and name in vars(server) and getattr(server, name) is value:
            monkeypatch.setattr(server, name, getattr(fu, name))
    # The `except ApiError` of `_unexpected_error_is_500` must catch the ApiError of the handlers and of the loader stub
    monkeypatch.setattr(server, "ApiError", sm.ApiError)
    monkeypatch.setattr(sys.modules["rkllama.api.errors"], "ApiError", sm.ApiError)
    monkeypatch.setattr(server, "jsonify", sm.jsonify)
    monkeypatch.setattr(server, "is_gguf_model", lambda name: False)
    monkeypatch.setattr(server, "get_property_modelfile", lambda *args: "")
    monkeypatch.setattr(server, "get_model_full_options", lambda name, path, options: options)

    wrapped = []

    def stream_with_context(generator):
        wrapped.append(WithContext(generator))
        return wrapped[-1]

    for module in (server, sm, fu):
        monkeypatch.setattr(module, "Response", RecordedResponse, raising=False)
        monkeypatch.setattr(module, "stream_with_context", stream_with_context, raising=False)
    return server, wrapped


def _answer(result):
    """(status, body bytes, arguments of the Response of a stream or None, body object)."""
    if isinstance(result, tuple):
        response, status = result
        return status, response.get_data(), None, response.response
    body = b"".join(part.encode("utf-8") if isinstance(part, str) else part for part in result.response)
    return 200, body, result.kwargs, result.response


ROUTES = {
    "chat": ("chat_ollama", "/api/chat", "/v1/chat/completions"),
    "generate": ("generate_ollama", "/api/generate", "/v1/completions"),
    "embed": ("embeddings_ollama", "/api/embed", "/v1/embeddings"),
}


def _request(endpoint, stream):
    if endpoint == "chat":
        return {"model": MODEL, "stream": stream, "think": False, "messages": [{"role": "user", "content": "q"}]}
    if endpoint == "generate":
        return {"model": MODEL, "stream": stream, "think": False, "prompt": "q"}
    return {"model": MODEL, "input": "text"}


GOLDEN = {
    'chat-ollama-complete': (200, (
        b'{"model": "qwen-test", "created_at": "2026-01-02T03:04:05.678901Z", '
        b'"message": {"role": "assistant", "content": "ab"}, "done_reason": "stop", "done": true, '
        b'"total_duration": 0, "load_duration": 0, "prompt_eval_count": 3, "prompt_eval_cached_count": 0, '
        b'"prompt_eval_duration": 10, "eval_count": 5, "eval_duration": 20}'
    ), None),
    'chat-ollama-stream': (200, (
        b'{"model": "qwen-test", "created_at": "2026-01-02T03:04:05.678901Z", '
        b'"message": {"role": "assistant", "content": "a"}, "done": false}\n'
        b'{"model": "qwen-test", "created_at": "2026-01-02T03:04:05.678901Z", '
        b'"message": {"role": "assistant", "content": "b"}, "done": false}\n'
        b'{"model": "qwen-test", "created_at": "2026-01-02T03:04:05.678901Z", '
        b'"message": {"role": "assistant", "content": ""}, "done": true, "done_reason": "stop", '
        b'"total_duration": 0, "load_duration": 0, "prompt_eval_count": 3, "prompt_eval_cached_count": 0, '
        b'"prompt_eval_duration": 10, "eval_count": 5, "eval_duration": 20}\n'
    ), {'content_type': 'application/x-ndjson'}),
    'chat-openai-complete': (200, (
        b'{"id": "chatcmpl-00000000000000000000000000000000", "object": "chat.completion", '
        b'"created": 1700000000, "model": "qwen-test", "system_fingerprint": "fp_ollama", '
        b'"choices": [{"index": 0, '
        b'"message": {"role": "assistant", "content": "ab"}, "finish_reason": "stop"}], '
        b'"usage": {"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8, '
        b'"prompt_tokens_details": {"cached_tokens": 0}}}'
    ), None),
    'chat-openai-stream': (200, (
        b'data: {"id": "chatcmpl-00000000000000000000000000000000", "object": "chat.completion.chunk", '
        b'"created": 1700000000, "model": "qwen-test", "system_fingerprint": "fp_ollama", '
        b'"choices": [{"index": 0, "delta": {"content": "a", '
        b'"role": "assistant"}, "finish_reason": null}]}\n'
        b'\n'
        b'data: {"id": "chatcmpl-00000000000000000000000000000000", "object": "chat.completion.chunk", '
        b'"created": 1700000000, "model": "qwen-test", "system_fingerprint": "fp_ollama", '
        b'"choices": [{"index": 0, "delta": {"content": "b"}, '
        b'"finish_reason": null}]}\n'
        b'\n'
        b'data: {"id": "chatcmpl-00000000000000000000000000000000", "object": "chat.completion.chunk", '
        b'"created": 1700000000, "model": "qwen-test", "system_fingerprint": "fp_ollama", '
        b'"choices": [{"index": 0, "delta": {}, '
        b'"finish_reason": "stop"}]}\n'
        b'\n'
        b'data: [DONE]\n'
        b'\n'
    ), {'mimetype': 'text/event-stream'}),
    'generate-ollama-complete': (200, (
        b'{"model": "qwen-test", "created_at": "2026-01-02T03:04:05.678901Z", "response": "ab", '
        b'"done_reason": "stop", "done": true, "total_duration": 0, "load_duration": 0, '
        b'"prompt_eval_count": 3, "prompt_eval_cached_count": 0, "prompt_eval_duration": 10, '
        b'"eval_count": 5, "eval_duration": 20, '
        b'"context": []}'
    ), None),
    'generate-ollama-stream': (200, (
        b'{"model": "qwen-test", "created_at": "2026-01-02T03:04:05.678901Z", "response": "a", '
        b'"done": false}\n'
        b'{"model": "qwen-test", "created_at": "2026-01-02T03:04:05.678901Z", "response": "b", '
        b'"done": false}\n'
        b'{"model": "qwen-test", "created_at": "2026-01-02T03:04:05.678901Z", "response": "", '
        b'"done": true, "done_reason": "stop", "total_duration": 0, "load_duration": 0, '
        b'"prompt_eval_count": 3, "prompt_eval_cached_count": 0, "prompt_eval_duration": 10, '
        b'"eval_count": 5, "eval_duration": 20}\n'
    ), {'content_type': 'application/x-ndjson'}),
    'generate-openai-complete': (200, (
        b'{"id": "cmpl-00000000000000000000000000000000", "object": "text_completion", '
        b'"created": 1700000000, "model": "qwen-test", "system_fingerprint": "fp_ollama", '
        b'"choices": [{"text": "ab", "index": 0, '
        b'"logprobs": null, "finish_reason": "stop"}], "usage": {"prompt_tokens": 3, '
        b'"completion_tokens": 5, "total_tokens": 8, "prompt_tokens_details": {"cached_tokens": 0}}}'
    ), None),
    'generate-openai-stream': (200, (
        b'data: {"id": "cmpl-00000000000000000000000000000000", "object": "text_completion", '
        b'"created": 1700000000, "model": "qwen-test", "system_fingerprint": "fp_ollama", '
        b'"choices": [{"text": "a", "index": 0, '
        b'"logprobs": null, "finish_reason": null}]}\n'
        b'\n'
        b'data: {"id": "cmpl-00000000000000000000000000000000", "object": "text_completion", '
        b'"created": 1700000000, "model": "qwen-test", "system_fingerprint": "fp_ollama", '
        b'"choices": [{"text": "b", "index": 0, '
        b'"logprobs": null, "finish_reason": null}]}\n'
        b'\n'
        b'data: {"id": "cmpl-00000000000000000000000000000000", "object": "text_completion", '
        b'"created": 1700000000, "model": "qwen-test", "system_fingerprint": "fp_ollama", '
        b'"choices": [{"text": "", "index": 0, '
        b'"logprobs": null, "finish_reason": "stop"}]}\n'
        b'\n'
        b'data: [DONE]\n'
        b'\n'
    ), {'mimetype': 'text/event-stream'}),
    'embed-ollama-complete': (200, (
        b'{"model": "qwen-test", "embeddings": [[0.6, 0.8]], "total_duration": 0, '
        b'"load_duration": 0, "prompt_eval_count": 3}'
    ), None),
    'embed-openai-complete': (200, (
        b'{"object": "list", "data": [{"object": "embedding", "embedding": [0.6, 0.8], "index": 0}], '
        b'"model": "qwen-test", "usage": {"prompt_tokens": 3, "total_tokens": 3}}'
    ), None),
}

CASES = [(endpoint, api, stream) for endpoint in ("chat", "generate") for api in ("ollama", "openai")
         for stream in (False, True)] + [("embed", api, False) for api in ("ollama", "openai")]


def _case_id(endpoint, api, stream):
    return f"{endpoint}-{api}-{'stream' if stream else 'complete'}"


@pytest.mark.parametrize("endpoint, api, stream", CASES, ids=[_case_id(*case) for case in CASES])
def test_route_answers_as_on_main(monkeypatch, tmp_path, caplog, endpoint, api, stream):
    caplog.set_level(logging.INFO, logger="rkllama.request")
    worker = EmbedWorker(vector=(3.0, 4.0)) if endpoint == "embed" else ScriptedManager(["a", "b"], "finished")
    server, wrapped = _route(monkeypatch, tmp_path, worker)
    route, api_path, openai_path = ROUTES[endpoint]
    monkeypatch.setattr(server, "request", FakeRequest(openai_path if api == "openai" else api_path,
                                                       _request(endpoint, stream)))

    status, body, kwargs, outer_body = _answer(getattr(server, route)())

    assert (status, body, kwargs) == GOLDEN[_case_id(endpoint, api, stream)]
    if api == "openai" and stream:
        assert len(wrapped) == 1 and outer_body is wrapped[0], "a /v1 stream goes out through stream_with_context"
    else:
        assert wrapped == [], "only a /v1 stream goes through stream_with_context"
    start, _ = one_start_and_one_end(caplog)
    assert (start["endpoint"], start["api"], start["model"]) == (endpoint, api, MODEL)


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "stream"])
@pytest.mark.parametrize("endpoint", ["chat", "generate"])
def test_created_at_is_utc_on_a_server_in_another_time_zone(monkeypatch, tmp_path, summer_offset, endpoint, stream):
    server, _ = _route(monkeypatch, tmp_path, ScriptedManager(["a", "b"], "finished"))
    function, path, _ = ROUTES[endpoint]
    monkeypatch.setattr(server, "request", FakeRequest(path, _request(endpoint, stream)))
    _, body, _, _ = _answer(getattr(server, function)())
    lines = [json.loads(line)["created_at"] for line in body.splitlines()]
    assert lines == ["2026-01-02T03:04:05.678901Z"] * (3 if stream else 1)


@pytest.mark.parametrize("endpoint", ["chat", "generate"])
def test_an_api_request_without_stream_gets_a_stream(monkeypatch, tmp_path, endpoint):
    """Ollama docs/api.md: "stream": false turns the stream off."""
    server, _ = _route(monkeypatch, tmp_path, ScriptedManager(["a", "b"], "finished"))
    function, path, _ = ROUTES[endpoint]
    body = _request(endpoint, True)
    del body["stream"]
    monkeypatch.setattr(server, "request", FakeRequest(path, body))
    status, answer, _, _ = _answer(getattr(server, function)())
    assert status == 200
    assert [json.loads(line)["done"] for line in answer.splitlines()] == [False, False, True]


@pytest.mark.parametrize("endpoint", ["chat", "generate"])
def test_a_v1_request_without_stream_gets_one_json_object(monkeypatch, tmp_path, endpoint):
    """OpenAI openapi.yaml, CreateChatCompletionRequest and CreateCompletionRequest: the default is false."""
    server, _ = _route(monkeypatch, tmp_path, ScriptedManager(["a", "b"], "finished"))
    function, _, path = ROUTES[endpoint]
    body = _request(endpoint, True)
    del body["stream"]
    monkeypatch.setattr(server, "request", FakeRequest(path, body))
    status, answer, _, _ = _answer(getattr(server, function)())
    assert (status, json.loads(answer)["choices"][0]["finish_reason"]) == (200, "stop")


@pytest.mark.parametrize("endpoint", ["chat", "generate"])
def test_v1_stream_whose_client_left_before_the_first_token_answers_499_unconverted(
        monkeypatch, tmp_path, caplog, endpoint):
    caplog.set_level(logging.INFO, logger="rkllama.request")
    server, wrapped = _route(monkeypatch, tmp_path, ScriptedManager([], "timeout"), client_gone=True)
    route, _, openai_path = ROUTES[endpoint]
    monkeypatch.setattr(server, "request", FakeRequest(openai_path, _request(endpoint, True)))

    result = getattr(server, route)()

    assert isinstance(result, tuple), "the 499 is the handler's (response, status) as it is"
    status, body, kwargs, _ = _answer(result)
    assert (status, body, kwargs) == (499, b'{"error": "The client disconnected before the first token."}', None)
    assert wrapped == []
    start, end = one_start_and_one_end(caplog)
    assert (start["endpoint"], start["api"], end["outcome"]) == (endpoint, "openai", "client gone")


@pytest.mark.parametrize("endpoint, prefix, obj", [("chat", "chatcmpl-", "chat.completion.chunk"),
                                                   ("generate", "cmpl-", "text_completion")])
def test_one_id_and_created_per_v1_stream(monkeypatch, tmp_path, endpoint, prefix, obj):
    server, _ = _route(monkeypatch, tmp_path, ScriptedManager(["a", "b"], "finished"))
    clock = itertools.count(1700000000)
    # One second later on each call, so that a timestamp per chunk shows
    monkeypatch.setattr(time, "time", lambda: float(next(clock)))
    route, _, openai_path = ROUTES[endpoint]
    monkeypatch.setattr(server, "request", FakeRequest(openai_path, {
        **_request(endpoint, True), "stream_options": {"include_usage": True}}))

    _, body, _, _ = _answer(getattr(server, route)())

    chunks = [json.loads(event[len("data: "):]) for event in body.decode().split("\n\n")
              if event.startswith("data: {")]
    assert len(chunks) == 4
    assert len({chunk["id"] for chunk in chunks}) == 1 and chunks[0]["id"].startswith(prefix)
    assert len({chunk["created"] for chunk in chunks}) == 1
    assert {chunk["object"] for chunk in chunks} == {obj}
    if endpoint == "generate":
        assert all("logprobs" in choice for chunk in chunks for choice in chunk["choices"])


class EmbedWorker(EmbeddingManager):
    def __init__(self, vector=(0.1, 0.2), **kwargs):
        super().__init__([], "finished", **kwargs)
        self.vector = vector
        self.texts = []

    def embedding(self, model_name, text, prompt_cache_file, options, **kwargs):
        self.texts.append(text)
        self.options = options
        pipe = super().embedding(model_name, text, prompt_cache_file, options, **kwargs)
        pipe.recv = lambda: {"embedding": types.SimpleNamespace(tolist=lambda: list(self.vector)), "num_tokens": 3}
        return pipe


def _embed(monkeypatch, tmp_path, path, fields, worker_class=EmbedWorker, **worker):
    worker = worker_class(**worker)
    server, _ = _route(monkeypatch, tmp_path, worker)
    monkeypatch.setattr(server, "request", FakeRequest(path, {"model": MODEL, **fields}))
    return server, worker


def _assert_400_before_the_load(monkeypatch, server, worker, body, param):
    looked_up = []
    monkeypatch.setattr(server, "get_model_full_options", lambda *args: looked_up.append(args))

    with pytest.raises(server.ApiError) as info:
        server.embeddings_ollama()

    response, status = server.handle_api_error(info.value)
    assert (status, json.loads(response.response)) == (400, body)
    assert (info.value.type, info.value.param) == ("invalid_request_error", param)
    assert (looked_up, worker.loads) == ([], [])


@pytest.mark.parametrize("path, text", [("/api/embed", {"input": "a"}), ("/api/embeddings", {"prompt": "a"}),
                                        ("/v1/embeddings", {"input": "a"})])
def test_embed_passes_the_options_of_the_request_on(monkeypatch, tmp_path, path, text):
    server, worker = _embed(monkeypatch, tmp_path, path, {"options": {"num_ctx": 512}, **text})
    server.embeddings_ollama()
    assert worker.options == {"num_ctx": 512}


@pytest.mark.parametrize("text", [[1212, 318], [[1212], [318]], ["a", 5], 5, 0, False, {}, {"text": "a"}],
                         ids=["token-ids", "token-id-lists", "mixed-list", "number", "zero", "bool", "empty-object",
                              "object"])
@pytest.mark.parametrize("path, field, body", [
    ("/api/embed", "input", {"error": "invalid input type"}),
    ("/api/embeddings", "prompt", {"error": "prompt must be a string"}),
    ("/v1/embeddings", "input", {"error": {"message": "invalid input type", "type": "invalid_request_error",
                                           "param": "input", "code": None}}),
], ids=["ollama", "legacy", "openai"])
def test_embed_input_that_is_no_text_is_400_before_the_load(monkeypatch, tmp_path, path, field, body, text):
    """OpenAI accepts token ids (openapi.yaml, CreateEmbeddingRequest). rkllama follows Ollama, which
    does not (server/routes.go, EmbedHandler). Ollama accepts an object with a text as the
    `input`, rkllama does not."""
    server, worker = _embed(monkeypatch, tmp_path, path, {field: text})
    _assert_400_before_the_load(monkeypatch, server, worker, body, field)


@pytest.mark.parametrize("prompt", [["a", "b"], []], ids=["texts", "empty-list"])
def test_legacy_embed_prompt_that_is_a_list_is_400_before_the_load(monkeypatch, tmp_path, prompt):
    """The prompt is one text (Ollama api/types.go, EmbeddingRequest). /api/embed takes both lists."""
    server, worker = _embed(monkeypatch, tmp_path, "/api/embeddings", {"prompt": prompt})
    _assert_400_before_the_load(monkeypatch, server, worker, {"error": "prompt must be a string"}, "prompt")


@pytest.mark.parametrize("fields", [{"prompt": "a"}, {"input": None}, {"input": []}],
                         ids=["only-prompt", "null", "empty-list"])
def test_v1_embed_without_input_is_400_before_the_load(monkeypatch, tmp_path, fields):
    """Ollama middleware/openai.go, EmbeddingsMiddleware."""
    server, worker = _embed(monkeypatch, tmp_path, "/v1/embeddings", fields)
    _assert_400_before_the_load(monkeypatch, server, worker, {"error": {
        "message": "invalid input", "type": "invalid_request_error", "param": "input", "code": None}}, "input")


@pytest.mark.parametrize("path, vectors", [("/api/embed", "embeddings"), ("/v1/embeddings", "data")],
                         ids=["ollama", "openai"])
def test_embed_input_that_is_a_list_of_texts_gives_one_vector_per_text(monkeypatch, tmp_path, path, vectors):
    server, worker = _embed(monkeypatch, tmp_path, path, {"input": ["a", "b"]})
    status, body, _, _ = _answer(server.embeddings_ollama())
    assert (status, len(json.loads(body)[vectors]), len(worker.loads)) == (200, 2, 1)


@pytest.mark.parametrize("path, fields, empty", [
    ("/api/embed", {"prompt": "a"}, {"model": MODEL, "embeddings": []}),
    ("/api/embed", {"input": None}, {"model": MODEL, "embeddings": []}),
    ("/api/embed", {"input": ""}, {"model": MODEL, "embeddings": []}),
    ("/api/embed", {"input": []}, {"model": MODEL, "embeddings": []}),
    ("/api/embed", {"dimensions": 2}, {"model": MODEL, "embeddings": []}),
    ("/api/embeddings", {"input": "a"}, {"embedding": []}),
    ("/api/embeddings", {"prompt": None}, {"embedding": []}),
    ("/api/embeddings", {"prompt": ""}, {"embedding": []}),
], ids=["embed-only-prompt", "embed-null", "embed-empty", "embed-empty-list", "embed-only-dimensions",
        "legacy-only-input", "legacy-null", "legacy-empty"])
def test_embed_without_its_own_text_only_loads_the_model(monkeypatch, tmp_path, caplog, path, fields, empty):
    caplog.set_level(logging.INFO, logger="rkllama.request")
    server, worker = _embed(monkeypatch, tmp_path, path, fields)
    status, body, _, _ = _answer(server.embeddings_ollama())
    assert (status, json.loads(body)) == (200, empty)
    assert (len(worker.loads), worker.ended, worker.texts) == (1, 1, [])
    _, end = one_start_and_one_end(caplog)
    assert (end["outcome"], end["tokens"]) == ("finished", "0")


@pytest.mark.parametrize("path, fields, texts", [
    ("/api/embed", {"input": [""]}, [""]),
    ("/v1/embeddings", {"input": ""}, [""]),
    ("/api/embed", {"input": ["a", ""]}, ["a", ""]),
    ("/v1/embeddings", {"input": ["a", ""]}, ["a", ""]),
    ("/api/embed", {"input": " "}, [" "]),
    ("/v1/embeddings", {"input": " "}, [" "]),
    ("/api/embeddings", {"prompt": " "}, [" "]),
], ids=["embed-empty-in-list", "v1-empty", "embed-text-and-empty", "v1-text-and-empty", "embed-space", "v1-space",
        "legacy-space"])
def test_an_empty_or_blank_text_is_embedded_unchanged(monkeypatch, tmp_path, path, fields, texts):
    """The client matches the vectors to its texts by their position, so no text can be left out."""
    server, worker = _embed(monkeypatch, tmp_path, path, fields)
    status, body, _, _ = _answer(server.embeddings_ollama())
    body = json.loads(body)
    vectors = [body["embedding"]] if path == "/api/embeddings" else body.get("embeddings", body.get("data"))
    assert (status, worker.texts, len(vectors)) == (200, texts, len(texts))


def test_legacy_embed_reads_the_prompt_and_answers_only_its_vector(monkeypatch, tmp_path):
    server, worker = _embed(monkeypatch, tmp_path, "/api/embeddings", {"prompt": "a", "input": "ignored"})
    status, body, _, _ = _answer(server.embeddings_ollama())
    assert (status, body, worker.texts) == (200, b'{"embedding": [0.1, 0.2]}', ["a"])


@pytest.mark.parametrize("path, field", [("/api/embed", "input"), ("/api/embeddings", "prompt"),
                                         ("/v1/embeddings", "input")], ids=["ollama", "legacy", "openai"])
@pytest.mark.parametrize("truncate", [{}, {"truncate": None}, {"truncate": False}], ids=["default", "null", "off"])
def test_every_embed_route_applies_truncate(monkeypatch, tmp_path, path, field, truncate):
    server, worker = _embed(monkeypatch, tmp_path, path, {field: "a b", **truncate}, context_length=3)
    # sys.modules has a stub of server_utils with the real handler classes (_route). The constant is in
    # the real module, which the test can reach only through the globals of a handler method
    handler = sys.modules["rkllama.api.server_utils"].EmbedEndpointHandler
    monkeypatch.setitem(handler.handle_complete.__func__.__globals__, "EMBED_TEMPLATE_MARGIN", 2)
    monkeypatch.setattr(handler, "get_tokenizer", staticmethod(lambda model_name: WordTokenizer()))
    if truncate.get("truncate") is None:
        status, _, _, _ = _answer(server.embeddings_ollama())
        assert (status, worker.texts) == (200, ["a"])
        return
    with pytest.raises(server.ApiError) as info:
        server.embeddings_ollama()
    assert (info.value.status, worker.texts) == (400, [])
    assert "2 tokens" in info.value.message


@pytest.mark.parametrize("path, field", [("/api/embed", "input"), ("/api/embeddings", "prompt"),
                                         ("/v1/embeddings", "input")], ids=["ollama", "legacy", "openai"])
def test_embed_truncate_that_is_no_boolean_is_400_before_the_load(monkeypatch, tmp_path, path, field):
    server, worker = _embed(monkeypatch, tmp_path, path, {})
    for truncate in ("false", 0, 1, []):
        monkeypatch.setattr(server, "request", FakeRequest(path, {"model": MODEL, field: "a", "truncate": truncate}))
        _assert_400_before_the_load(monkeypatch, server, worker,
                                    _error_body(path, "truncate must be a boolean", "truncate"), "truncate")


VECTOR = (4.0, -3.0, 12.0)
UNIT_VECTOR = (4 / 13, -3 / 13, 12 / 13)
V1_AND_EMBED = pytest.mark.parametrize("path", ["/api/embed", "/v1/embeddings"], ids=["ollama", "openai"])


def _vectors(server, path):
    status, body, _, _ = _answer(server.embeddings_ollama())
    assert status == 200
    body = json.loads(body)
    if path == "/api/embeddings":
        return [body["embedding"]]
    return body["embeddings"] if path == "/api/embed" else [item["embedding"] for item in body["data"]]


def _close(vector, expected):
    """pytest.approx does not work with the numpy stub of _route."""
    return len(vector) == len(expected) and all(math.isclose(*pair, abs_tol=1e-6) for pair in zip(vector, expected))


def _error_body(path, message, param):
    if not path.startswith("/v1/"):
        return {"error": message}
    return {"error": {"message": message, "type": "invalid_request_error", "param": param, "code": None}}


@pytest.mark.parametrize("encoding_format", ["base64", "BASE64"])
def test_v1_embed_base64_is_little_endian_float32(monkeypatch, tmp_path, encoding_format):
    vector = (0.5, -0.5, 0.5, -0.5)     # the length is 1, and each value is exactly a float32
    server, _ = _embed(monkeypatch, tmp_path, "/v1/embeddings", {"input": "a", "encoding_format": encoding_format},
                       vector=vector)
    [encoded] = _vectors(server, "/v1/embeddings")
    assert struct.unpack("<4f", base64.b64decode(encoded, validate=True)) == vector


@pytest.mark.parametrize("encoding_format", [None, "", "float", "Float"], ids=["null", "empty", "float", "mixed-case"])
def test_v1_embed_float_is_a_list_of_numbers(monkeypatch, tmp_path, encoding_format):
    server, _ = _embed(monkeypatch, tmp_path, "/v1/embeddings", {"input": "a", "encoding_format": encoding_format},
                       vector=VECTOR)
    [vector] = _vectors(server, "/v1/embeddings")
    assert _close(vector, UNIT_VECTOR), vector


@pytest.mark.parametrize("text", [{"input": "a"}, {}], ids=["text", "no-text"])
@pytest.mark.parametrize("encoding_format, message", [
    ("Hex", "Invalid value for 'encoding_format' = Hex. Supported values: ['float', 'base64']."),
    (0, "encoding_format must be a string"),
    (["base64"], "encoding_format must be a string"),
], ids=["unknown", "number", "list"])
def test_v1_embed_bad_encoding_format_is_400_before_the_load(monkeypatch, tmp_path, encoding_format, message, text):
    """Also without text, because Ollama checks this field before the input (middleware/openai.go,
    EmbeddingsMiddleware)."""
    server, worker = _embed(monkeypatch, tmp_path, "/v1/embeddings", {"encoding_format": encoding_format, **text})
    _assert_400_before_the_load(monkeypatch, server, worker,
                                _error_body("/v1/embeddings", message, "encoding_format"), "encoding_format")


@pytest.mark.parametrize("text", [{"input": "a"}, {}], ids=["text", "no-text"])
@pytest.mark.parametrize("dimensions", [True, False, 2.0, "2", [2]], ids=["true", "false", "float", "string", "list"])
@V1_AND_EMBED
def test_embed_dimensions_that_are_no_integer_are_400_before_the_load(monkeypatch, tmp_path, path, dimensions, text):
    server, worker = _embed(monkeypatch, tmp_path, path, {"dimensions": dimensions, **text})
    _assert_400_before_the_load(monkeypatch, server, worker,
                                _error_body(path, "dimensions must be an integer", "dimensions"), "dimensions")


@V1_AND_EMBED
def test_embed_dimensions_outside_64_bits_are_400_before_the_load(monkeypatch, tmp_path, path):
    server, worker = _embed(monkeypatch, tmp_path, path, {})
    for dimensions in (2 ** 63, -2 ** 63 - 1):
        monkeypatch.setattr(server, "request", FakeRequest(path, {"model": MODEL, "input": "a", "dimensions": dimensions}))
        _assert_400_before_the_load(monkeypatch, server, worker,
                                    _error_body(path, "dimensions must fit into 64 bits", "dimensions"), "dimensions")


@pytest.mark.parametrize("dimensions, vector, answer", [
    (None, VECTOR, UNIT_VECTOR),
    (0, VECTOR, UNIT_VECTOR),
    (-2 ** 63, VECTOR, UNIT_VECTOR),
    (3, VECTOR, UNIT_VECTOR),
    (2, VECTOR, (0.8, -0.6)),
    (1, VECTOR, (1.0,)),
    (2, (0.0, 0.0, 5.0), (0.0, 0.0)),
    (0, (0.0, 0.0), (0.0, 0.0)),
], ids=["null", "zero", "lowest", "full-length", "cut", "cut-to-one", "cut-to-zeros", "zeros"])
@V1_AND_EMBED
def test_embed_scales_every_vector_after_the_cut_of_dimensions(monkeypatch, tmp_path, path, dimensions, vector, answer):
    server, _ = _embed(monkeypatch, tmp_path, path, {"input": "a", "dimensions": dimensions}, vector=vector)
    [vector] = _vectors(server, path)
    assert _close(vector, answer), vector


@V1_AND_EMBED
def test_embed_dimensions_above_the_length_are_400_after_the_first_vector(monkeypatch, tmp_path, caplog, path):
    caplog.set_level(logging.INFO, logger="rkllama.request")
    server, worker = _embed(monkeypatch, tmp_path, path, {"input": ["a", "b"], "dimensions": 2 ** 63 - 1},
                            vector=VECTOR)
    with pytest.raises(server.ApiError) as info:
        server.embeddings_ollama()
    response, status = server.handle_api_error(info.value)
    message = "dimensions 9223372036854775807 exceeds embedding length 3"
    assert (status, json.loads(response.response)) == (400, _error_body(path, message, "dimensions"))
    assert (worker.texts, worker.ended) == (["a"], 1)
    _, end = one_start_and_one_end(caplog)
    assert (end["outcome"], end["tokens"]) == ("error", "3")
    assert [record.levelname for record in caplog.records if message in record.getMessage()] == ["ERROR"]


def test_v1_embed_dimensions_and_base64_apply_to_every_vector(monkeypatch, tmp_path):
    server, _ = _embed(monkeypatch, tmp_path, "/v1/embeddings",
                       {"input": ["a", "b"], "dimensions": 2, "encoding_format": "base64"}, vector=VECTOR)
    vectors = [struct.unpack("<2f", base64.b64decode(vector)) for vector in _vectors(server, "/v1/embeddings")]
    assert len(vectors) == 2 and all(_close(vector, (0.8, -0.6)) for vector in vectors), vectors


@pytest.mark.parametrize("path, fields", [
    ("/api/embed", {"input": "a", "encoding_format": "base64"}),
    ("/api/embed", {"input": "a", "encoding_format": 5}),
    ("/api/embeddings", {"prompt": "a", "encoding_format": "base64", "dimensions": 2}),
    ("/api/embeddings", {"prompt": "a", "encoding_format": 5, "dimensions": "2"}),
], ids=["embed-base64", "embed-bad", "legacy-both", "legacy-bad"])
def test_a_route_ignores_the_embed_fields_it_does_not_read(monkeypatch, tmp_path, path, fields):
    """Ollama api/types.go: EmbedRequest has no encoding_format, EmbeddingRequest has neither."""
    server, _ = _embed(monkeypatch, tmp_path, path, fields, vector=VECTOR)
    [vector] = _vectors(server, path)
    assert _close(vector, VECTOR if path == "/api/embeddings" else UNIT_VECTOR), vector


@pytest.mark.parametrize("path, fields, status", [
    ("/api/embed", {"input": "a", "normalize": False}, 400),
    ("/v1/embeddings", {"input": "a", "normalize": False}, 400),
    ("/api/embeddings", {"prompt": "a", "normalize": True}, 500),
], ids=["ollama", "openai", "legacy"])
def test_the_route_sets_the_scaling_and_refuses_nan_and_inf(monkeypatch, tmp_path, caplog, path, fields, status):
    """``normalize`` is not a field of any route, so the value of the client has no effect."""
    caplog.set_level(logging.INFO, logger="rkllama.request")
    server, worker = _embed(monkeypatch, tmp_path, path, fields, vector=(3.0, 4.0))
    assert _vectors(server, path) == [[3.0, 4.0] if path == "/api/embeddings" else [0.6, 0.8]]
    for value in ("nan", "inf", "-inf"):
        worker.vector = (3.0, float(value))
        caplog.clear()
        with pytest.raises(server.ApiError) as info:
            server.embeddings_ollama()
        response, code = server.handle_api_error(info.value)
        message = "embedding contains NaN or Inf values"
        assert (code, json.loads(response.response)) == (status, _error_body(path, message, None))
        _, end = one_start_and_one_end(caplog)
        assert (end["outcome"], end["tokens"]) == ("error", "3")
