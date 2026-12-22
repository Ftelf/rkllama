"""
Route-level characterization of the rkllm answers (issue #71).

What a client gets from the chat, generate and embed routes of server.py, on /api and /v1,
stream and non-stream, pinned byte for byte before the OpenAI conversion moves out of the
endpoint handlers (server_utils.py) into the routes. The refactor must not change this file.
Issue #76 changed the two /v1 stream answers on purpose: one id per stream, and
/v1/completions streams completion chunks (cmpl-, text_completion, logprobs).

The REAL route runs (server.py on the stubbed-import harness of test_gguf_proxy_busy.py)
and calls the REAL endpoint handlers (server_utils.py, harness of test_tool_calls.py) with
the REAL format_utils.py behind both; only the model worker is a scripted pipe
(test_request_log.py). A server name that is the format_utils stub's object is replaced by
the real function of that name, so a converter the routes import later is real here too.
Clock and ids are frozen (server_utils.datetime, time.time, uuid.uuid4), so the bytes are
the same on every run.

Per case: the status, the exact body bytes, how the outer Response was built (mimetype /
content_type), whether stream_with_context wrapped the body (only on /v1 streams) and the
request log start line (endpoint, api=ollama on /api, api=openai on /v1). The bytes are
those of the harness jsonify (json.dumps), not of Flask's: the same serializer runs before
and after the refactor, so equal bytes mean equal answers.
"""
import base64
import datetime
import itertools
import json
import logging
import struct
import sys
import time
import types
import uuid

import pytest

from test_embed_over_context import WordTokenizer
from test_gguf_proxy_busy import FakeManager, FakeRequest, _load_server
from test_request_log import EmbeddingManager, ScriptedManager, one_start_and_one_end
from test_tool_calls import _server_utils

MODEL = "qwen-test"


class FixedNow:
    @staticmethod
    def now():
        return datetime.datetime(2026, 1, 2, 3, 4, 5, 678901)


class RecordedResponse:
    """flask.Response stand-in that keeps how it was built."""
    def __init__(self, response=None, status=None, mimetype=None, content_type=None, **kwargs):
        self.response = response
        self.headers = {}
        built = dict(status=status, mimetype=mimetype, content_type=content_type, **kwargs)
        self.kwargs = {key: value for key, value in built.items() if value is not None}

    def get_data(self):
        return self.response


class WithContext:
    """What the stand-in stream_with_context returns: the wrapped generator, marked."""
    def __init__(self, generator):
        self.generator = generator

    def __iter__(self):
        return iter(self.generator)


def _route(monkeypatch, tmp_path, worker, client_gone=False):
    """server.py with the REAL handlers and converters; ``worker`` is the handlers' manager.
    Returns (server, the list stream_with_context records its wrappers in).

    The handlers and the server each get their own ``rkllama.api.variables`` stub (the handlers'
    from ``_server_utils``, the server's from ``_load_server``). Since issue #162 that module
    holds only ``worker_manager_rkllm`` and the two stubs share no state; their values differ on
    purpose: ``worker`` for the handlers, ``FakeManager()`` for the server (issue #161 (c))."""
    sm = _server_utils(monkeypatch, [])
    fu = sys.modules["rkllama.api.format_utils"]     # the REAL format_utils behind server_utils
    sys.modules["rkllama.api.variables"].worker_manager_rkllm = worker
    monkeypatch.setattr(sm, "datetime", types.SimpleNamespace(datetime=FixedNow))
    monkeypatch.setattr(sm.time, "time", lambda: 1700000000.0)
    ids = itertools.count()
    monkeypatch.setattr(fu.uuid, "uuid4", lambda: uuid.UUID(int=next(ids)))
    if client_gone:
        # The client left while the stream waited for its first token (test_api_errors.py)
        monkeypatch.setattr(sm, "_client_socket", lambda: object())
        monkeypatch.setattr(sm, "_peer_closed", lambda sock: True)

    server = _load_server(monkeypatch, tmp_path, FakeManager())
    stub_server_utils = sys.modules["rkllama.api.server_utils"]
    for name in ("ChatEndpointHandler", "GenerateEndpointHandler", "EmbedEndpointHandler"):
        monkeypatch.setattr(stub_server_utils, name, getattr(sm, name), raising=False)
    stub_format_utils = sys.modules["rkllama.api.format_utils"]
    for name, value in vars(stub_format_utils).items():
        if not name.startswith("__") and name in vars(server) and getattr(server, name) is value:
            monkeypatch.setattr(server, name, getattr(fu, name))
    # As in production, the route and the handlers share one ApiError and one jsonify
    monkeypatch.setattr(server, "ApiError", sm.ApiError)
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
    """(status, body bytes, outer Response kwargs or None, outer body) of a route's answer."""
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


# The answers on main 584ea37, before the refactor (issue #71); chat-openai-stream and
# generate-openai-stream as fixed by issue #76
GOLDEN = {
    'chat-ollama-complete': (200, (
        b'{"model": "qwen-test", "created_at": "2026-01-02T03:04:05.678901Z", '
        b'"message": {"role": "assistant", "content": "ab"}, "done_reason": "stop", "done": true, '
        b'"total_duration": 0, "load_duration": 100000000, "prompt_eval_count": 7, '
        b'"prompt_eval_duration": 10, "eval_count": 5, "eval_duration": 20}'
    ), None),
    'chat-ollama-stream': (200, (
        b'{"model": "qwen-test", "created_at": "2026-01-02T03:04:05.678901Z", '
        b'"message": {"role": "assistant", "content": "a"}, "done": false}\n'
        b'{"model": "qwen-test", "created_at": "2026-01-02T03:04:05.678901Z", '
        b'"message": {"role": "assistant", "content": "b"}, "done": false}\n'
        b'{"model": "qwen-test", "created_at": "2026-01-02T03:04:05.678901Z", '
        b'"message": {"role": "assistant", "content": ""}, "done": true, "done_reason": "stop", '
        b'"total_duration": 0, "load_duration": 100000000, "prompt_eval_count": 7, '
        b'"prompt_eval_duration": 10, "eval_count": 5, "eval_duration": 20}\n'
    ), {'content_type': 'application/x-ndjson'}),
    'chat-openai-complete': (200, (
        b'{"id": "chatcmpl-00000000000000000000000000000000", "object": "chat.completion", '
        b'"created": 1700000000, "model": "qwen-test", "choices": [{"index": 0, '
        b'"message": {"role": "assistant", "content": "ab"}, "finish_reason": "stop"}], '
        b'"usage": {"prompt_tokens": 7, "completion_tokens": 5, "total_tokens": 12, '
        b'"tokens_per_second": 250000000.0, "prompt_eval_duration": 0.0, "eval_duration": 0.0, '
        b'"total_duration": 0, "load_duration": 0.1}}'
    ), None),
    'chat-openai-stream': (200, (
        b'data: {"id": "chatcmpl-00000000000000000000000000000000", "object": "chat.completion.chunk", '
        b'"created": 1700000000, "model": "qwen-test", "choices": [{"index": 0, "delta": {"content": "a", '
        b'"role": "assistant"}, "finish_reason": null}]}\n'
        b'\n'
        b'data: {"id": "chatcmpl-00000000000000000000000000000000", "object": "chat.completion.chunk", '
        b'"created": 1700000000, "model": "qwen-test", "choices": [{"index": 0, "delta": {"content": "b", '
        b'"role": "assistant"}, "finish_reason": null}]}\n'
        b'\n'
        b'data: {"id": "chatcmpl-00000000000000000000000000000000", "object": "chat.completion.chunk", '
        b'"created": 1700000000, "model": "qwen-test", "choices": [{"index": 0, "delta": {"content": "", '
        b'"role": "assistant"}, "finish_reason": "stop"}]}\n'
        b'\n'
        b'data: {"id": "chatcmpl-00000000000000000000000000000000", "object": "chat.completion.chunk", '
        b'"created": 1700000000, "model": "qwen-test", "choices": [], "usage": {"prompt_tokens": 7, '
        b'"completion_tokens": 5, "total_tokens": 12, "tokens_per_second": 250000000.0, '
        b'"prompt_eval_duration": 0.0, "eval_duration": 0.0, "total_duration": 0, "load_duration": 0.1}}\n'
        b'\n'
        b'data: [DONE]\n'
        b'\n'
    ), {'mimetype': 'text/event-stream'}),
    'generate-ollama-complete': (200, (
        b'{"model": "qwen-test", "created_at": "2026-01-02T03:04:05.678901Z", "response": "ab", '
        b'"done_reason": "stop", "done": true, "total_duration": 0, "load_duration": 100000000, '
        b'"prompt_eval_count": 7, "prompt_eval_duration": 10, "eval_count": 5, "eval_duration": 20, '
        b'"context": []}'
    ), None),
    'generate-ollama-stream': (200, (
        b'{"model": "qwen-test", "created_at": "2026-01-02T03:04:05.678901Z", "response": "a", '
        b'"done": false}\n'
        b'{"model": "qwen-test", "created_at": "2026-01-02T03:04:05.678901Z", "response": "b", '
        b'"done": false}\n'
        b'{"model": "qwen-test", "created_at": "2026-01-02T03:04:05.678901Z", "response": "", '
        b'"done": true, "done_reason": "stop", "total_duration": 0, "load_duration": 100000000, '
        b'"prompt_eval_count": 7, "prompt_eval_duration": 10, "eval_count": 5, "eval_duration": 20}\n'
    ), {'content_type': 'application/x-ndjson'}),
    'generate-openai-complete': (200, (
        b'{"id": "cmpl-00000000000000000000000000000000", "object": "text_completion", '
        b'"created": 1700000000, "model": "qwen-test", "choices": [{"text": "ab", "index": 0, '
        b'"logprobs": null, "finish_reason": "stop"}], "usage": {"prompt_tokens": 7, '
        b'"completion_tokens": 5, "total_tokens": 12}}'
    ), None),
    'generate-openai-stream': (200, (
        b'data: {"id": "cmpl-00000000000000000000000000000000", "object": "text_completion", '
        b'"created": 1700000000, "model": "qwen-test", "choices": [{"text": "a", "index": 0, '
        b'"logprobs": null, "finish_reason": null}]}\n'
        b'\n'
        b'data: {"id": "cmpl-00000000000000000000000000000000", "object": "text_completion", '
        b'"created": 1700000000, "model": "qwen-test", "choices": [{"text": "b", "index": 0, '
        b'"logprobs": null, "finish_reason": null}]}\n'
        b'\n'
        b'data: {"id": "cmpl-00000000000000000000000000000000", "object": "text_completion", '
        b'"created": 1700000000, "model": "qwen-test", "choices": [{"text": "", "index": 0, '
        b'"logprobs": null, "finish_reason": "stop"}]}\n'
        b'\n'
        b'data: {"id": "cmpl-00000000000000000000000000000000", "object": "text_completion", '
        b'"created": 1700000000, "model": "qwen-test", "choices": []}\n'
        b'\n'
        b'data: [DONE]\n'
        b'\n'
    ), {'mimetype': 'text/event-stream'}),
    'embed-ollama-complete': (200, (
        b'{"model": "qwen-test", "embeddings": [[0.1, 0.2]], "total_duration": 0, '
        b'"load_duration": 100000000, "prompt_eval_count": 3}'
    ), None),
    'embed-openai-complete': (200, (
        b'{"object": "list", "data": [{"object": "embedding", "embedding": [0.1, 0.2], "index": 0}], '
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
    worker = EmbeddingManager([], "finished") if endpoint == "embed" else ScriptedManager(["a", "b"], "finished")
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
    """Issue #76: every chunk of one /v1 stream has the same id and created, and
    /v1/completions streams completion chunks, not chat chunks."""
    server, _ = _route(monkeypatch, tmp_path, ScriptedManager(["a", "b"], "finished"))
    clock = itertools.count(1700000000)
    # _route froze time.time for the process; here every call is one second later,
    # so a timestamp taken per chunk shows up
    monkeypatch.setattr(time, "time", lambda: float(next(clock)))
    route, _, openai_path = ROUTES[endpoint]
    monkeypatch.setattr(server, "request", FakeRequest(openai_path, _request(endpoint, True)))

    _, body, _, _ = _answer(getattr(server, route)())

    chunks = [json.loads(event[len("data: "):]) for event in body.decode().split("\n\n")
              if event.startswith("data: {")]
    assert len(chunks) == 4
    assert len({chunk["id"] for chunk in chunks}) == 1 and chunks[0]["id"].startswith(prefix)
    assert len({chunk["created"] for chunk in chunks}) == 1
    assert {chunk["object"] for chunk in chunks} == {obj}
    if endpoint == "generate":
        assert all("logprobs" in choice for chunk in chunks for choice in chunk["choices"])


# --- embed: what each route reads and answers (issues #83, #89) ----------------------------
# Ollama v0.40.21: /api/embed and /v1/embeddings read only "input", a text or a list of texts, else
# 400 "invalid input type" (server/routes.go EmbedHandler). /api/embeddings reads only "prompt", one
# text, and answers one vector (EmbeddingsHandler). OpenAI also accepts token ids; rkllama follows
# Ollama on both APIs. Ollama also accepts objects with text, image or audio, which rkllama does not
# support ("object" below).

class EmbedWorker(EmbeddingManager):
    """Records the texts it embeds and answers ``vector`` for each."""
    def __init__(self, vector=(0.1, 0.2), **kwargs):
        super().__init__([], "finished", **kwargs)
        self.vector = vector
        self.texts = []

    def embedding(self, model_name, text, *args, **kwargs):
        self.texts.append(text)
        pipe = super().embedding(model_name, text, *args, **kwargs)
        pipe.recv = lambda: {"embedding": types.SimpleNamespace(tolist=lambda: list(self.vector)), "num_tokens": 3}
        return pipe


def _embed(monkeypatch, tmp_path, path, fields, **worker):
    """(server, worker) with an embed request of ``fields`` for a rkllm model waiting to run."""
    worker = EmbedWorker(**worker)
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
    server, worker = _embed(monkeypatch, tmp_path, path, {field: text})
    _assert_400_before_the_load(monkeypatch, server, worker, body, field)


@pytest.mark.parametrize("prompt", [["a", "b"], []], ids=["texts", "empty-list"])
def test_legacy_embed_prompt_that_is_a_list_is_400_before_the_load(monkeypatch, tmp_path, prompt):
    """The one vector of the answer has no place for a list, not even for an empty one."""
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
    """Control for the type check; one text is in test_route_answers_as_on_main."""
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
    """A dropped entry would shift every later vector to the wrong input."""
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
@pytest.mark.parametrize("truncate", [{}, {"truncate": False}], ids=["default", "off"])
def test_every_embed_route_applies_truncate(monkeypatch, tmp_path, path, field, truncate):
    """Default: cut to fit. Off: 400."""
    server, worker = _embed(monkeypatch, tmp_path, path, {field: "a b", **truncate}, context_length=3)
    handler = sys.modules["rkllama.api.server_utils"].EmbedEndpointHandler     # the real one, see _route
    monkeypatch.setitem(handler.handle_complete.__func__.__globals__, "EMBED_TEMPLATE_MARGIN", 2)     # 1 token fits
    monkeypatch.setattr(handler, "get_tokenizer", staticmethod(lambda model_name: WordTokenizer()))
    if not truncate:
        status, _, _, _ = _answer(server.embeddings_ollama())
        assert (status, worker.texts) == (200, ["a"])
        return
    with pytest.raises(server.ApiError) as info:
        server.embeddings_ollama()
    assert (info.value.status, worker.texts) == (400, [])
    assert "2 tokens" in info.value.message


# --- embed: encoding_format and dimensions (issue #113) ------------------------------------
# Ollama v0.40.21: only /v1/embeddings reads encoding_format (middleware/openai.go,
# EmbeddingsMiddleware). /api/embed and /v1/embeddings read dimensions (server/routes.go,
# EmbedHandler). The legacy /api/embeddings reads neither.

VECTOR = (4.0, -3.0, 12.0)     # not sorted, with a negative value
V1_AND_EMBED = pytest.mark.parametrize("path", ["/api/embed", "/v1/embeddings"], ids=["ollama", "openai"])


def _vectors(server, path):
    """The vectors of a 200 answer, as the route sends them."""
    status, body, _, _ = _answer(server.embeddings_ollama())
    assert status == 200
    body = json.loads(body)
    if path == "/api/embeddings":
        return [body["embedding"]]
    return body["embeddings"] if path == "/api/embed" else [item["embedding"] for item in body["data"]]


def _error_body(path, message, param):
    if path == "/api/embed":
        return {"error": message}
    return {"error": {"message": message, "type": "invalid_request_error", "param": param, "code": None}}


@pytest.mark.parametrize("encoding_format", ["base64", "BASE64"])
def test_v1_embed_base64_is_little_endian_float32(monkeypatch, tmp_path, encoding_format):
    vector = (0.10000000149011612, -2.5, 3.0)     # each one is exactly a float32
    server, _ = _embed(monkeypatch, tmp_path, "/v1/embeddings", {"input": "a", "encoding_format": encoding_format},
                       vector=vector)
    [encoded] = _vectors(server, "/v1/embeddings")
    assert struct.unpack("<3f", base64.b64decode(encoded, validate=True)) == vector


@pytest.mark.parametrize("encoding_format", [None, "", "float", "Float"], ids=["null", "empty", "float", "mixed-case"])
def test_v1_embed_float_is_a_list_of_numbers(monkeypatch, tmp_path, encoding_format):
    """A request without the field is in test_route_answers_as_on_main."""
    server, _ = _embed(monkeypatch, tmp_path, "/v1/embeddings", {"input": "a", "encoding_format": encoding_format},
                       vector=VECTOR)
    assert _vectors(server, "/v1/embeddings") == [list(VECTOR)]


@pytest.mark.parametrize("text", [{"input": "a"}, {}], ids=["text", "no-text"])
@pytest.mark.parametrize("encoding_format, message", [
    ("Hex", "Invalid value for 'encoding_format' = Hex. Supported values: ['float', 'base64']."),
    (0, "encoding_format must be a string"),
    (["base64"], "encoding_format must be a string"),
], ids=["unknown", "number", "list"])
def test_v1_embed_bad_encoding_format_is_400_before_the_load(monkeypatch, tmp_path, encoding_format, message, text):
    """Without text too: the check comes before the one of the input."""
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


@pytest.mark.parametrize("dimensions, vector, answer", [
    (None, VECTOR, VECTOR),
    (0, VECTOR, VECTOR),
    (-1, VECTOR, VECTOR),
    (3, VECTOR, VECTOR),
    (2, VECTOR, (0.8, -0.6)),
    (1, VECTOR, (1.0,)),
    (2, (0.0, 0.0, 5.0), (0.0, 0.0)),
], ids=["null", "zero", "negative", "full-length", "cut", "cut-to-one", "cut-to-zeros"])
@V1_AND_EMBED
def test_embed_dimensions_cut_the_vector_and_scale_only_a_cut_one(monkeypatch, tmp_path, path, dimensions, vector,
                                                                  answer):
    server, _ = _embed(monkeypatch, tmp_path, path, {"input": "a", "dimensions": dimensions}, vector=vector)
    assert _vectors(server, path) == [list(answer)]


@V1_AND_EMBED
def test_embed_dimensions_above_the_length_are_400_after_the_first_vector(monkeypatch, tmp_path, caplog, path):
    caplog.set_level(logging.INFO, logger="rkllama.request")
    server, worker = _embed(monkeypatch, tmp_path, path, {"input": ["a", "b"], "dimensions": 4}, vector=VECTOR)
    with pytest.raises(server.ApiError) as info:
        server.embeddings_ollama()
    response, status = server.handle_api_error(info.value)
    message = "dimensions 4 exceeds embedding length 3"
    assert (status, json.loads(response.response)) == (400, _error_body(path, message, "dimensions"))
    assert (worker.texts, worker.ended) == (["a"], 1)
    _, end = one_start_and_one_end(caplog)
    assert end["outcome"] == "error"
    assert [record.levelname for record in caplog.records if message in record.getMessage()] == ["ERROR"]


def test_v1_embed_dimensions_and_base64_apply_to_every_vector(monkeypatch, tmp_path):
    server, _ = _embed(monkeypatch, tmp_path, "/v1/embeddings",
                       {"input": ["a", "b"], "dimensions": 2, "encoding_format": "base64"}, vector=VECTOR)
    expected = base64.b64encode(struct.pack("<2f", 0.8, -0.6)).decode()
    assert _vectors(server, "/v1/embeddings") == [expected, expected]


@pytest.mark.parametrize("path, fields", [
    ("/api/embed", {"input": "a", "encoding_format": "base64"}),
    ("/api/embed", {"input": "a", "encoding_format": 5}),
    ("/api/embeddings", {"prompt": "a", "encoding_format": "base64", "dimensions": 2}),
    ("/api/embeddings", {"prompt": "a", "encoding_format": 5, "dimensions": "2"}),
], ids=["embed-base64", "embed-bad", "legacy-both", "legacy-bad"])
def test_a_route_ignores_the_embed_fields_it_does_not_read(monkeypatch, tmp_path, path, fields):
    server, _ = _embed(monkeypatch, tmp_path, path, fields, vector=VECTOR)
    assert _vectors(server, path) == [list(VECTOR)]
