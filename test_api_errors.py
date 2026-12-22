"""
Off-device tests for issue #69: errors raised in the endpoint handlers answer /v1 clients
with OpenAI's ErrorResponse, /api clients with Ollama's {"error": "..."} as before.

The handlers raise ApiError (src/rkllama/api/errors.py); one Flask error handler in
server.py (handle_api_error, registered with app.register_error_handler) picks the body
shape from the request path. Expected shapes: docs/specs openai openapi.yaml
``ErrorResponse`` / ``Error`` (message, type, param, code, all required) for /v1, and
docs/specs ollama docs/api/errors.mdx "Error messages" for /api.

- errors.py is pure: loaded by file path, tested as plain functions.
- Each error site of server_utils.py runs on the REAL module (harness of test_tool_calls.py,
  scripted pipes of test_request_log.py): the raised ApiError gives the exact body of each
  protocol, its status and headers.
- server.py runs on the stubbed-import harness of test_gguf_proxy_busy.py: the registered
  handler under a fake request path, the route catch-alls, and the .gguf proxy load.
- Issue #70: the route-level errors of server.py (missing model / input, the catch-alls,
  the .gguf proxy, /v1/models/<id>) raise ApiError too, on the same harness.
"""
import importlib.util
import inspect
import json
import logging
import os
import sys
import types

import pytest
import requests

from test_gguf_proxy_busy import ERRORS, MODEL, PORT, FakeLlamaServerResponse, FakeManager, FakeRequest, _load_server
from test_request_log import EmbeddingManager, ScriptedManager, one_start_and_one_end
from test_tool_calls import _server_utils

TIMEOUT_HEADERS = {"x-should-retry": "false"}


# --- errors.py: pure functions ----------------------------------------------------------

@pytest.fixture
def errors():
    spec = importlib.util.spec_from_file_location("_test_api_errors_errors", str(ERRORS))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("path, protocol", [
    ("/v1/chat/completions", "openai"),
    ("/v1/completions", "openai"),
    ("/v1/embeddings", "openai"),
    ("/api/chat", "ollama"),
    ("/api/generate", "ollama"),
    ("/api/embed", "ollama"),
    ("/api/v1/chat", "ollama"),     # only a /v1/ prefix counts
    ("/v1", "ollama"),
])
def test_protocol_of_a_path(errors, path, protocol):
    assert errors.protocol_of(path) == protocol


def test_an_api_error_has_api_error_defaults(errors):
    err = errors.ApiError(500, "boom")
    assert (err.status, err.message, err.type, err.code, err.param, err.headers) == (500, "boom", "api_error", None, None, None)
    assert str(err) == "boom"


def test_error_body_ollama_is_the_message_alone(errors):
    err = errors.ApiError(400, "too long", type="invalid_request_error", code="c", param="messages")
    assert errors.error_body("ollama", err) == {"error": "too long"}


def test_error_body_openai_is_an_error_response(errors):
    err = errors.ApiError(400, "too long", type="invalid_request_error", param="messages")
    assert errors.error_body("openai", err) == {
        "error": {"message": "too long", "type": "invalid_request_error", "param": "messages", "code": None}}


def test_error_body_openai_defaults_have_null_param_and_code(errors):
    assert errors.error_body("openai", errors.ApiError(503, "busy")) == {
        "error": {"message": "busy", "type": "api_error", "param": None, "code": None}}


# --- every error site of server_utils.py --------------------------------------------------

@pytest.fixture
def sm(monkeypatch):
    module = _server_utils(monkeypatch, [])
    module.variables = sys.modules["rkllama.api.variables"]
    return module


def raised(sm, manager, call):
    """The ApiError ``call()`` raises with ``manager`` as the worker manager."""
    sm.variables.worker_manager_rkllm = manager
    with pytest.raises(sm.ApiError) as info:
        call()
    return info.value


def chat(sm, stream=False):
    return lambda: sm.ChatEndpointHandler.handle_request("qwen-test", [{"role": "user", "content": "q"}], stream=stream)


def generate(sm, stream=False):
    return lambda: sm.GenerateEndpointHandler.handle_request("qwen-test", "q", stream=stream)


def embed(sm, input_text="text", **kwargs):
    return lambda: sm.EmbedEndpointHandler.handle_request("qwen-test", input_text, **kwargs)


def assert_bodies(sm, err, status, message, openai_error, headers=None):
    """The exact /api and /v1 body, the status and the headers an ApiError answers with."""
    errors = sys.modules[sm.ApiError.__module__]
    assert err.status == status
    assert (err.headers or {}) == (headers or {})
    assert errors.error_body("ollama", err) == {"error": message}
    assert errors.error_body("openai", err) == {"error": dict(message=message, **openai_error)}


API_ERROR = {"type": "api_error", "param": None, "code": None}


def test_no_free_model_slot_is_503(sm):
    busy = sm.ModelSlotsBusy("all model slots are taken")
    err = raised(sm, ScriptedManager([], "finished", load_error=busy), chat(sm))
    assert_bodies(sm, err, 503, "all model slots are taken", API_ERROR)


def test_a_failed_load_is_500(sm):
    err = raised(sm, ScriptedManager([], "finished", load_error="no memory"), generate(sm))
    assert_bodies(sm, err, 500, "Failed to load model 'qwen-test': no memory", API_ERROR)


@pytest.mark.parametrize("name, param", [("chat", "messages"), ("generate", "prompt")])
@pytest.mark.parametrize("stream", [False, True], ids=["complete", "stream"])
def test_a_prompt_longer_than_the_context_is_400_invalid_request(sm, name, param, stream):
    call = chat(sm, stream) if name == "chat" else generate(sm, stream)
    err = raised(sm, ScriptedManager([], "finished", context_length=2), call)   # the stubbed prompt has 3 tokens
    assert_bodies(sm, err, 400, sm.prompt_too_long_message(3, 2),
                  {"type": "invalid_request_error", "param": param, "code": None})


@pytest.mark.parametrize("name", ["chat", "generate"])
def test_a_worker_error_of_a_complete_answer_is_500(sm, name):
    call = chat(sm) if name == "chat" else generate(sm)
    err = raised(sm, ScriptedManager([], "error"), call)
    assert_bodies(sm, err, 500, "the model failed", API_ERROR)


@pytest.mark.parametrize("name", ["chat", "generate"])
@pytest.mark.parametrize("stream", [False, True], ids=["complete", "stream-before-first-token"])
def test_a_worker_timeout_is_504_with_no_retry(sm, name, stream):
    call = chat(sm, stream) if name == "chat" else generate(sm, stream)
    err = raised(sm, ScriptedManager([], "timeout"), call)
    timeout = int(sm.rkllama.config.get("model", "max_seconds_waiting_worker_response"))
    assert_bodies(sm, err, 504, sm.worker_timeout_message("qwen-test", timeout),
                  {"type": "api_error", "param": None, "code": "timeout"}, TIMEOUT_HEADERS)


def test_an_embed_timeout_is_504_with_no_retry(sm):
    err = raised(sm, EmbeddingManager([], "timeout"), embed(sm))
    timeout = int(sm.rkllama.config.get("model", "max_seconds_waiting_worker_response"))
    assert_bodies(sm, err, 504, sm.worker_timeout_message("qwen-test", timeout),
                  {"type": "api_error", "param": None, "code": "timeout"}, TIMEOUT_HEADERS)


class WordTokenizer:
    def encode(self, text, add_special_tokens=True):
        return text.split()


def test_an_embed_input_too_long_with_truncate_off_is_400_invalid_request(sm, monkeypatch):
    monkeypatch.setattr(sm, "EMBED_TEMPLATE_MARGIN", 2)
    monkeypatch.setattr(sm.EmbedEndpointHandler, "get_tokenizer", staticmethod(lambda model_name: WordTokenizer()))
    manager = EmbeddingManager([], "finished", context_length=5)
    err = raised(sm, manager, embed(sm, "a b c d", truncate=False))     # 4 tokens, 3 fit
    assert_bodies(sm, err, 400, sm.embed_too_long_message(4, 3, 5),
                  {"type": "invalid_request_error", "param": "input", "code": None})


def test_an_embed_worker_error_is_500(sm):
    class ErrorPipeManager(EmbeddingManager):
        def embedding(self, *args, **kwargs):
            pipe = super().embedding(*args, **kwargs)
            pipe.recv = lambda: (sys.modules["rkllama.api.worker"].WORKER_TASK_ERROR, "no vector")
            return pipe

    err = raised(sm, ErrorPipeManager([], "finished"), embed(sm))
    assert_bodies(sm, err, 500, "no vector", API_ERROR)


def test_an_embed_worker_that_closed_its_pipe_is_500(sm):
    err = raised(sm, EmbeddingManager([], "dead"), embed(sm))
    assert_bodies(sm, err, 500, "the worker exited", API_ERROR)


def test_a_client_gone_before_the_first_token_is_still_a_returned_499(sm, monkeypatch):
    """Out of scope of issue #69: the 499 stays a returned answer, not an ApiError."""
    sm.variables.worker_manager_rkllm = ScriptedManager([], "timeout")
    monkeypatch.setattr(sm, "_client_socket", lambda: object())
    monkeypatch.setattr(sm, "_peer_closed", lambda sock: True)
    response, code = chat(sm, stream=True)()
    assert code == 499


@pytest.mark.parametrize("function", [
    "worker_timeout_error", "wait_for_first_message",
    "ChatEndpointHandler.handle_streaming", "ChatEndpointHandler.handle_complete",
    "GenerateEndpointHandler.handle_streaming", "GenerateEndpointHandler.handle_complete",
    "EmbedEndpointHandler.handle_complete",
    # issue #71: the handlers answer in Ollama's format only, the route converts a /v1 answer
    "ChatEndpointHandler.handle_request", "GenerateEndpointHandler.handle_request",
    "EmbedEndpointHandler.handle_request",
])
def test_the_openai_flag_is_gone_from_the_error_paths(sm, function):
    target = sm
    for part in function.split("."):
        target = getattr(target, part)
    assert "is_openai_request" not in inspect.signature(target).parameters


def test_embed_error_response_is_gone(sm):
    assert not hasattr(sm, "embed_error_response")


# --- server.py: the error handler, the route catch-alls, the .gguf load --------------------

@pytest.fixture
def manager():
    return FakeManager()


@pytest.fixture
def server(monkeypatch, tmp_path, manager):
    return _load_server(monkeypatch, tmp_path, manager)


def test_one_handler_is_registered_for_api_error(server):
    assert server.app.error_handlers == {server.ApiError: server.handle_api_error}
    assert server.ApiError is sys.modules["rkllama.api.errors"].ApiError


@pytest.mark.parametrize("path, body", [
    ("/api/chat", {"error": "late"}),
    ("/api/embed", {"error": "late"}),
    ("/v1/chat/completions", {"error": {"message": "late", "type": "api_error", "param": None, "code": "timeout"}}),
    ("/v1/embeddings", {"error": {"message": "late", "type": "api_error", "param": None, "code": "timeout"}}),
])
def test_the_handler_answers_in_the_shape_of_the_request_path(server, monkeypatch, path, body):
    monkeypatch.setattr(server, "request", types.SimpleNamespace(path=path))
    handler = server.app.error_handlers[server.ApiError]
    response, status = handler(server.ApiError(504, "late", code="timeout", headers={"x-should-retry": "false"}))
    assert status == 504
    assert json.loads(response.response) == body
    assert response.headers == {"x-should-retry": "false"}


def test_the_handler_adds_no_headers_of_its_own(server, monkeypatch):
    monkeypatch.setattr(server, "request", types.SimpleNamespace(path="/v1/chat/completions"))
    response, status = server.handle_api_error(
        server.ApiError(400, "too long", type="invalid_request_error", param="messages"))
    assert status == 400
    assert json.loads(response.response) == {
        "error": {"message": "too long", "type": "invalid_request_error", "param": "messages", "code": None}}
    assert response.headers == {}


ROUTES = [("chat_ollama", "ChatEndpointHandler", "/v1/chat/completions",
           {"model": "m", "messages": [{"role": "user", "content": "q"}], "think": False}),
          ("generate_ollama", "GenerateEndpointHandler", "/api/generate", {"model": "m", "prompt": "q", "think": False}),
          ("embeddings_ollama", "EmbedEndpointHandler", "/api/embed", {"model": "m", "input": "q"})]


def _route_with_handler(server, monkeypatch, route, handler_name, path, data, error):
    """Run ``route`` for a rkllm model whose endpoint handler raises ``error``."""
    def handle_request(*args, **kwargs):
        raise error

    monkeypatch.setattr(server, "request", FakeRequest(path, data))
    monkeypatch.setattr(server, "is_gguf_model", lambda name: False)
    monkeypatch.setattr(server, "get_model_full_options", lambda name, path, options: options)
    monkeypatch.setattr(sys.modules["rkllama.api.server_utils"], handler_name,
                        types.SimpleNamespace(handle_request=handle_request), raising=False)
    monkeypatch.setattr(server, "openai_to_ollama_chat_request", lambda data: data)
    return getattr(server, route)()


@pytest.mark.parametrize("route, handler_name, path, data", ROUTES, ids=[r[0] for r in ROUTES])
def test_a_route_lets_an_api_error_through_to_the_handler(server, monkeypatch, route, handler_name, path, data):
    error = server.ApiError(400, "too long", type="invalid_request_error", param="messages")
    with pytest.raises(server.ApiError) as info:
        _route_with_handler(server, monkeypatch, route, handler_name, path, data, error)
    assert info.value is error


@pytest.mark.parametrize("route, handler_name, path, data", ROUTES, ids=[r[0] for r in ROUTES])
def test_a_route_turns_any_other_exception_into_a_500_api_error(server, monkeypatch, route, handler_name, path, data):
    """Issue #70: the catch-all raises ApiError(500, str(e)) from e. Also the positive control
    that the stubs reach the handler call inside the route's try."""
    boom = RuntimeError("boom")
    with pytest.raises(server.ApiError) as info:
        _route_with_handler(server, monkeypatch, route, handler_name, path, data, boom)
    assert (info.value.status, info.value.message, info.value.type) == (500, "boom", "api_error")
    assert (info.value.param, info.value.code, info.value.headers) == (None, None, None)
    assert info.value.__cause__ is boom


def test_a_gguf_model_that_cannot_load_raises_and_is_not_released(server, manager, monkeypatch):
    manager.load_and_begin_request = lambda model_name, options=None, request_id=None: "no memory"
    request = FakeRequest("/v1/chat/completions", {"model": MODEL, "stream": False,
                                                    "messages": [{"role": "user", "content": "hi"}]})
    with pytest.raises(server.ApiError) as info:
        server.forward_request_to_llama_cpp_worker(request)
    assert info.value.status == 500
    assert manager.end_calls == 0, "a model that did not load was never marked busy"


# --- server.py: route-level errors (issue #70) -------------------------------------------

def _route(server, monkeypatch, route, path, data):
    """Run ``route`` for a rkllm model under ``path`` with ``data`` as the request body."""
    monkeypatch.setattr(server, "request", FakeRequest(path, data))
    monkeypatch.setattr(server, "is_gguf_model", lambda name: False)
    monkeypatch.setattr(server, "get_model_full_options", lambda name, path, options: options)
    monkeypatch.setattr(server, "openai_to_ollama_chat_request", lambda data: data)
    monkeypatch.setattr(server, "openai_to_ollama_generate_request", lambda data: data)
    return getattr(server, route)()


def assert_api_error(err, status, message, type="api_error", param=None):
    assert (err.status, err.message, err.type, err.param, err.code, err.headers) == (status, message, type, param, None, None)


MISSING = [("generate_ollama", "/api/generate", {"model": "", "prompt": "q"}, "Missing model name", "model"),
           ("generate_ollama", "/v1/completions", {"model": "", "prompt": "q"}, "Missing model name", "model"),
           ("embeddings_ollama", "/api/embed", {"model": "", "input": "q"}, "Missing model name", "model"),
           ("embeddings_ollama", "/v1/embeddings", {"model": "", "input": "q"}, "Missing model name", "model"),
           ("embeddings_ollama", "/v1/embeddings", {"model": "m"}, "invalid input", "input")]


@pytest.mark.parametrize("route, path, data, message, param", MISSING, ids=[f"{m[1]}-{m[4]}" for m in MISSING])
def test_a_missing_model_or_input_is_400_invalid_request(server, monkeypatch, route, path, data, message, param):
    with pytest.raises(server.ApiError) as info:
        _route(server, monkeypatch, route, path, data)
    assert_api_error(info.value, 400, message, "invalid_request_error", param)


# --- all model routes: a missing or non-string model (issue #91) ---------------------------
# Ollama docs/specs ollama docs/openapi.yaml GenerateRequest / ChatRequest / EmbedRequest and
# OpenAI openapi.yaml CreateChatCompletionRequest / CreateCompletionRequest /
# CreateEmbeddingRequest all require a string `model`; Ollama docs/api/errors.mdx: 400 for
# missing parameters. The check runs before the .gguf lookup, which crashed on None (500)
# and walked the whole models dir on "" (proxying the request when any .gguf existed).

MODEL_ROUTES = [("generate_ollama", "GenerateEndpointHandler", "/api/generate", {"prompt": "q"}),
                ("generate_ollama", "GenerateEndpointHandler", "/v1/completions", {"prompt": "q"}),
                ("chat_ollama", "ChatEndpointHandler", "/api/chat", {"messages": [{"role": "user", "content": "q"}]}),
                ("chat_ollama", "ChatEndpointHandler", "/v1/chat/completions", {"messages": [{"role": "user", "content": "q"}]}),
                ("embeddings_ollama", "EmbedEndpointHandler", "/api/embed", {"input": "q"}),
                ("embeddings_ollama", "EmbedEndpointHandler", "/v1/embeddings", {"input": "q"})]

BAD_MODELS = [("missing", {}), ("null", {"model": None}), ("empty", {"model": ""}),
              ("number", {"model": 123}), ("list", {"model": ["a"]})]


def _model_route_spied(server, monkeypatch, route, handler_name, path, data):
    """Run ``route`` with the REAL /v1 converters; record every .gguf lookup, .gguf proxy call
    and endpoint handler call. Unlike _route, the .gguf lookup is a spy, not a silent stub."""
    from test_tool_calls import _load_format_utils
    format_utils = _load_format_utils(monkeypatch)
    calls = {"gguf_lookup": [], "gguf_proxy": [], "handler": []}

    def is_gguf_model(name):
        calls["gguf_lookup"].append(name)
        return False

    monkeypatch.setattr(server, "request", FakeRequest(path, data))
    monkeypatch.setattr(server, "is_gguf_model", is_gguf_model)
    monkeypatch.setattr(server, "forward_request_to_llama_cpp_worker",
                        lambda *args, **kwargs: calls["gguf_proxy"].append(args))
    monkeypatch.setattr(server, "get_model_full_options", lambda name, path, options: options)
    monkeypatch.setattr(server, "openai_to_ollama_chat_request", format_utils.openai_to_ollama_chat_request)
    monkeypatch.setattr(server, "openai_to_ollama_generate_request", format_utils.openai_to_ollama_generate_request)
    monkeypatch.setattr(server, "get_property_modelfile", lambda *args: "")
    monkeypatch.setattr(sys.modules["rkllama.api.server_utils"], handler_name,
                        types.SimpleNamespace(handle_request=lambda **kwargs: calls["handler"].append(kwargs)),
                        raising=False)
    return calls


@pytest.mark.parametrize("bad_id, bad", BAD_MODELS, ids=[b[0] for b in BAD_MODELS])
@pytest.mark.parametrize("route, handler_name, path, body", MODEL_ROUTES, ids=[r[2] for r in MODEL_ROUTES])
def test_a_missing_or_non_string_model_is_400_before_any_model_lookup(server, monkeypatch, route, handler_name,
                                                                      path, body, bad_id, bad):
    calls = _model_route_spied(server, monkeypatch, route, handler_name, path, {**body, **bad})
    with pytest.raises(server.ApiError) as info:
        getattr(server, route)()
    assert_api_error(info.value, 400, "Missing model name", "invalid_request_error", "model")
    assert calls == {"gguf_lookup": [], "gguf_proxy": [], "handler": []}


@pytest.mark.parametrize("path", ["/api/chat", "/v1/chat/completions"])
def test_a_chat_model_that_is_only_a_namespace_is_400(server, monkeypatch, path):
    """Chat had no check after the namespace strip: "ns/" reached the handler as ''.
    Since issue #123 the model-name check answers it as an invalid name."""
    calls = _model_route_spied(server, monkeypatch, "chat_ollama", "ChatEndpointHandler", path,
                               {"model": "ns/", "messages": [{"role": "user", "content": "q"}]})
    with pytest.raises(server.ApiError) as info:
        server.chat_ollama()
    assert_api_error(info.value, 400, "Invalid model name", "invalid_request_error", "model")
    assert calls["handler"] == []


@pytest.mark.parametrize("route, handler_name, path, body", MODEL_ROUTES, ids=[r[2] for r in MODEL_ROUTES])
def test_a_named_model_still_reaches_the_gguf_lookup_and_the_handler(server, monkeypatch, route, handler_name,
                                                                     path, body):
    """Control: a valid model name passes the check; the spies see it."""
    calls = _model_route_spied(server, monkeypatch, route, handler_name, path, {**body, "model": "m"})
    getattr(server, route)()
    assert calls["gguf_lookup"] == ["m"]
    assert [c["model_name"] for c in calls["handler"]] == ["m"]


# --- all model routes: a body that is not a JSON object (issue #118) -----------------------
# Ollama docs/api/errors.mdx: "400: Bad Request (missing parameters, invalid JSON, etc.)";
# Ollama openapi.yaml GenerateRequest / ChatRequest / EmbedRequest and the OpenAI request
# schemas are objects; OpenAI answers a bad request with 400 ErrorResponse. Before the fix
# the route catch-alls turned Werkzeug's BadRequest (invalid JSON) and the AttributeError
# of data.get (null, [], "x") into 500.

class RawBodyRequest:
    """Werkzeug's get_json(force=True) on a raw body: invalid JSON (including an empty body)
    raises its 400 BadRequest, an Exception, unless silent=True, which answers None; valid
    JSON comes back as parsed, whatever its type."""

    def __init__(self, path, raw):
        self.path = path
        self._raw = raw

    def get_json(self, force=False, silent=False):
        try:
            return json.loads(self._raw)
        except ValueError:
            if silent:
                return None
            raise Exception("400 Bad Request: The browser (or proxy) sent a request that this server could not understand.")


BAD_BODIES = [("invalid", b'{"model":'), ("empty", b""), ("null", b"null"), ("list", b"[]"), ("string", b'"x"')]

BODY_ROUTES = MODEL_ROUTES + [("embeddings_ollama", "EmbedEndpointHandler", "/api/embeddings", {"prompt": "q"})]


@pytest.mark.parametrize("bad_id, raw", BAD_BODIES, ids=[b[0] for b in BAD_BODIES])
@pytest.mark.parametrize("route, handler_name, path, body", BODY_ROUTES, ids=[r[2] for r in BODY_ROUTES])
def test_a_body_that_is_not_a_json_object_is_400_before_any_model_lookup(server, monkeypatch, route, handler_name,
                                                                        path, body, bad_id, raw):
    calls = _model_route_spied(server, monkeypatch, route, handler_name, path, {})
    monkeypatch.setattr(server, "request", RawBodyRequest(path, raw))
    with pytest.raises(server.ApiError) as info:
        getattr(server, route)()
    assert_api_error(info.value, 400, "Request body must be a JSON object", "invalid_request_error")
    assert calls == {"gguf_lookup": [], "gguf_proxy": [], "handler": []}


@pytest.mark.parametrize("route, handler_name, path, body", BODY_ROUTES, ids=[r[2] for r in BODY_ROUTES])
def test_a_raw_json_object_body_still_reaches_the_handler(server, monkeypatch, route, handler_name, path, body):
    """Control: the same raw-body fake with a valid object passes the body check."""
    calls = _model_route_spied(server, monkeypatch, route, handler_name, path, {})
    monkeypatch.setattr(server, "request", RawBodyRequest(path, json.dumps({**body, "model": "m"}).encode()))
    getattr(server, route)()
    assert [c["model_name"] for c in calls["handler"]] == ["m"]


@pytest.mark.parametrize("name, stripped", [("good", "good"), ("ns/good", "good"), ("ns/m\nx", "m\nx")],
                         ids=["plain", "namespace", "namespace-newline"])
@pytest.mark.parametrize("route, handler_name, path, body", BODY_ROUTES, ids=[r[2] for r in BODY_ROUTES])
def test_the_handler_gets_the_name_without_its_namespace(server, monkeypatch, route, handler_name, path, body,
                                                         name, stripped):
    """Issue #155: the routes strip the namespace once, with the same split as the name check
    (_request_model_name). The old regex strip stopped at a newline ("ns/m\\nx" gave "m"),
    so the handler got a name the check never saw. The .gguf lookup still gets the name as sent."""
    calls = _model_route_spied(server, monkeypatch, route, handler_name, path, {**body, "model": name})
    getattr(server, route)()
    assert calls["gguf_lookup"] == [name]
    assert [c["model_name"] for c in calls["handler"]] == [stripped]


@pytest.mark.parametrize("converter, body", [("openai_to_ollama_chat_request", {"messages": []}),
                                             ("openai_to_ollama_generate_request", {"prompt": "q"})])
def test_the_v1_converters_do_not_make_up_a_model(monkeypatch, converter, body):
    """Both specs require `model` and define no default; the converters used to fill in "llama3"."""
    from test_tool_calls import _load_format_utils
    assert getattr(_load_format_utils(monkeypatch), converter)(body)["model"] is None


# --- /v1/chat/completions: missing or empty messages (issue #114) --------------------------
# OpenAI openapi.yaml CreateChatCompletionRequest: `messages` is required, `type: array`,
# `minItems: 1`. Ollama /api/chat keeps its load convention (docs/specs ollama docs/api.md
# "Load a model": an empty messages array loads the model), so only /v1 is checked.

BAD_MESSAGES = [("missing", {}), ("empty", {"messages": []}), ("null", {"messages": None}),
                ("string", {"messages": "hi"}), ("object", {"messages": {}})]


def _chat_spied(server, manager, monkeypatch, path, data):
    """_model_route_spied for chat_ollama, plus spies on the /v1 chat converter and stop_worker."""
    calls = _model_route_spied(server, monkeypatch, "chat_ollama", "ChatEndpointHandler", path, data)
    calls["converter"], calls["stop_worker"] = [], []
    converter = server.openai_to_ollama_chat_request

    def spy(payload):
        calls["converter"].append(payload)
        return converter(payload)

    monkeypatch.setattr(server, "openai_to_ollama_chat_request", spy)
    manager.unload_when_idle = lambda *args, **kwargs: calls["stop_worker"].append(args)
    return calls


@pytest.mark.parametrize("bad_id, bad", BAD_MESSAGES, ids=[b[0] for b in BAD_MESSAGES])
def test_v1_chat_without_messages_is_400_and_loads_nothing(server, manager, monkeypatch, bad_id, bad):
    calls = _chat_spied(server, manager, monkeypatch, "/v1/chat/completions", {"model": "m", **bad})
    with pytest.raises(server.ApiError) as info:
        server.chat_ollama()
    assert_api_error(info.value, 400, "Missing messages", "invalid_request_error", "messages")
    assert (calls["converter"], calls["handler"], calls["stop_worker"]) == ([], [], [])


# A message with a reasoning of the wrong type (issue #241). Ollama v0.40.21: Message.Reasoning is a string
# (openai/openai.go), and a body that does not decode answers 400 (middleware/openai.go, ChatMiddleware)
def _reasoning_messages(role, reasoning):
    """The message under test comes second: a check of only the first message is not enough."""
    return [{"role": "user", "content": "q"}, {"role": role, "content": "a", "reasoning": reasoning}]


@pytest.mark.parametrize("reasoning", [5, 0, True, False, ["r"], [], {"effort": "high"}, {}],
                         ids=["number", "zero", "true", "false", "list", "empty-list", "object", "empty-object"])
@pytest.mark.parametrize("role", ["system", "developer", "user", "assistant", "tool"])
def test_v1_chat_with_a_message_reasoning_that_is_no_string_is_400_and_loads_nothing(server, manager, monkeypatch,
                                                                                     role, reasoning):
    calls = _chat_spied(server, manager, monkeypatch, "/v1/chat/completions",
                        {"model": "m", "messages": _reasoning_messages(role, reasoning)})
    with pytest.raises(server.ApiError) as info:
        server.chat_ollama()
    assert_api_error(info.value, 400, "reasoning must be a string", "invalid_request_error", "messages")
    assert (calls["converter"], calls["handler"]) == ([], [])      # the handler is what loads the model
    response, status = server.handle_api_error(info.value)
    assert (json.loads(response.response), status) == ({"error": {
        "message": "reasoning must be a string", "type": "invalid_request_error", "param": "messages", "code": None}}, 400)


@pytest.mark.parametrize("reasoning, thinking", [("r", {"thinking": "r"}), ("", {}), (None, {})],
                         ids=["string", "empty", "null"])
def test_v1_chat_with_a_string_or_null_message_reasoning_reaches_the_handler(server, manager, monkeypatch,
                                                                             reasoning, thinking):
    calls = _chat_spied(server, manager, monkeypatch, "/v1/chat/completions",
                        {"model": "m", "messages": _reasoning_messages("assistant", reasoning)})
    server.chat_ollama()
    assert [c["messages"][1] for c in calls["handler"]] == [{"role": "assistant", "content": "a", **thinking}]


def test_api_chat_does_not_check_a_message_reasoning(server, manager, monkeypatch):
    """Ollama's own Message (api/types.go) has no reasoning field: /api/chat ignores it."""
    calls = _chat_spied(server, manager, monkeypatch, "/api/chat",
                        {"model": "m", "messages": _reasoning_messages("assistant", 5)})
    server.chat_ollama()
    assert len(calls["handler"]) == 1


def test_v1_chat_for_a_gguf_model_leaves_the_message_reasoning_to_llama_server(server, manager, monkeypatch):
    calls = _chat_spied(server, manager, monkeypatch, "/v1/chat/completions",
                        {"model": "m", "messages": _reasoning_messages("assistant", 5)})
    monkeypatch.setattr(server, "is_gguf_model", lambda name: True)
    server.chat_ollama()
    assert (calls["gguf_proxy"], calls["handler"]) == ([(server.request,)], [])


def test_v1_chat_without_model_and_messages_reports_the_model(server, manager, monkeypatch):
    """The issue #91 model check runs first; OpenAI's Error has one param."""
    _chat_spied(server, manager, monkeypatch, "/v1/chat/completions", {})
    with pytest.raises(server.ApiError) as info:
        server.chat_ollama()
    assert info.value.param == "model"


@pytest.mark.parametrize("data", [{"model": "m"}, {"model": "m", "messages": []}], ids=["missing", "empty"])
def test_api_chat_with_no_messages_reaches_the_handler_as_a_load(server, manager, monkeypatch, data):
    """Control: /api/chat follows Ollama's load convention (issue #84, test_empty_prompt.py)."""
    calls = _chat_spied(server, manager, monkeypatch, "/api/chat", data)
    server.chat_ollama()
    assert ([c["messages"] for c in calls["handler"]], calls["stop_worker"]) == ([None], [])


# --- /v1/completions: the prompt (issues #83 and #84) ---------------------------------------
# As Ollama (openai/openai.go, CompletionRequest.Prompt is a string): a missing, null or empty
# prompt loads the model (test_empty_prompt.py), and a list is refused, unlike in OpenAI.

@pytest.mark.parametrize("prompt", [[1212, 318], [[1212], [318]], ["a", 5], ["a", "b"], [], 0, False, {"text": "a"}],
                         ids=["token-ids", "token-id-lists", "mixed-list", "texts", "empty-list", "number", "bool",
                              "object"])
def test_v1_completions_with_a_prompt_that_is_no_text_is_400_before_the_load(server, monkeypatch, prompt):
    """Issue #83: as Ollama v0.40.21 (openai/openai.go, CompletionRequest.Prompt is a string),
    unlike OpenAI. The .gguf proxy runs before this check: llama-server decides there."""
    calls = _model_route_spied(server, monkeypatch, "generate_ollama", "GenerateEndpointHandler", "/v1/completions",
                               {"model": "m", "prompt": prompt})
    with pytest.raises(server.ApiError) as info:
        server.generate_ollama()
    assert_api_error(info.value, 400, "prompt must be a string", "invalid_request_error", "prompt")
    assert calls["handler"] == []
    response, status = server.handle_api_error(info.value)
    assert (json.loads(response.response), status) == ({"error": {
        "message": "prompt must be a string", "type": "invalid_request_error", "param": "prompt", "code": None}}, 400)


@pytest.mark.parametrize("route, handler_name, path, field", [
    ("generate_ollama", "GenerateEndpointHandler", "/v1/completions", "prompt"),
    ("embeddings_ollama", "EmbedEndpointHandler", "/v1/embeddings", "input"),
], ids=["completions", "embeddings"])
def test_v1_token_ids_for_a_gguf_model_go_to_llama_server(server, monkeypatch, route, handler_name, path, field):
    """Issue #83: the type checks are for rkllm models only."""
    calls = _model_route_spied(server, monkeypatch, route, handler_name, path, {"model": "m", field: [1212, 318]})
    monkeypatch.setattr(server, "is_gguf_model", lambda name: True)
    getattr(server, route)()
    assert (calls["gguf_proxy"], calls["handler"]) == ([(server.request,)], [])


@pytest.mark.parametrize("path, fields", [
    ("/v1/embeddings", {}),
    ("/v1/embeddings", {"input": None}),
    ("/v1/embeddings", {"input": []}),
    ("/v1/embeddings", {"prompt": "a"}),
    ("/v1/embeddings", {"input": "a", "encoding_format": "hex"}),
    ("/v1/embeddings", {"input": "a", "dimensions": "2"}),
    ("/api/embed", {"input": "a", "dimensions": "2"}),
], ids=["missing", "null", "empty-list", "only-prompt", "bad-encoding-format", "bad-dimensions", "ollama-bad-dimensions"])
def test_embed_with_bad_fields_for_a_gguf_model_goes_to_the_proxy(server, monkeypatch, path, fields):
    """Issues #89 and #113: the 400s of the route for these fields are for rkllm models only."""
    calls = _model_route_spied(server, monkeypatch, "embeddings_ollama", "EmbedEndpointHandler", path,
                               {"model": "m", **fields})
    monkeypatch.setattr(server, "is_gguf_model", lambda name: True)
    server.embeddings_ollama()
    assert (calls["gguf_proxy"], calls["handler"]) == ([(server.request,)], [])


def test_the_chat_catch_all_still_logs_the_exception(server, monkeypatch, caplog):
    route, handler_name, path, data = ROUTES[0]
    boom = RuntimeError("boom")
    caplog.set_level(logging.ERROR, logger="rkllama.server")
    with pytest.raises(server.ApiError) as info:
        _route_with_handler(server, monkeypatch, route, handler_name, path, data, boom)
    assert info.value.__cause__ is boom
    records = [r for r in caplog.records if r.name == "rkllama.server" and r.getMessage() == "Error in chat_ollama"]
    assert len(records) == 1
    assert records[0].exc_info[1] is boom


def _gguf_chat(stream=False):
    return FakeRequest("/v1/chat/completions",
                       {"model": MODEL, "stream": stream, "messages": [{"role": "user", "content": "hi"}]})


def test_a_gguf_model_without_llamacpp_is_404_server_error(server, manager, monkeypatch, tmp_path, caplog):
    import rkllama.config
    monkeypatch.setattr(rkllama.config, "get_path", lambda key: None if key == "llamacpp" else str(tmp_path))
    caplog.set_level(logging.ERROR, logger="rkllama.server")
    with pytest.raises(server.ApiError) as info:
        server.forward_request_to_llama_cpp_worker(_gguf_chat())
    assert_api_error(info.value, 404,
                     "Missing llama-server. Must set with the flag --llamacpp when start the rkllama_server",
                     "server_error")    # kept as server_error on purpose until issue #104 decides the status and type
    assert (manager.begin_calls, manager.end_calls) == (0, 0)
    assert [r.getMessage() for r in caplog.records if r.name == "rkllama.server"] == [
        "llama-server bin directory not exists defined"]


def test_a_gguf_worker_gone_is_500_raised_once_and_released_once(server, manager, caplog):
    manager.add_loaded_worker(MODEL, PORT)
    manager.unload_inside_busy_mark = True
    caplog.set_level(logging.DEBUG, logger="rkllama.server")
    with pytest.raises(server.ApiError) as info:
        server.forward_request_to_llama_cpp_worker(_gguf_chat())
    assert_api_error(info.value, 500,
                     f"Model '{MODEL}' is not loaded (it may have been unloaded meanwhile). Try again.")
    assert info.value.__cause__ is None, "not re-wrapped by the proxy's catch-all"
    assert (manager.begin_calls, manager.end_calls, manager.busy[MODEL]) == (1, 1, 0)
    assert not [r for r in caplog.records if r.getMessage().startswith("Error routing to llama-server")]


def test_a_gguf_proxy_failure_is_500_logged_and_released_once(server, manager, monkeypatch, caplog):
    manager.add_loaded_worker(MODEL, PORT)
    refused = requests.ConnectionError("connection refused")

    def fake_post(url, **kwargs):
        raise refused

    monkeypatch.setattr(server.requests, "post", fake_post)
    caplog.set_level(logging.ERROR, logger="rkllama.server")
    with pytest.raises(server.ApiError) as info:
        server.forward_request_to_llama_cpp_worker(_gguf_chat())
    assert_api_error(info.value, 500, "connection refused")
    assert info.value.__cause__ is refused
    assert (manager.begin_calls, manager.end_calls, manager.busy[MODEL]) == (1, 1, 0)
    [record] = [r for r in caplog.records if r.name == "rkllama.server"]
    assert record.getMessage() == f"Error routing to llama-server for model '{MODEL}': connection refused"
    assert record.exc_info[1] is refused, "the log has the traceback"


def test_a_gguf_proxy_answer_is_still_returned(server, manager, monkeypatch):
    """Positive control for the proxy tests above: the same request with a llama-server that answers."""
    manager.add_loaded_worker(MODEL, PORT)
    monkeypatch.setattr(server.requests, "post", lambda url, **kwargs: FakeLlamaServerResponse([]))
    content, status = server.forward_request_to_llama_cpp_worker(_gguf_chat())
    assert status == 200
    assert manager.end_calls == 1


@pytest.fixture
def models_dir(tmp_path):
    model = tmp_path / "known"
    model.mkdir()
    (model / "known.rkllm").write_bytes(b"")
    return tmp_path


def test_an_openai_model_that_exists_is_returned(server, models_dir):
    """Positive control: the route finds a model in the stubbed models directory."""
    response, status = server.list_openai_model("known")
    assert status == 200
    assert json.loads(response.response)["id"] == "known"


def test_an_unknown_openai_model_is_404_invalid_request(server, models_dir):
    with pytest.raises(server.ApiError) as info:
        server.list_openai_model("unknown")
    assert_api_error(info.value, 404, "Model 'unknown' not found", "invalid_request_error")


def test_an_openai_model_without_a_models_directory_is_404_invalid_request(server, monkeypatch, tmp_path):
    import rkllama.config
    monkeypatch.setattr(rkllama.config, "get_path", lambda key: str(tmp_path / "missing"))
    with pytest.raises(server.ApiError) as info:
        server.list_openai_model("known")
    assert_api_error(info.value, 404, "Model 'known' not found", "invalid_request_error")


MODEL_MARKERS = ["x.rkllm", "x.rknn", "x.gguf", "unet", "whisper.ini", "mms_tts.json", "omniasr.txt", "piper.json"]


@pytest.mark.parametrize("marker", MODEL_MARKERS)
def test_a_listed_openai_model_is_retrieved_as_its_list_entry(server, tmp_path, marker):
    """Issue #107: every folder /v1/models lists is found by /v1/models/<id>, with the same object."""
    model = tmp_path / "m"
    model.mkdir()
    (model / marker).write_bytes(b"")
    os.utime(model / marker, (1700000000, 1700000000))
    response, status = server.list_openai_models()
    assert status == 200
    listed = [entry for entry in json.loads(response.response)["data"] if entry["id"] == "m"]
    assert listed == [{"id": "m", "object": "model", "created": 1700000000, "owned_by": "rkllama"}]
    response, status = server.list_openai_model("m")
    assert status == 200
    assert json.loads(response.response) == listed[0]


def test_a_folder_without_a_model_file_is_not_listed_and_is_404(server, tmp_path):
    (tmp_path / "plain").mkdir()
    (tmp_path / "plain" / "Modelfile").write_text("FROM=x.rkllm\n")
    response, status = server.list_openai_models()
    assert status == 200
    assert "plain" not in [entry["id"] for entry in json.loads(response.response)["data"]]
    with pytest.raises(server.ApiError) as info:
        server.list_openai_model("plain")
    assert_api_error(info.value, 404, "Model 'plain' not found", "invalid_request_error")


# --- server.py: the /v1 conversion at the route (issue #71) ------------------------------

CONVERTING_ROUTES = [
    ("chat_ollama", "ChatEndpointHandler", "/v1/chat/completions", "openai_answer",
     {"model": "m", "stream": True, "think": False, "messages": [{"role": "user", "content": "q"}]}),
    ("generate_ollama", "GenerateEndpointHandler", "/v1/completions", "openai_answer",
     {"model": "m", "stream": False, "think": False, "prompt": "q"}),
    ("embeddings_ollama", "EmbedEndpointHandler", "/v1/embeddings", "handle_ollama_embedding_response",
     {"model": "m", "input": "q"}),
]


@pytest.mark.parametrize("route, handler_name, path, converter, data", CONVERTING_ROUTES,
                         ids=[r[0] for r in CONVERTING_ROUTES])
def test_a_failing_openai_conversion_ends_in_the_route_catch_all(server, monkeypatch, route, handler_name,
                                                                 path, converter, data):
    """Issue #71: the route converts /v1 answers inside its try, so a conversion error still
    becomes the catch-all's ApiError(500) instead of escaping as a bare exception."""
    monkeypatch.setattr(server, "request", FakeRequest(path, data))
    monkeypatch.setattr(server, "is_gguf_model", lambda name: False)
    monkeypatch.setattr(server, "get_model_full_options", lambda name, path, options: options)
    monkeypatch.setattr(server, "openai_to_ollama_chat_request", lambda d: d)
    monkeypatch.setattr(server, "openai_to_ollama_generate_request", lambda d: d)
    # Applies the route's convert as _with_loaded_model does
    monkeypatch.setattr(sys.modules["rkllama.api.server_utils"], handler_name,
                        types.SimpleNamespace(handle_request=lambda *a, convert=None, **kw: convert(("body", 200))),
                        raising=False)
    failure = RuntimeError("convert failed")

    def convert(*args, **kwargs):
        raise failure

    monkeypatch.setattr(server, converter, convert)
    with pytest.raises(server.ApiError) as info:
        getattr(server, route)()
    assert (info.value.status, info.value.message, info.value.type) == (500, "convert failed", "api_error")
    assert info.value.__cause__ is failure


@pytest.mark.parametrize("route, handler_name, path, converter, data", CONVERTING_ROUTES,
                         ids=[r[0] for r in CONVERTING_ROUTES])
def test_a_failing_openai_conversion_is_logged_as_an_error(monkeypatch, tmp_path, caplog, route, handler_name,
                                                           path, converter, data):
    """Issue #71: the /v1 conversion runs before the request's trace ends, so a conversion
    that raises ends it with outcome=error, not with the handler's finished. REAL route,
    _with_loaded_model and handler (harness of test_answer_at_route.py)."""
    from test_answer_at_route import MODEL as ROUTE_MODEL, _route
    caplog.set_level(logging.INFO, logger="rkllama.request")
    worker = EmbeddingManager([], "finished") if route == "embeddings_ollama" else ScriptedManager(["a"], "finished")
    server, _ = _route(monkeypatch, tmp_path, worker)
    monkeypatch.setattr(server, "request", FakeRequest(path, dict(data, model=ROUTE_MODEL, stream=False)))
    failure = RuntimeError("convert failed")

    def convert(*args, **kwargs):
        raise failure

    monkeypatch.setattr(server, converter, convert)
    with pytest.raises(server.ApiError) as info:
        getattr(server, route)()
    assert info.value.status == 500 and info.value.__cause__ is failure
    start, end = one_start_and_one_end(caplog)
    assert (start["api"], end["outcome"]) == ("openai", "error")
