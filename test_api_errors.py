"""The error answers of server_utils.py and server.py, in the shape of /api and of /v1.

The two modules load with stubbed imports (test_tool_calls.py, test_gguf_proxy_busy.py). The fake
Flask does not call a registered error handler, so a test of a route gets the ApiError itself.
"""
import copy
import importlib.util
import inspect
import json
import logging
import os
import sys
import types

import pytest
import requests

from test_gguf_proxy_busy import (ERRORS, INTERNAL_ERROR, MODEL, PORT, FakeLlamaServerResponse, FakeManager, FakeRequest,
                                  _load_server)
from test_model_path_containment_reads import RKNN_ROUTES, _rknn_request, rknn_handlers  # noqa: F401 (fixture)
from test_request_log import EmbeddingManager, ScriptedManager, one_start_and_one_end
from test_thinking_output import prepared_messages
from test_tool_calls import _server_utils

TIMEOUT_HEADERS = {"x-should-retry": "false"}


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
    ("/api/v1/chat", "ollama"),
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


@pytest.fixture
def sm(monkeypatch):
    module = _server_utils(monkeypatch, [])
    module.variables = sys.modules["rkllama.api.variables"]
    return module


def raised(sm, manager, call):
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
    # The stubbed prompt has 3 tokens
    err = raised(sm, ScriptedManager([], "finished", context_length=2), call)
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
    err = raised(sm, manager, embed(sm, "a b c d", truncate=False))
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


def test_an_embed_worker_that_closed_its_pipe_is_500(sm, caplog):
    err = raised(sm, EmbeddingManager([], "dead"), embed(sm))
    assert_bodies(sm, err, 500, "The model worker closed the connection without a result. Check the rkllama server log.",
                  API_ERROR)
    [record] = [r for r in caplog.records if r.name == "rkllama.server_utils"]
    assert record.levelno == logging.ERROR
    assert "qwen-test" in record.getMessage() and "the worker exited" in record.getMessage()


def test_a_client_gone_before_the_first_token_is_still_a_returned_499(sm, monkeypatch):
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


def path_error():
    return OSError(63, "File name too long", "/abs/models/x/Modelfile")


def assert_fixed_500_and_traceback(server, caplog, path, call, error):
    """``call`` raises the ApiError of a catch-all: a fixed text for the client, and ``error`` with its
    traceback in one log record. Returns the record."""
    caplog.set_level(logging.ERROR, logger="rkllama.server")
    with pytest.raises(server.ApiError) as info:
        call()
    assert info.value.__cause__ is error
    response, status = server.handle_api_error(info.value)
    assert (status, json.loads(response.response)) == (500, _error_of_the_path(path, INTERNAL_ERROR, "api_error"))
    assert dict(response.headers) == {}
    [record] = [r for r in caplog.records if r.name == "rkllama.server"]
    assert record.exc_info[1] is error
    return record


def test_a_gguf_model_that_cannot_load_raises_and_is_not_released(server, manager, monkeypatch):
    manager.load_and_begin_request = lambda model_name, options=None, request_id=None: "no memory"
    request = FakeRequest("/v1/chat/completions", {"model": MODEL, "stream": False,
                                                    "messages": [{"role": "user", "content": "hi"}]})
    with pytest.raises(server.ApiError) as info:
        server.forward_request_to_llama_cpp_worker(request)
    assert info.value.status == 500
    assert manager.end_calls == 0, "a model that did not load was never marked busy"


def _route(server, monkeypatch, route, path, data):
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


MODEL_ROUTES = [("generate_ollama", "GenerateEndpointHandler", "/api/generate", {"prompt": "q"}),
                ("generate_ollama", "GenerateEndpointHandler", "/v1/completions", {"prompt": "q"}),
                ("chat_ollama", "ChatEndpointHandler", "/api/chat", {"messages": [{"role": "user", "content": "q"}]}),
                ("chat_ollama", "ChatEndpointHandler", "/v1/chat/completions", {"messages": [{"role": "user", "content": "q"}]}),
                ("embeddings_ollama", "EmbedEndpointHandler", "/api/embed", {"input": "q"}),
                ("embeddings_ollama", "EmbedEndpointHandler", "/v1/embeddings", {"input": "q"})]

BAD_MODELS = [("missing", {}), ("null", {"model": None}), ("empty", {"model": ""}),
              ("number", {"model": 123}), ("list", {"model": ["a"]})]


def _model_route_spied(server, monkeypatch, route, handler_name, path, data):
    """Prepare ``route`` with the real /v1 converters. The caller runs it. Returns the calls."""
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
    monkeypatch.setattr(server, "_strict_json_loads", format_utils._strict_json_loads)
    monkeypatch.setattr(server, "get_property_modelfile", lambda *args: "")
    monkeypatch.setattr(sys.modules["rkllama.api.server_utils"], handler_name,
                        types.SimpleNamespace(handle_request=lambda **kwargs: calls["handler"].append(kwargs)),
                        raising=False)
    return calls


@pytest.mark.parametrize("bad_id, bad", BAD_MODELS, ids=[b[0] for b in BAD_MODELS])
@pytest.mark.parametrize("route, handler_name, path, body", MODEL_ROUTES, ids=[r[2] for r in MODEL_ROUTES])
def test_a_missing_or_non_string_model_is_400_before_any_model_lookup(server, monkeypatch, route, handler_name,
                                                                      path, body, bad_id, bad):
    """For "", is_gguf_model searches the whole models directory, so the .gguf file of any model makes
    it true. For None, it raises."""
    calls = _model_route_spied(server, monkeypatch, route, handler_name, path, {**body, **bad})
    with pytest.raises(server.ApiError) as info:
        getattr(server, route)()
    assert_api_error(info.value, 400, "Missing model name", "invalid_request_error", "model")
    assert calls == {"gguf_lookup": [], "gguf_proxy": [], "handler": []}


@pytest.mark.parametrize("path", ["/api/chat", "/v1/chat/completions"])
def test_a_chat_model_that_is_only_a_namespace_is_400(server, monkeypatch, path):
    calls = _model_route_spied(server, monkeypatch, "chat_ollama", "ChatEndpointHandler", path,
                               {"model": "ns/", "messages": [{"role": "user", "content": "q"}]})
    with pytest.raises(server.ApiError) as info:
        server.chat_ollama()
    assert_api_error(info.value, 400, "Invalid model name", "invalid_request_error", "model")
    assert calls["handler"] == []


@pytest.mark.parametrize("route, handler_name, path, body", MODEL_ROUTES, ids=[r[2] for r in MODEL_ROUTES])
def test_a_named_model_still_reaches_the_gguf_lookup_and_the_handler(server, monkeypatch, route, handler_name,
                                                                     path, body):
    """Control for the empty records in the tests above."""
    calls = _model_route_spied(server, monkeypatch, route, handler_name, path, {**body, "model": "m"})
    getattr(server, route)()
    assert calls["gguf_lookup"] == ["m"]
    assert [c["model_name"] for c in calls["handler"]] == ["m"]


class RawBodyRequest:
    """Copies Werkzeug's get_json(force=True). Invalid JSON, also an empty body, raises, or gives None
    with silent=True. `_unexpected_error_is_500` turns an exception into a 500. Valid JSON
    comes back as parsed, also if it is not an object."""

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
    calls = _model_route_spied(server, monkeypatch, route, handler_name, path, {})
    monkeypatch.setattr(server, "request", RawBodyRequest(path, json.dumps({**body, "model": "m"}).encode()))
    getattr(server, route)()
    assert [c["model_name"] for c in calls["handler"]] == ["m"]


@pytest.mark.parametrize("name, stripped", [("good", "good"), ("ns/good", "good"), ("ns/m\nx", "m\nx")],
                         ids=["plain", "namespace", "namespace-newline"])
@pytest.mark.parametrize("route, handler_name, path, body", BODY_ROUTES, ids=[r[2] for r in BODY_ROUTES])
def test_the_gguf_lookup_and_the_handler_get_the_name_without_its_namespace(server, monkeypatch, route, handler_name,
                                                                            path, body, name, stripped):
    """The newline case fails for a namespace regex such as ".*/(.*)", whose `.` stops at a newline:
    the handler would get "m", a name that the name check did not see."""
    calls = _model_route_spied(server, monkeypatch, route, handler_name, path, {**body, "model": name})
    getattr(server, route)()
    assert calls["gguf_lookup"] == [stripped]
    assert [c["model_name"] for c in calls["handler"]] == [stripped]


@pytest.mark.parametrize("converter, body", [("openai_to_ollama_chat_request", {"messages": []}),
                                             ("openai_to_ollama_generate_request", {"prompt": "q"})])
def test_the_v1_converters_do_not_make_up_a_model(monkeypatch, converter, body):
    from test_tool_calls import _load_format_utils
    assert getattr(_load_format_utils(monkeypatch), converter)(body)["model"] is None


BAD_MESSAGES = [("missing", {}), ("empty", {"messages": []}), ("null", {"messages": None}),
                ("string", {"messages": "hi"}), ("object", {"messages": {}})]


def _chat_spied(server, manager, monkeypatch, path, data):
    """_model_route_spied for chat_ollama. "stop_worker" has the calls of unload_when_idle."""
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
    """Ollama middleware/openai.go, ChatMiddleware. On /api/chat, missing, null or empty messages load
    the model."""
    calls = _chat_spied(server, manager, monkeypatch, "/v1/chat/completions", {"model": "m", **bad})
    with pytest.raises(server.ApiError) as info:
        server.chat_ollama()
    assert_api_error(info.value, 400, "Missing messages", "invalid_request_error", "messages")
    assert (calls["converter"], calls["handler"], calls["stop_worker"]) == ([], [], [])


def _reasoning_messages(role, reasoning):
    """The message under test comes second, because the route must check each message."""
    return [{"role": "user", "content": "q"}, {"role": role, "content": "a", "reasoning": reasoning}]


@pytest.mark.parametrize("reasoning", [5, 0, True, False, ["r"], [], {"effort": "high"}, {}],
                         ids=["number", "zero", "true", "false", "list", "empty-list", "object", "empty-object"])
@pytest.mark.parametrize("role", ["system", "developer", "user", "assistant", "tool"])
def test_v1_chat_with_a_message_reasoning_that_is_no_string_is_400_and_loads_nothing(server, manager, monkeypatch,
                                                                                     role, reasoning):
    """Ollama openai/openai.go, Message: the reasoning is a string for each role."""
    calls = _chat_spied(server, manager, monkeypatch, "/v1/chat/completions",
                        {"model": "m", "messages": _reasoning_messages(role, reasoning)})
    with pytest.raises(server.ApiError) as info:
        server.chat_ollama()
    assert_api_error(info.value, 400, "reasoning must be a string", "invalid_request_error", "messages")
    assert (calls["converter"], calls["handler"]) == ([], [])      # the handler loads the model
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
    """Ollama api/types.go, Message, has no such field."""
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


def _tool_loop(*turns):
    """The messages of a client that sends its earlier tool calls back. Each turn is a list with the
    arguments of its calls."""
    messages = [{"role": "user", "content": "q"}]
    for turn in turns:
        messages.append({"role": "assistant", "content": None, "tool_calls": [
            {"id": f"c{n}", "type": "function", "function": {"name": "f", "arguments": arguments}}
            for n, arguments in enumerate(turn)]})
        messages += [{"role": "tool", "tool_call_id": f"c{n}", "content": "42"} for n in range(len(turn))]
    return messages


@pytest.mark.parametrize("sent, objects", [
    (_tool_loop(['{"a": 1}']), _tool_loop([{"a": 1}])),
    (_tool_loop(['{"a": "é"}', "{}"]), _tool_loop([{"a": "é"}, {}])),
    (_tool_loop(['{"a": 1}'], ['{"b": [2]}']), _tool_loop([{"a": 1}], [{"b": [2]}])),
    (_tool_loop([{"a": 1}]), _tool_loop([{"a": 1}])),
], ids=["one-call", "two-calls", "two-turns", "already-an-object"])
def test_v1_chat_gives_the_arguments_of_earlier_tool_calls_to_the_template_as_objects(server, manager, monkeypatch,
                                                                                      sent, objects):
    calls = _chat_spied(server, manager, monkeypatch, "/v1/chat/completions",
                        {"model": "m", "messages": copy.deepcopy(sent)})
    server.chat_ollama()
    (call,) = calls["handler"]
    assert prepared_messages(monkeypatch, call["messages"]) == objects


@pytest.mark.parametrize("arguments", ['abc', '"abc"', "[1]", "null", "", '{"a":' * 100_000, '{"a": NaN}', None, 5],
                         ids=["text", "json-string", "json-list", "json-null", "empty", "nested-too-deep", "nan",
                              "null", "number"])
def test_v1_chat_with_tool_call_arguments_that_are_no_object_is_400_and_loads_nothing(server, manager, monkeypatch,
                                                                                      arguments):
    """Ollama openai/openai.go, FromCompletionToolCall. The bad call comes last, because the route must
    check each call."""
    calls = _chat_spied(server, manager, monkeypatch, "/v1/chat/completions",
                        {"model": "m", "messages": _tool_loop(['{"a": 1}'], ['{"a": 1}', arguments])})
    with pytest.raises(server.ApiError) as info:
        server.chat_ollama()
    assert_api_error(info.value, 400, "invalid tool call arguments", "invalid_request_error", "messages")
    assert (calls["converter"], calls["handler"]) == ([], [])      # the handler loads the model


def test_v1_chat_checks_the_tool_calls_of_a_message_that_is_not_from_the_assistant(server, manager, monkeypatch):
    """As in Ollama (openai/openai.go, FromChatRequest)."""
    message = {"role": "tool", "content": "a", "tool_calls": [{"function": {"name": "f", "arguments": "abc"}}]}
    _chat_spied(server, manager, monkeypatch, "/v1/chat/completions", {"model": "m", "messages": [message]})
    with pytest.raises(server.ApiError) as info:
        server.chat_ollama()
    assert_api_error(info.value, 400, "invalid tool call arguments", "invalid_request_error", "messages")


def test_the_tool_calls_that_v1_sent_are_accepted_when_they_come_back(server, manager, monkeypatch):
    from test_tool_calls import _load_format_utils
    format_utils = _load_format_utils(monkeypatch)
    written = [{"a": "é"}, '{"a": 1}', None, "Paris", [1], {"a": float("nan")}]
    text = "".join(json.dumps({"name": "f", "arguments": arguments}) for arguments in written)
    tool_calls = format_utils.get_tool_calls(text)
    _server_utils(monkeypatch, [])._set_id_and_index(tool_calls)
    answer = format_utils.ollama_chat_to_openai_v1_chat_completion(
        {"message": {"role": "assistant", "content": "", "tool_calls": tool_calls}})
    message = answer["choices"][0]["message"]
    calls = _chat_spied(server, manager, monkeypatch, "/v1/chat/completions", {"model": "m", "messages": [message]})
    server.chat_ollama()
    (call,) = calls["handler"]
    assert [c["function"]["arguments"] for c in call["messages"][0]["tool_calls"]] == [{"a": "é"}, {"a": 1}]


@pytest.mark.parametrize("call", ["f", {}, {"function": None}, {"function": {"name": "f"}}],
                         ids=["string", "empty", "null-function", "no-arguments"])
def test_v1_chat_with_a_tool_call_without_arguments_is_400(server, manager, monkeypatch, call):
    """In Ollama, missing arguments are an empty string, which is not JSON. A call that is no object
    fails when Ollama decodes the body, also with a 400."""
    _chat_spied(server, manager, monkeypatch, "/v1/chat/completions",
                {"model": "m", "messages": [{"role": "assistant", "content": "", "tool_calls": [call]}]})
    with pytest.raises(server.ApiError) as info:
        server.chat_ollama()
    assert_api_error(info.value, 400, "invalid tool call arguments", "invalid_request_error", "messages")


@pytest.mark.parametrize("tool_calls", [None, [], "x", {"a": 1}, 5], ids=["null", "empty", "string", "object", "number"])
def test_v1_chat_with_tool_calls_that_are_no_list_of_calls_reaches_the_handler(server, manager, monkeypatch, tool_calls):
    message = {"role": "assistant", "content": "a", "tool_calls": tool_calls}
    calls = _chat_spied(server, manager, monkeypatch, "/v1/chat/completions", {"model": "m", "messages": [message]})
    server.chat_ollama()
    assert [c["messages"][0]["tool_calls"] for c in calls["handler"]] == [tool_calls]


@pytest.mark.parametrize("arguments", [{"a": 1}, '{"a": 1}'], ids=["object", "string"])
def test_api_chat_does_not_change_the_arguments_of_earlier_tool_calls(server, manager, monkeypatch, arguments):
    calls = _chat_spied(server, manager, monkeypatch, "/api/chat", {"model": "m", "messages": _tool_loop([arguments])})
    server.chat_ollama()
    assert [c["messages"] for c in calls["handler"]] == [_tool_loop([arguments])]


@pytest.mark.parametrize("arguments", ['{"a": 1}', "abc"], ids=["object", "no-json"])
def test_v1_chat_for_a_gguf_model_leaves_the_tool_calls_to_llama_server(server, manager, monkeypatch, arguments):
    data = {"model": "m", "messages": _tool_loop([arguments])}
    calls = _chat_spied(server, manager, monkeypatch, "/v1/chat/completions", data)
    monkeypatch.setattr(server, "is_gguf_model", lambda name: True)
    server.chat_ollama()
    assert (calls["gguf_proxy"], calls["handler"]) == ([(server.request,)], [])
    assert data["messages"] == _tool_loop([arguments])


def test_v1_chat_without_model_and_messages_reports_the_model(server, manager, monkeypatch):
    """An error has only one `param`, so the first check decides which field it names."""
    _chat_spied(server, manager, monkeypatch, "/v1/chat/completions", {})
    with pytest.raises(server.ApiError) as info:
        server.chat_ollama()
    assert info.value.param == "model"


@pytest.mark.parametrize("data", [{"model": "m"}, {"model": "m", "messages": []}], ids=["missing", "empty"])
def test_api_chat_with_no_messages_reaches_the_handler_as_a_load(server, manager, monkeypatch, data):
    """For messages=None, the handler only loads the model (Ollama server/routes.go, ChatHandler)."""
    calls = _chat_spied(server, manager, monkeypatch, "/api/chat", data)
    server.chat_ollama()
    assert ([c["messages"] for c in calls["handler"]], calls["stop_worker"]) == ([None], [])


@pytest.mark.parametrize("prompt", [[1212, 318], [[1212], [318]], ["a", 5], ["a", "b"], [], 0, False, {"text": "a"}],
                         ids=["token-ids", "token-id-lists", "mixed-list", "texts", "empty-list", "number", "bool",
                              "object"])
def test_v1_completions_with_a_prompt_that_is_no_text_is_400_before_the_load(server, monkeypatch, prompt):
    """As in Ollama (openai/openai.go, CompletionRequest). OpenAI accepts lists of texts and token ids
    (openapi.yaml, CreateCompletionRequest)."""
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
    calls = _model_route_spied(server, monkeypatch, "embeddings_ollama", "EmbedEndpointHandler", path,
                               {"model": "m", **fields})
    monkeypatch.setattr(server, "is_gguf_model", lambda name: True)
    server.embeddings_ollama()
    assert (calls["gguf_proxy"], calls["handler"]) == ([(server.request,)], [])


@pytest.mark.parametrize("route, handler_name, path, body", BODY_ROUTES, ids=[r[2] for r in BODY_ROUTES])
def test_an_unexpected_exception_of_a_handler_is_a_fixed_500_and_a_traceback_in_the_log(
        server, monkeypatch, caplog, route, handler_name, path, body):
    """Proves too that the route has `_unexpected_error_is_500`. So in the test of an ApiError of the
    handler, that error goes through the `except ApiError` of the decorator."""
    error = path_error()

    def handle_request(**kwargs):
        raise error

    _model_route_spied(server, monkeypatch, route, handler_name, path, {**body, "model": "m"})
    monkeypatch.setattr(sys.modules["rkllama.api.server_utils"], handler_name,
                        types.SimpleNamespace(handle_request=handle_request))
    record = assert_fixed_500_and_traceback(server, caplog, path, getattr(server, route), error)
    assert record.getMessage() == f"Error in {route}"


ROUTE_PATHS = [(r[0], r[2]) for r in BODY_ROUTES] + RKNN_ROUTES


@pytest.mark.parametrize("route, path", ROUTE_PATHS, ids=[path for _, path in ROUTE_PATHS])
def test_flask_gets_the_decorated_route_under_its_own_name(server, route, path):
    """The other tests call the function of the module, so they also pass if `_unexpected_error_is_500`
    is above `@app.route` and Flask has the function without it. Flask uses the name as the endpoint
    and refuses two functions with the same one. The fake Flask does not."""
    assert server.app.routes[path] is getattr(server, route)
    assert server.app.routes[path].__name__ == route


def test_every_text_path_has_translators(server):
    text_routes = (server.generate_ollama, server.chat_ollama, server.embeddings_ollama)
    assert set(server.ROUTES) == {path for path, func in server.app.routes.items() if func in text_routes}


def _gguf_chat(stream=False):
    return FakeRequest("/v1/chat/completions",
                       {"model": MODEL, "stream": stream, "messages": [{"role": "user", "content": "hi"}]})


def test_a_gguf_model_without_llamacpp_is_500_api_error(server, manager, monkeypatch, tmp_path, caplog):
    import rkllama.config
    monkeypatch.setattr(rkllama.config, "get_path", lambda key: None if key == "llamacpp" else str(tmp_path))
    caplog.set_level(logging.ERROR, logger="rkllama.server")
    with pytest.raises(server.ApiError) as info:
        server.forward_request_to_llama_cpp_worker(_gguf_chat())
    assert_api_error(info.value, 500,
                     "Missing llama-server. Must set with the flag --llamacpp when start the rkllama_server")
    assert (manager.begin_calls, manager.end_calls) == (0, 0)
    [record] = [r for r in caplog.records if r.name == "rkllama.server"]
    assert "--llamacpp" in record.getMessage()
    assert record.exc_info is None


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


@pytest.mark.parametrize("error", [requests.ConnectionError("connection refused"), path_error()],
                         ids=["refused", "path"])
def test_a_gguf_proxy_failure_is_a_fixed_500_logged_and_released_once(server, manager, monkeypatch, caplog, error):
    manager.add_loaded_worker(MODEL, PORT)

    def fake_post(url, **kwargs):
        raise error

    request = _gguf_chat()
    monkeypatch.setattr(server, "request", request)
    monkeypatch.setattr(server.requests, "post", fake_post)
    record = assert_fixed_500_and_traceback(server, caplog, request.path,
                                            lambda: server.forward_request_to_llama_cpp_worker(request), error)
    assert record.getMessage() == f"Error routing to llama-server for model '{MODEL}': {error}"
    assert (manager.begin_calls, manager.end_calls, manager.busy[MODEL]) == (1, 1, 0)


def test_a_gguf_proxy_answer_is_still_returned(server, manager, monkeypatch):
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
    """Control for the 404 tests below."""
    response, status = server.list_openai_model("known")
    assert status == 200
    assert json.loads(response.response)["id"] == "known"


def test_an_unknown_openai_model_is_404_not_found(server, models_dir):
    with pytest.raises(server.ApiError) as info:
        server.list_openai_model("unknown")
    assert_api_error(info.value, 404, "Model 'unknown' not found", "not_found_error")


def test_an_openai_model_without_a_models_directory_is_404_not_found(server, monkeypatch, tmp_path):
    import rkllama.config
    monkeypatch.setattr(rkllama.config, "get_path", lambda key: str(tmp_path / "missing"))
    with pytest.raises(server.ApiError) as info:
        server.list_openai_model("known")
    assert_api_error(info.value, 404, "Model 'known' not found", "not_found_error")


def real_loader(server):
    """Stands for WorkerManager.load_and_begin_request of a model that is not loaded, with the real
    load_model."""
    def load(model_name, options=None, request_id=None):
        return server.load_model(model_name, request_options=options, loaded_by="test")[1]
    return load


@pytest.fixture(params=["missing", "plain-file"])
def unknown_model(request, tmp_path):
    if request.param == "plain-file":
        (tmp_path / "unknown").write_bytes(b"")
    return "unknown"


NOT_FOUND = "Model 'unknown' not found"


def _error_of_the_path(path, message, type):
    if path.startswith("/v1/"):
        return {"error": {"message": message, "type": type, "param": None, "code": None}}
    return {"error": message}


def _load_error_at_route(monkeypatch, tmp_path, caplog, endpoint, path, stream, model, is_rkllm=True):
    """The (status, body) of a route whose model does not load. Checks its two log lines and that no
    busy mark is released."""
    from test_answer_at_route import ROUTES as ANSWER_ROUTES, _request, _route
    caplog.set_level(logging.INFO, logger="rkllama.request")
    worker = ScriptedManager([], "finished")
    server, _ = _route(monkeypatch, tmp_path, worker)
    monkeypatch.setattr(server, "is_rkllm_model", lambda name: is_rkllm)
    worker.load_and_begin_request = real_loader(server)
    monkeypatch.setattr(server, "request", FakeRequest(path, dict(_request(endpoint, stream), model=model)))
    with pytest.raises(server.ApiError) as info:
        getattr(server, ANSWER_ROUTES[endpoint][0])()
    response, status = server.handle_api_error(info.value)
    _, end = one_start_and_one_end(caplog)
    assert (end["outcome"], end["tokens"], worker.ended) == ("error", "-", 0)
    return status, json.loads(response.get_data())


LOADING_ROUTES = [("chat", "/api/chat"), ("chat", "/v1/chat/completions"), ("generate", "/api/generate"),
                  ("generate", "/v1/completions"), ("embed", "/api/embed"), ("embed", "/v1/embeddings")]
LOADING_IDS = [path for _, path in LOADING_ROUTES]


@pytest.mark.parametrize("endpoint, path, stream", [
    (endpoint, path, stream) for endpoint, path in LOADING_ROUTES
    for stream in ([False] if endpoint == "embed" else [False, True])])
def test_an_unknown_model_is_404_not_found(monkeypatch, tmp_path, caplog, unknown_model, endpoint, path, stream):
    assert _load_error_at_route(monkeypatch, tmp_path, caplog, endpoint, path, stream, unknown_model) == (
        404, _error_of_the_path(path, NOT_FOUND, "not_found_error"))


@pytest.mark.parametrize("endpoint, path", LOADING_ROUTES, ids=LOADING_IDS)
def test_a_model_directory_that_does_not_load_is_500(monkeypatch, tmp_path, caplog, endpoint, path):
    (tmp_path / "broken").mkdir()
    message = "Failed to load model 'broken': Modelfile not found in 'broken' directory."
    assert _load_error_at_route(monkeypatch, tmp_path, caplog, endpoint, path, False, "broken") == (
        500, _error_of_the_path(path, message, "api_error"))


NO_MODEL_FILE = "Model file not found in 'empty' directory"


@pytest.mark.parametrize("endpoint, path", LOADING_ROUTES, ids=LOADING_IDS)
def test_a_model_directory_without_a_model_file_is_404(monkeypatch, tmp_path, caplog, endpoint, path):
    (tmp_path / "empty").mkdir()
    assert _load_error_at_route(monkeypatch, tmp_path, caplog, endpoint, path, False, "empty", is_rkllm=False) == (
        404, _error_of_the_path(path, NO_MODEL_FILE, "not_found_error"))


AUDIO_ROUTES = [(route, path) for route, path in RKNN_ROUTES if "/audio/" in path]


@pytest.mark.parametrize("route, path", AUDIO_ROUTES, ids=[path for _, path in AUDIO_ROUTES])
def test_a_model_directory_without_a_model_file_on_an_audio_route_is_404(server, manager, monkeypatch, tmp_path,
                                                                         rknn_handlers, route, path):
    (tmp_path / "empty").mkdir()
    (tmp_path / "empty" / "whisper.ini").touch()
    for name in ("is_rkllm_model", "is_gguf_model"):
        monkeypatch.setattr(server, name, lambda model: False)
    manager.load_and_begin_request = real_loader(server)
    monkeypatch.setattr(server, "request", _rknn_request(path, "empty"))
    with pytest.raises(server.ApiError) as info:
        getattr(server, route)()
    assert_api_error(info.value, 404, NO_MODEL_FILE, "not_found_error")
    assert all(handler.calls == [] for handler in rknn_handlers.values())


@pytest.mark.parametrize("route, path", RKNN_ROUTES, ids=[path for _, path in RKNN_ROUTES])
def test_an_unknown_model_on_an_rknn_route_is_404_before_the_handler(server, manager, monkeypatch, rknn_handlers,
                                                                     unknown_model, route, path):
    """The image handler unloads all RKNN models, so the check must come first."""
    manager.load_and_begin_request = real_loader(server)
    monkeypatch.setattr(server, "request", _rknn_request(path, unknown_model))
    with pytest.raises(server.ApiError) as info:
        getattr(server, route)()
    assert_api_error(info.value, 404, NOT_FOUND, "not_found_error")
    assert all(handler.calls == [] for handler in rknn_handlers.values())
    assert manager.end_calls == 0


@pytest.mark.parametrize("route, path", RKNN_ROUTES, ids=[path for _, path in RKNN_ROUTES])
def test_an_unexpected_exception_on_an_rknn_route_is_a_fixed_500_and_a_traceback_in_the_log(
        server, manager, monkeypatch, caplog, tmp_path, rknn_handlers, route, path):
    error = path_error()

    def handle_request(cls, **kwargs):
        raise error

    for handler in rknn_handlers.values():
        monkeypatch.setattr(handler, "handle_request", classmethod(handle_request))
    (tmp_path / "m").mkdir()
    (tmp_path / "m" / "whisper.ini").write_bytes(b"")
    monkeypatch.setattr(server, "request", _rknn_request(path, "m"))
    record = assert_fixed_500_and_traceback(server, caplog, path, getattr(server, route), error)
    assert record.getMessage() == f"Error in {route}"
    assert manager.begin_calls == manager.end_calls


@pytest.mark.parametrize("bad_id, raw", BAD_BODIES, ids=[b[0] for b in BAD_BODIES])
@pytest.mark.parametrize("route, path", RKNN_ROUTES[:2], ids=[path for _, path in RKNN_ROUTES[:2]])
def test_an_image_or_speech_body_that_is_not_a_json_object_is_400(server, manager, monkeypatch, rknn_handlers,
                                                                  route, path, bad_id, raw):
    monkeypatch.setattr(server, "request", RawBodyRequest(path, raw))
    with pytest.raises(server.ApiError) as info:
        getattr(server, route)()
    assert_api_error(info.value, 400, "Request body must be a JSON object", "invalid_request_error")
    assert manager.begin_calls == 0


def test_a_transcription_with_a_stream_that_is_no_boolean_is_400(server, manager, monkeypatch, rknn_handlers):
    request = _rknn_request("/v1/audio/transcriptions", "m")
    request.form["stream"] = "maybe"
    monkeypatch.setattr(server, "request", request)

    def strtobool(value):
        raise ValueError(f"invalid truth value {value!r}")

    monkeypatch.setattr(server, "strtobool", strtobool)
    with pytest.raises(server.ApiError) as info:
        server.generate_transcriptions_openai()
    assert_api_error(info.value, 400, "stream must be true or false", "invalid_request_error", "stream")
    assert manager.begin_calls == 0


@pytest.mark.parametrize("route, path", RKNN_ROUTES[2:], ids=[path for _, path in RKNN_ROUTES[2:]])
def test_a_transcription_or_translation_without_a_file_is_400(server, manager, monkeypatch, rknn_handlers, route, path):
    request = _rknn_request(path, "m")
    request.files = {}
    monkeypatch.setattr(server, "request", request)
    with pytest.raises(server.ApiError) as info:
        getattr(server, route)()
    assert_api_error(info.value, 400, "file field missing", "invalid_request_error", "file")
    assert manager.begin_calls == 0


@pytest.mark.parametrize("handler, kwargs, message, param", [
    ("GenerateImageEndpointHandler",
     dict(prompt="p", stream=True, size="512x512", response_format="url", output_format="png", num_images=1, seed=1,
          num_inference_steps=1, guidance_scale=1, base_url="http://h/"), "Streaming not supported yet for image generation", "stream"),
    ("GenerateSpeechEndpointHandler", dict(input="i", voice="v", response_format="wav", stream_format="sse", speed=None),
     "Streaming not supported yet for audio generation", "stream_format"),
    ("GenerateTranscriptionsEndpointHandler", dict(file=b"f", language="en", response_format="text", stream=True),
     "Streaming not supported yet for audio transcription", "stream"),
], ids=["image", "speech", "transcription"])
def test_a_stream_of_an_rknn_model_is_400(sm, handler, kwargs, message, param):
    err = raised(sm, None, lambda: getattr(sm, handler).handle_request(model_name="m", **kwargs))
    assert_bodies(sm, err, 400, message, {"type": "invalid_request_error", "param": param, "code": None})


MODEL_MARKERS = ["x.rkllm", "x.rknn", "x.gguf", "unet", "whisper.ini", "mms_tts.json", "omniasr.txt", "piper.json"]


@pytest.mark.parametrize("marker", MODEL_MARKERS)
def test_a_listed_openai_model_is_retrieved_as_its_list_entry(server, tmp_path, marker):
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
    assert_api_error(info.value, 404, "Model 'plain' not found", "not_found_error")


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
    monkeypatch.setattr(server, "request", FakeRequest(path, data))
    monkeypatch.setattr(server, "is_gguf_model", lambda name: False)
    monkeypatch.setattr(server, "get_model_full_options", lambda name, path, options: options)
    monkeypatch.setattr(server, "openai_to_ollama_chat_request", lambda d: d)
    monkeypatch.setattr(server, "openai_to_ollama_generate_request", lambda d: d)
    # Calls convert, as _with_loaded_model does
    monkeypatch.setattr(sys.modules["rkllama.api.server_utils"], handler_name,
                        types.SimpleNamespace(handle_request=lambda *a, convert=None, **kw: convert(("body", 200))),
                        raising=False)
    failure = RuntimeError("convert failed")

    def convert(*args, **kwargs):
        raise failure

    monkeypatch.setattr(server, converter, convert)
    with pytest.raises(server.ApiError) as info:
        getattr(server, route)()
    assert (info.value.status, info.value.message, info.value.type) == (500, INTERNAL_ERROR, "api_error")
    assert info.value.__cause__ is failure


@pytest.mark.parametrize("route, handler_name, path, converter, data", CONVERTING_ROUTES,
                         ids=[r[0] for r in CONVERTING_ROUTES])
def test_a_failing_openai_conversion_is_logged_as_an_error(monkeypatch, tmp_path, caplog, route, handler_name,
                                                           path, converter, data):
    """The handler sets the outcome "finished" before the conversion, so the error must replace it."""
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
