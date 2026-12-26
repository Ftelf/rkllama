"""The number options of a request, from the body to the values that the RKLLM runtime gets.

As Ollama: api/types.go, Options.FromMap, for the options of /api, and openai/openai.go,
ChatCompletionRequest and CompletionRequest, for the fields of /v1.
"""
import json

import pytest

from test_api_errors import _model_route_spied, assert_api_error, manager, server  # noqa: F401
from test_context_length import _model_utils
from test_gguf_proxy_busy import _real_model_utils
from test_rkllm_domain_id import _real_rkllm_module

CHAT = {"messages": [{"role": "user", "content": "q"}]}
ROUTES = {"/api/chat": ("chat_ollama", "ChatEndpointHandler", CHAT),
          "/api/generate": ("generate_ollama", "GenerateEndpointHandler", {"prompt": "q"}),
          "/api/embed": ("embeddings_ollama", "EmbedEndpointHandler", {"input": "q"}),
          "/api/embeddings": ("embeddings_ollama", "EmbedEndpointHandler", {"prompt": "q"}),
          "/v1/chat/completions": ("chat_ollama", "ChatEndpointHandler", CHAT),
          "/v1/completions": ("generate_ollama", "GenerateEndpointHandler", {"prompt": "q"}),
          "/v1/embeddings": ("embeddings_ollama", "EmbedEndpointHandler", {"input": "q"})}
API_ROUTES = [path for path in ROUTES if path.startswith("/api/")]
V1_TEXT_ROUTES = ["/v1/chat/completions", "/v1/completions"]
INTEGERS = ["num_ctx", "num_predict", "max_new_tokens", "top_k", "mirostat"]
FLOATS = ["temperature", "top_p", "repeat_penalty", "frequency_penalty", "presence_penalty", "mirostat_tau", "mirostat_eta"]
TOO_LARGE = json.loads("1e999")


def _prepare(server, monkeypatch, path, body):
    route, handler_name, main_field = ROUTES[path]
    calls = _model_route_spied(server, monkeypatch, route, handler_name, path, {"model": "m", **main_field, **body})
    monkeypatch.setattr(server, "get_model_full_options", _real_model_utils().get_model_full_options)
    return getattr(server, route), calls


def _options(server, monkeypatch, path, body):
    """The options that the handler gets. The handler gives them to the load and to the run."""
    route, calls = _prepare(server, monkeypatch, path, body)
    route()
    [call] = calls["handler"]
    return call["options"]


def _rejected(server, monkeypatch, path, body):
    route, calls = _prepare(server, monkeypatch, path, body)
    with pytest.raises(server.ApiError) as info:
        route()
    assert calls["handler"] == [], "the handler loads the model and sends the task"
    return info.value


def _runtime_values(monkeypatch, options):
    rkllm = _real_rkllm_module(monkeypatch)
    sampling, max_new_tokens = rkllm.RKLLM.get_sampling_parameters(None, options)
    return sampling, max_new_tokens


def test_a_float_of_an_integer_option_reaches_the_runtime_as_an_integer(server, monkeypatch):
    options = _options(server, monkeypatch, "/api/generate",
                       {"options": {"num_predict": 12.0, "top_k": 40.0, "mirostat": 1.9, "temperature": 0.5}})
    sampling, max_new_tokens = _runtime_values(monkeypatch, options)
    assert (max_new_tokens, sampling.top_k, sampling.mirostat, sampling.temperature) == (12, 40, 1, 0.5)


def test_each_number_option_refuses_any_other_type():
    model_utils = _model_utils()
    for option in INTEGERS + FLOATS:
        for value in ("hot", "40", "", True, [1], {}):
            with pytest.raises(model_utils.ApiError) as info:
                model_utils.check_number_options({option: value}, 500)
            kind = "integer" if option in INTEGERS else "float32"
            assert (info.value.status, info.value.message) == (500, f'option "{option}" must be of type {kind}'), value


@pytest.mark.parametrize("path, status", [(path, 500) for path in API_ROUTES] + [("/v1/embeddings", 400)])
def test_the_status_of_a_wrong_type_depends_on_the_protocol(server, monkeypatch, path, status):
    err = _rejected(server, monkeypatch, path, {"options": {"num_ctx": "4096"}})
    assert (err.status, err.message) == (status, 'option "num_ctx" must be of type integer')


@pytest.mark.parametrize("path, field, value, kind", [
    (path, field, value, kind) for path in V1_TEXT_ROUTES for field, value, kind in [
        ("temperature", "hot", "float32"), ("max_tokens", 12.0, "integer")]
] + [("/v1/chat/completions", "max_tokens", True, "integer"),
     ("/v1/chat/completions", "max_tokens", 10 ** 400, "integer"),
     ("/v1/chat/completions", "max_completion_tokens", 10 ** 400, "integer")])
def test_a_wrong_type_of_a_v1_field_is_400_with_its_name(server, monkeypatch, path, field, value, kind):
    err = _rejected(server, monkeypatch, path, {field: value})
    message = f'option "{field}" must be of type {kind}'
    assert_api_error(err, 400, message, "invalid_request_error", field)
    response, _ = server.handle_api_error(err)
    assert json.loads(response.response) == {
        "error": {"message": message, "type": "invalid_request_error", "param": field, "code": None}}


@pytest.mark.parametrize("path", V1_TEXT_ROUTES)
def test_valid_v1_fields_reach_the_runtime(server, monkeypatch, path):
    options = _options(server, monkeypatch, path, {"max_tokens": 12, "top_k": 40.0, "temperature": 1, "top_p": None})
    sampling, max_new_tokens = _runtime_values(monkeypatch, options)
    assert (max_new_tokens, sampling.top_k, sampling.temperature) == (12, 40, 1.0)


@pytest.mark.parametrize("path, body, name", [
    ("/api/embed", {"options": {"num_ctx": TOO_LARGE}}, "num_ctx"),
    ("/api/chat", {"options": {"temperature": 10 ** 400}}, "temperature"),
    ("/v1/completions", {"temperature": TOO_LARGE}, "temperature")])
def test_a_number_that_fits_no_float64_is_400(server, monkeypatch, path, body, name):
    err = _rejected(server, monkeypatch, path, body)
    assert_api_error(err, 400, f'option "{name}" must be a finite number', "invalid_request_error", name)


@pytest.mark.parametrize("path, options", [(path, "x") for path in API_ROUTES] + [("/api/chat", [])])
def test_options_that_are_no_object_are_400(server, monkeypatch, path, options):
    err = _rejected(server, monkeypatch, path, {"options": options})
    assert_api_error(err, 400, "options must be an object", "invalid_request_error", "options")


@pytest.mark.parametrize("options", [None, {"num_ctx": None, "unknown": "x", "seed": "x"}], ids=["null", "null-and-unknown"])
def test_null_and_unknown_options_change_no_number(server, monkeypatch, options):
    options = _options(server, monkeypatch, "/api/chat", {"options": options})
    defaults = _options(server, monkeypatch, "/api/chat", {})
    assert {name: options[name] for name in defaults} == defaults


def test_a_number_in_quotes_in_the_modelfile_is_accepted(server, monkeypatch, tmp_path):
    (tmp_path / "m").mkdir()
    (tmp_path / "m" / "Modelfile").write_text('TOP_K="7"\nTEMPERATURE=0.25\n')
    sampling, _ = _runtime_values(monkeypatch, _options(server, monkeypatch, "/api/chat", {}))
    assert (sampling.top_k, sampling.temperature) == (7, 0.25)


@pytest.mark.parametrize("options, unloads", [({"num_ctx": "x"}, True), ("x", False)], ids=["wrong-number", "no-object"])
def test_an_unload_request_reads_only_the_type_of_options(server, manager, monkeypatch, tmp_path, options, unloads):
    """Ollama refuses options that are no object when it decodes the body, and checks the numbers only for a
    load (server/routes.go, ChatHandler)."""
    (tmp_path / "m").mkdir()
    stops = []
    manager.unload_when_idle = lambda *args, **kwargs: stops.append(args)
    route, calls = _prepare(server, monkeypatch, "/api/chat", {"messages": [], "keep_alive": 0, "options": options})
    monkeypatch.setattr(server, "ollama_empty_answer", lambda *args, **kwargs: {})
    if unloads:
        assert route()[1] == 200
    else:
        with pytest.raises(server.ApiError):
            route()
    assert (bool(stops), calls["handler"]) == (unloads, [])


@pytest.mark.parametrize("max_tokens, max_completion_tokens, limit", [(50, None, 50), (50, 60, 60)])
def test_a_null_token_limit_does_not_replace_the_other_one(server, monkeypatch, max_tokens, max_completion_tokens, limit):
    options = _options(server, monkeypatch, "/v1/chat/completions",
                       {"max_tokens": max_tokens, "max_completion_tokens": max_completion_tokens})
    assert _runtime_values(monkeypatch, options)[1] == limit
