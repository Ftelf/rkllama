"""The number options of a request, from the body to the values that the RKLLM runtime gets.

As Ollama: api/types.go, Options.FromMap, for the options of /api, and openai/openai.go,
ChatCompletionRequest and CompletionRequest, for the fields of /v1.
"""
import json
import sys

import pytest

from test_api_errors import _model_route_spied, assert_api_error, manager, server  # noqa: F401
from test_context_length import _model_utils
from test_gguf_proxy_busy import _real_model_utils
from test_request_log import ScriptedManager, chat, generate, one_start_and_one_end, sm  # noqa: F401
from test_rkllm_domain_id import _load_model, _real_rkllm_module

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


@pytest.mark.parametrize("path", V1_TEXT_ROUTES)
def test_each_v1_field_changes_only_its_own_option(server, monkeypatch, path):
    fields = {"temperature": 0.25, "top_p": 0.35, "top_k": 8, "presence_penalty": 0.45, "frequency_penalty": 0.55, "max_tokens": 12}
    if path == "/v1/chat/completions":
        fields["max_completion_tokens"] = 13
    defaults = _options(server, monkeypatch, path, {})
    for field, sent in fields.items():
        options = _options(server, monkeypatch, path, {field: sent})
        changed = {name: str(value) for name, value in options.items() if str(value) != str(defaults.get(name))}
        option = "max_new_tokens" if field in ("max_tokens", "max_completion_tokens") else field
        assert changed == {option: str(sent)}, field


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
    _model_with_modelfile(tmp_path, 'TOP_K="7"\nTEMPERATURE=0.25\n')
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


def _model_with_modelfile(tmp_path, text):
    (tmp_path / "m").mkdir()
    (tmp_path / "m" / "Modelfile").write_text(text)


@pytest.mark.parametrize("modelfile, request_options, expected", [
    ("NUM_PREDICT=5", {}, "5"),
    ("NUM_PREDICT=-1", {}, "-1"),
    ("NUM_PREDICT=5\nMAX_NEW_TOKENS=9", {}, "5"),
    ("MAX_NEW_TOKENS=9\nNUM_PREDICT=5", {}, "5"),
    ("NUM_PREDICT=\nMAX_NEW_TOKENS=9", {}, "9"),
    ("NUM_PREDICT=5", {"num_predict": 7}, "7"),
])
def test_num_predict_of_the_modelfile_sets_the_limit(tmp_path, modelfile, request_options, expected):
    _model_with_modelfile(tmp_path, modelfile)
    options = _model_utils().get_model_full_options("m", str(tmp_path), request_options)
    assert options["max_new_tokens"] == expected


@pytest.mark.parametrize("value", ["-1", "0", "5"])
def test_the_load_gets_a_positive_limit(monkeypatch, tmp_path, value):
    param = _load_model(monkeypatch, tmp_path, {"max_new_tokens": value, "num_ctx": "512"})
    assert param.max_new_tokens == (5 if value == "5" else 512)


@pytest.mark.parametrize("value, prompt_tokens, limit", [
    ("-1", 12, 500), ("-2", 12, 500), ("0", 12, 500), ("1", 12, 1), ("500", 12, 500), ("501", 12, 500),
    ("-1", 512, 1), ("-1", None, 512), ("600", None, 512)])
def test_the_limit_of_a_run_fits_the_free_context(sm, value, prompt_tokens, limit):
    options = {"max_new_tokens": value, "num_ctx": "4096", "top_k": "7"}
    limited = sm.EndpointHandler.limit_to_free_context(options, prompt_tokens, 512)
    assert limited == {**options, "max_new_tokens": limit}


@pytest.mark.parametrize("handler", [chat, generate])
@pytest.mark.parametrize("images", [None, ["x"]], ids=["text", "images"])
def test_an_answer_without_a_limit_ends_at_the_free_context_with_length(sm, caplog, handler, images):
    """The stubbed prompt has 3 tokens, and the worker reports 5 answer tokens (a cut at a limit of 6)."""
    sent = []

    class Manager(ScriptedManager):
        def inference(self, model_name, prompt, prompt_cache_file, options, request_id=None):
            sent.append(options["max_new_tokens"])
            return super().inference(model_name, prompt, prompt_cache_file, options, request_id)

        def multimodal(self, model_name, prompt, images, prompt_cache_file, options, request_id=None):
            return self.inference(model_name, prompt, prompt_cache_file, options, request_id)

    context_length = 6 if images else 9
    response, status = handler(sm, Manager(["a"], "finished", context_length=context_length), False,
                               options={"max_new_tokens": "-1"}, images=images)
    assert (status, sent, json.loads(response.get_data())["done_reason"]) == (200, [6], "length")
    assert one_start_and_one_end(caplog)[1]["outcome"] == "token limit"


@pytest.mark.parametrize("key", ["NUM_CTX", "NUM_PREDICT", "MAX_NEW_TOKENS", "TOP_K", "MIROSTAT", "TEMPERATURE", "TOP_P",
                                 "REPEAT_PENALTY", "FREQUENCY_PENALTY", "PRESENCE_PENALTY", "MIROSTAT_TAU", "MIROSTAT_ETA"])
def test_a_wrong_number_in_the_modelfile_is_500_unless_the_request_has_a_value(tmp_path, caplog, key):
    model_utils = _model_utils()
    _model_with_modelfile(tmp_path, f"{key}=hot")
    with pytest.raises(model_utils.ApiError) as info:
        model_utils.get_model_full_options("m", str(tmp_path))
    message = f"Modelfile of model 'm': {key} must be a number, not \"hot\""
    assert_api_error(info.value, 500, message)
    assert message in caplog.messages
    option = "max_new_tokens" if key == "NUM_PREDICT" else key.lower()
    assert model_utils.get_model_full_options("m", str(tmp_path), {key.lower(): 1})[option] == "1"


def _prepare_with_modelfile(server, monkeypatch, body):
    route, calls = _prepare(server, monkeypatch, "/api/chat", body)
    monkeypatch.setattr(server, "get_property_modelfile", _real_model_utils().get_property_modelfile)
    monkeypatch.setattr(server, "strtobool", sys.modules["_test_tool_calls_format_utils"].strtobool)
    return route, calls


@pytest.mark.parametrize("value, thinking", [("True", True), ("yes", True), ('"1"', True), ("off", False)])
def test_each_form_of_a_correct_enable_thinking_works(server, monkeypatch, tmp_path, value, thinking):
    _model_with_modelfile(tmp_path, f"ENABLE_THINKING={value}")
    route, calls = _prepare_with_modelfile(server, monkeypatch, {})
    route()
    assert calls["handler"][0]["enable_thinking"] is thinking


@pytest.mark.parametrize("key, value, given", [("ENABLE_THINKING", "high", {"think": False}),
                                               ("TEMPERATURE", "inf", {"options": {"temperature": 0.5}}),
                                               ("NUM_CTX", "big", {"options": {"num_ctx": 512}})])
def test_a_wrong_modelfile_answers_before_the_load(server, monkeypatch, tmp_path, caplog, key, value, given):
    _model_with_modelfile(tmp_path, f"{key}={value}")

    route, calls = _prepare_with_modelfile(server, monkeypatch, {})
    with pytest.raises(server.ApiError) as info:
        route()
    expected = "true or false" if key == "ENABLE_THINKING" else "a number"
    message = f"Modelfile of model 'm': {key} must be {expected}, not \"{value}\""
    assert_api_error(info.value, 500, message)
    assert message in caplog.messages and calls["handler"] == []

    route, calls = _prepare_with_modelfile(server, monkeypatch, given)
    route()
    assert len(calls["handler"]) == 1


def test_a_correct_number_of_the_modelfile_reaches_the_runtime(monkeypatch, tmp_path):
    _model_with_modelfile(tmp_path, "TOP_K='40.0'\nMAX_NEW_TOKENS=\"12\"\nTEMPERATURE=.5\nMIROSTAT=1\n")
    sampling, max_new_tokens = _runtime_values(monkeypatch, _model_utils().get_model_full_options("m", str(tmp_path)))
    assert (sampling.top_k, max_new_tokens, sampling.temperature, sampling.mirostat) == (40, 12, 0.5, 1)


def test_show_reads_only_the_num_ctx_line(tmp_path):
    model_utils = _model_utils()
    _model_with_modelfile(tmp_path, "NUM_CTX=512\nTEMPERATURE=hot")
    assert model_utils.modelfile_context_length("m", str(tmp_path)) == 512
    (tmp_path / "m" / "Modelfile").write_text("NUM_CTX=big")
    with pytest.raises(model_utils.ApiError):
        model_utils.modelfile_context_length("m", str(tmp_path))


@pytest.mark.parametrize("file, error", [("m.gguf", False), ("m.rkllm", True)])
def test_a_load_reads_the_numbers_only_for_an_rkllm_model(server, manager, monkeypatch, tmp_path, file, error):
    _model_with_modelfile(tmp_path, f"FROM={file}\nHUGGINGFACE_PATH=o/r\nTOP_K=hot")
    (tmp_path / "m" / file).touch()
    model_utils = _real_model_utils()
    for name in ("is_rkllm_model", "is_gguf_model", "get_property_modelfile", "get_model_full_options"):
        monkeypatch.setattr(server, name, getattr(model_utils, name))
    loads = []
    manager.add_worker = lambda *args, **kwargs: loads.append(args) or True
    if error:
        with pytest.raises(server.ApiError):
            server.load_model("m", loaded_by="test")
    else:
        assert server.load_model("m", loaded_by="test")[1] is None
    assert len(loads) == (0 if error else 1)
