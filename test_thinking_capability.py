"""The expected values follow Ollama for a model without thinking metadata (server/routes.go,
GenerateHandler and ChatHandler). Two cases do not come from Ollama: ENABLE_THINKING of the Modelfile,
and an unknown capability, which gives no 400 and leaves thinking off by default."""
import json

import pytest

import test_show_context_length as show_harness
from test_api_errors import _model_route_spied, assert_api_error, manager, server  # noqa: F401
from test_think_values import THINK_ERROR

THINKING_TEMPLATE = "{%- if enable_thinking is defined and enable_thinking is true %}<think>\n{%- endif %}"
PLAIN_TEMPLATE = "{% for m in messages %}<|user|>{{ m.content }}{% endfor %}"
NOT_SUPPORTED = '"m" does not support thinking'

ROUTES = [("chat_ollama", "ChatEndpointHandler", "/api/chat", {"messages": [{"role": "user", "content": "q"}]}),
          ("generate_ollama", "GenerateEndpointHandler", "/api/generate", {"prompt": "q"}),
          ("chat_ollama", "ChatEndpointHandler", "/v1/chat/completions",
           {"messages": [{"role": "user", "content": "q"}]}),
          ("generate_ollama", "GenerateEndpointHandler", "/v1/completions", {"prompt": "q"})]
ROUTE_IDS = ["api-chat", "api-generate", "v1-chat", "v1-completions"]
API_ROUTES, API_IDS = ROUTES[:2], ROUTE_IDS[:2]


def _tokenizer(tmp_path, model_name="m", jinja=None, config=None):
    tokenizer_dir = tmp_path / model_name / "tokenizer"
    tokenizer_dir.mkdir(parents=True)
    if jinja is not None:
        (tokenizer_dir / "chat_template.jinja").write_text(jinja)
    if config is not None:
        (tokenizer_dir / "tokenizer_config.json").write_text(json.dumps(config))


def _models_dir(monkeypatch, tmp_path):
    import rkllama.config
    monkeypatch.setattr(rkllama.config, "get_path", lambda key: str(tmp_path))


def _spied(server, monkeypatch, tmp_path, route, handler_name, path, body, modelfile=""):
    _models_dir(monkeypatch, tmp_path)
    calls = _model_route_spied(server, monkeypatch, route, handler_name, path, {"model": "m", **body})
    monkeypatch.setattr(server, "get_property_modelfile",
                        lambda name, key, models: modelfile if key == "ENABLE_THINKING" else "")
    # The harness of test_api_errors.py has only a stub of strtobool
    monkeypatch.setattr(server, "strtobool", lambda value: value.lower() == "true")
    return calls


def _run(server, monkeypatch, tmp_path, route, handler_name, path, body, modelfile=""):
    calls = _spied(server, monkeypatch, tmp_path, route, handler_name, path, body, modelfile)
    getattr(server, route)()
    assert len(calls["handler"]) == 1, calls
    return calls["handler"][0]["enable_thinking"]


def _rejected(server, monkeypatch, tmp_path, route, handler_name, path, body):
    calls = _spied(server, monkeypatch, tmp_path, route, handler_name, path, body)
    with pytest.raises(server.ApiError) as info:
        getattr(server, route)()
    assert calls["handler"] == [], "the handler ran although the request was rejected"
    return info.value


@pytest.mark.parametrize("jinja, config, expected", [
    (THINKING_TEMPLATE, None, True),
    (PLAIN_TEMPLATE, None, False),
    (None, {"chat_template": THINKING_TEMPLATE}, True),
    (None, {"chat_template": PLAIN_TEMPLATE}, False),
    (None, {"chat_template": [{"name": "default", "template": PLAIN_TEMPLATE},
                              {"name": "tool_use", "template": THINKING_TEMPLATE}]}, False),
    (PLAIN_TEMPLATE, {"chat_template": THINKING_TEMPLATE}, False),
    (None, {"model_max_length": 2048}, None),
    (None, {"chat_template": ""}, None),
    (None, {"chat_template": [{"name": "x"}, "junk", {"name": "n", "template": 5},
                              {"name": "default", "template": THINKING_TEMPLATE}]}, True),
    (None, {"chat_template": [{"name": "tool_use", "template": THINKING_TEMPLATE}]}, None),
    (None, {"chat_template": [{"name": "default", "template": ""}, {"name": "b", "template": ""}]}, None),
    (None, {"chat_template": [{"name": "default", "template": 5}]}, None),
    (None, [], None),
    ("", None, None),
    (None, None, None)],
    ids=["jinja-thinking", "jinja-plain", "config-thinking", "config-plain", "config-named-list",
         "jinja-wins-over-config", "config-without-template", "config-empty-template", "config-named-list-junk",
         "config-named-list-no-default", "config-named-list-default-empty", "config-named-list-non-string",
         "config-not-an-object", "jinja-empty", "no-template-files"])
def test_the_capability_comes_from_the_local_chat_template(server, monkeypatch, tmp_path, jinja, config, expected):
    _models_dir(monkeypatch, tmp_path)
    _tokenizer(tmp_path, jinja=jinja, config=config)
    assert server._thinking_capability("m") is expected


ALWAYS_THINKS = "{{ bos_token }}{% for m in messages %}{{ m.content.split('</think>')[-1] }}{% endfor %}<think>\n"


@pytest.mark.parametrize("template, expected", [
    ("{{ content }}<think>\n{{ reasoning_content }}</think>", True),
    ("{{ content }}<think>", False),
    ("{{ content }}</think>", False),
    ("{{ content.split('</think>')[-1] }}", True),
    ('{{ content.split("</think>")[-1] }}', True),
    ("{{ content.split('</think>')[-1] }}{{ reasoning_content }}", False),
    ("{{ content.split('</think>')[-1] }}<SPECIAL_12>", False),
], ids=["both-tags", "opening-tag", "closing-tag", "split", "split-double-quotes", "split-and-reasoning-content",
        "split-and-special-12"])
def test_a_template_without_the_switch_follows_the_rule_of_ollama(server, monkeypatch, tmp_path, template, expected):
    _models_dir(monkeypatch, tmp_path)
    _tokenizer(tmp_path, jinja=template)
    assert server._thinking_capability("m") is expected


@pytest.mark.parametrize("route, handler_name, path, body", ROUTES, ids=ROUTE_IDS)
def test_a_model_that_always_thinks_has_thinking_on_by_default(server, monkeypatch, tmp_path, route, handler_name, path,
                                                               body):
    _tokenizer(tmp_path, jinja=ALWAYS_THINKS)
    assert _run(server, monkeypatch, tmp_path, route, handler_name, path, body) is True


@pytest.mark.parametrize("route, handler_name, path, body, extra, expected", [
    (*ROUTES[0], {"think": True}, True), (*ROUTES[1], {"think": "high"}, "high"),
    (*ROUTES[2], {"reasoning_effort": "low"}, "low")], ids=["api-chat", "api-generate-level", "v1-chat"])
def test_thinking_on_a_model_that_always_thinks_passes(server, monkeypatch, tmp_path, route, handler_name, path, body,
                                                       extra, expected):
    _tokenizer(tmp_path, jinja=ALWAYS_THINKS)
    assert _run(server, monkeypatch, tmp_path, route, handler_name, path, {**body, **extra}, modelfile="False") == expected


def test_a_model_without_a_tokenizer_folder_is_unknown(server, monkeypatch, tmp_path):
    _models_dir(monkeypatch, tmp_path)
    (tmp_path / "m").mkdir()
    assert server._thinking_capability("m") is None


def test_an_unreadable_tokenizer_config_is_unknown_and_logged(server, monkeypatch, tmp_path, caplog):
    _models_dir(monkeypatch, tmp_path)
    tokenizer_dir = tmp_path / "m" / "tokenizer"
    tokenizer_dir.mkdir(parents=True)
    (tokenizer_dir / "tokenizer_config.json").write_text("{not json")
    assert server._thinking_capability("m") is None
    assert "Cannot read the chat template of model m" in caplog.text


@pytest.mark.parametrize("jinja, config", [
    (b"\xff\xfe\x00", json.dumps({"chat_template": THINKING_TEMPLATE}).encode()),
    ("dir", json.dumps({"chat_template": THINKING_TEMPLATE}).encode()),
    (None, b"\xff\xfe\x00")], ids=["jinja-not-utf8", "jinja-is-a-directory", "config-not-utf8"])
def test_an_unreadable_template_file_is_unknown_and_logged(server, monkeypatch, tmp_path, caplog, jinja, config):
    """An error of chat_template.jinja does not fall through to tokenizer_config.json. In the two jinja
    cases, the template there can think."""
    _models_dir(monkeypatch, tmp_path)
    tokenizer_dir = tmp_path / "m" / "tokenizer"
    tokenizer_dir.mkdir(parents=True)
    if jinja == "dir":
        (tokenizer_dir / "chat_template.jinja").mkdir()
    elif jinja is not None:
        (tokenizer_dir / "chat_template.jinja").write_bytes(jinja)
    (tokenizer_dir / "tokenizer_config.json").write_bytes(config)
    assert server._thinking_capability("m") is None
    assert "Cannot read the chat template of model m" in caplog.text


@pytest.mark.parametrize("route, handler_name, path, body", ROUTES, ids=ROUTE_IDS)
def test_no_think_turns_thinking_on_for_a_model_that_can_think(server, monkeypatch, tmp_path, route, handler_name,
                                                               path, body):
    _tokenizer(tmp_path, jinja=THINKING_TEMPLATE)
    assert _run(server, monkeypatch, tmp_path, route, handler_name, path, body) is True


@pytest.mark.parametrize("route, handler_name, path, body", ROUTES, ids=ROUTE_IDS)
@pytest.mark.parametrize("modelfile, expected", [("False", False), ("True", True)], ids=["off", "on"])
def test_the_modelfile_still_sets_the_default_when_present(server, monkeypatch, tmp_path, route, handler_name, path,
                                                           body, modelfile, expected):
    _tokenizer(tmp_path, jinja=THINKING_TEMPLATE)
    assert _run(server, monkeypatch, tmp_path, route, handler_name, path, body, modelfile=modelfile) is expected


@pytest.mark.parametrize("route, handler_name, path, body", ROUTES, ids=ROUTE_IDS)
@pytest.mark.parametrize("template", ["plain", "none"])
def test_no_think_stays_off_for_a_model_that_cannot_think_or_is_unknown(server, monkeypatch, tmp_path, route,
                                                                        handler_name, path, body, template):
    if template == "plain":
        _tokenizer(tmp_path, jinja=PLAIN_TEMPLATE)
    assert _run(server, monkeypatch, tmp_path, route, handler_name, path, body) is False


@pytest.mark.parametrize("route, handler_name, path, body", ROUTES, ids=ROUTE_IDS)
@pytest.mark.parametrize("template", ["plain", "none"])
def test_the_modelfile_sets_the_default_for_a_model_that_cannot_think_or_is_unknown(server, monkeypatch, tmp_path,
                                                                                   route, handler_name, path, body,
                                                                                   template):
    if template == "plain":
        _tokenizer(tmp_path, jinja=PLAIN_TEMPLATE)
    assert _run(server, monkeypatch, tmp_path, route, handler_name, path, body, modelfile="True") is True


@pytest.mark.parametrize("route, handler_name, path, body, extra, modelfile, expected", [
    (*ROUTES[0], {"think": False}, "True", False), (*ROUTES[0], {"think": True}, "False", True),
    (*ROUTES[1], {"think": False}, "True", False), (*ROUTES[1], {"think": "high"}, "False", "high"),
    (*ROUTES[2], {"reasoning_effort": "none"}, "True", False), (*ROUTES[2], {"reasoning_effort": "low"}, "False", "low")],
    ids=["api-chat-false", "api-chat-true", "api-generate-false", "api-generate-level", "v1-none", "v1-effort"])
def test_a_request_value_beats_the_modelfile(server, monkeypatch, tmp_path, route, handler_name, path, body, extra,
                                             modelfile, expected):
    _tokenizer(tmp_path, jinja=THINKING_TEMPLATE)
    assert _run(server, monkeypatch, tmp_path, route, handler_name, path, {**body, **extra},
                modelfile=modelfile) == expected


@pytest.mark.parametrize("route, handler_name, path, body", API_ROUTES, ids=API_IDS)
def test_an_explicit_false_beats_the_capability(server, monkeypatch, tmp_path, route, handler_name, path, body):
    _tokenizer(tmp_path, jinja=THINKING_TEMPLATE)
    assert _run(server, monkeypatch, tmp_path, route, handler_name, path, {**body, "think": False}) is False


@pytest.mark.parametrize("route, handler_name, path, body, extra", [
    (*ROUTES[0], {"think": True}), (*ROUTES[0], {"think": "high"}), (*ROUTES[0], {"enable_thinking": True}),
    (*ROUTES[1], {"think": True}), (*ROUTES[1], {"think": "low"}),
    (*ROUTES[2], {"reasoning_effort": "high"}), (*ROUTES[2], {"reasoning": {"effort": "minimal"}})],
    ids=["api-chat-true", "api-chat-level", "api-chat-enable-thinking", "api-generate-true", "api-generate-level",
         "v1-effort", "v1-reasoning-object"])
def test_thinking_on_a_model_that_cannot_think_is_400(server, monkeypatch, tmp_path, route, handler_name, path, body,
                                                      extra):
    _tokenizer(tmp_path, jinja=PLAIN_TEMPLATE)
    err = _rejected(server, monkeypatch, tmp_path, route, handler_name, path, {**body, **extra})
    assert_api_error(err, 400, NOT_SUPPORTED, "invalid_request_error")


@pytest.mark.parametrize("route, handler_name, path, body, extra", [
    (*ROUTES[0], {"think": False}), (*ROUTES[0], {"think": None}), (*ROUTES[1], {"think": False}),
    (*ROUTES[2], {"reasoning_effort": "none"}), (*ROUTES[2], {"reasoning_effort": ""})],
    ids=["api-chat-false", "api-chat-null", "api-generate-false", "v1-none", "v1-empty"])
def test_no_or_off_think_on_a_model_that_cannot_think_passes(server, monkeypatch, tmp_path, route, handler_name, path,
                                                             body, extra):
    _tokenizer(tmp_path, jinja=PLAIN_TEMPLATE)
    assert _run(server, monkeypatch, tmp_path, route, handler_name, path, {**body, **extra}) is False


@pytest.mark.parametrize("route, handler_name, path, body", API_ROUTES, ids=API_IDS)
def test_thinking_on_a_model_with_unknown_capability_passes(server, monkeypatch, tmp_path, route, handler_name, path,
                                                            body):
    assert _run(server, monkeypatch, tmp_path, route, handler_name, path, {**body, "think": True}) is True


@pytest.mark.parametrize("route, handler_name, path, body", API_ROUTES, ids=API_IDS)
def test_an_invalid_think_value_is_checked_before_the_capability(server, monkeypatch, tmp_path, route, handler_name,
                                                                 path, body):
    # As Ollama (server/routes.go, GenerateHandler and ChatHandler), which calls ValidateLegacyThinking
    # first
    _tokenizer(tmp_path, jinja=PLAIN_TEMPLATE)
    err = _rejected(server, monkeypatch, tmp_path, route, handler_name, path, {**body, "think": "bogus"})
    assert err.message == THINK_ERROR.format('"bogus"')


def test_an_invalid_reasoning_value_is_checked_before_the_capability(server, monkeypatch, tmp_path):
    # In Ollama, this error comes from the conversion of the /v1 request, before the handler runs
    # (openai/openai.go, ThinkingFromReasoningEffort)
    _tokenizer(tmp_path, jinja=PLAIN_TEMPLATE)
    route, handler_name, path, body = ROUTES[2]
    err = _rejected(server, monkeypatch, tmp_path, route, handler_name, path, {**body, "reasoning_effort": "bogus"})
    assert err.message.startswith('invalid reasoning value: "bogus"'), err.message


def test_the_400_names_the_model_as_the_client_sent_it(server, monkeypatch, tmp_path):
    _tokenizer(tmp_path, jinja=PLAIN_TEMPLATE)
    route, handler_name, path, body = ROUTES[0]
    err = _rejected(server, monkeypatch, tmp_path, route, handler_name, path,
                    {**body, "model": "library/m", "think": True})
    assert err.message == '"library/m" does not support thinking'


@pytest.fixture
def show_server(monkeypatch, tmp_path):
    mod = show_harness._load_server(monkeypatch, tmp_path, show_harness.FakeManager())
    monkeypatch.setattr(mod, "extract_model_details", lambda model_file: {})
    monkeypatch.setattr(mod, "modelfile_context_length", lambda model_name, models_dir: show_harness.LOADED_CTX)
    return mod


def _show(show_server, monkeypatch, tmp_path, model_file, jinja=None, requested="s"):
    if jinja is not None:
        _tokenizer(tmp_path, model_name="s", jinja=jinja)
    model_dir = tmp_path / "s"
    model_dir.mkdir(exist_ok=True)
    (model_dir / model_file).write_bytes(b"\0" * 16)
    monkeypatch.setattr(show_server, "request", show_harness.FakeRequest("/api/show", {"model": requested}))
    response, status = show_server.show_model_info()
    assert status == 200
    return json.loads(response.response)


@pytest.mark.parametrize("model_file, jinja, expected", [
    ("model.rkllm", THINKING_TEMPLATE, True), ("model.rkllm", PLAIN_TEMPLATE, False), ("model.rkllm", None, False),
    ("model-q4_0.gguf", THINKING_TEMPLATE, False)],
    ids=["rkllm-thinking", "rkllm-plain", "rkllm-no-template", "gguf"])
def test_show_lists_thinking_only_for_a_model_that_can_think(show_server, monkeypatch, tmp_path, model_file, jinja,
                                                             expected):
    answer = _show(show_server, monkeypatch, tmp_path, model_file, jinja)
    assert ("thinking" in answer["capabilities"]) is expected
    assert answer["capabilities"][0] == "completion"
    assert "thinking" not in answer, "rkllama models have no thinking metadata: no thinking object"


def test_show_reads_the_capability_of_a_namespaced_model(show_server, monkeypatch, tmp_path):
    answer = _show(show_server, monkeypatch, tmp_path, "model.rkllm", THINKING_TEMPLATE, requested="library/s")
    assert "thinking" in answer["capabilities"]


def test_show_lists_thinking_for_a_model_that_always_thinks(show_server, monkeypatch, tmp_path):
    assert "thinking" in _show(show_server, monkeypatch, tmp_path, "model.rkllm", ALWAYS_THINKS)["capabilities"]
