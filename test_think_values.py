"""The thinking value of a request, on its way to the handler and to the chat template.

As in Ollama for a model without thinking metadata, because rkllama has no such metadata: on /api,
api/types.go, ValidateLegacyThinking; on /v1/chat/completions, openai/openai.go, FromChatRequest and
ThinkingFromReasoningEffort. If the value is not a string, the error text is that of rkllama.
"""
import pytest

from test_api_errors import _model_route_spied, assert_api_error, manager, server  # noqa: F401
from test_chat_message_content import ask  # noqa: F401
from test_template_refusal import use_template

THINK_ERROR = 'invalid think value: {} (must be "high", "medium", "low", "max", true, or false)'
REASONING_ERROR = ('invalid reasoning value: {} (must be "minimal", "low", "medium", "high", "xhigh", '
                   '"ultra", "max", or "none")')

ROUTES = [("chat_ollama", "ChatEndpointHandler", "/api/chat", {"messages": [{"role": "user", "content": "q"}]}),
          ("generate_ollama", "GenerateEndpointHandler", "/api/generate", {"prompt": "q"})]
ROUTE_IDS = ["api-chat", "api-generate"]


def _run(server, monkeypatch, route, handler_name, path, body):
    calls = _model_route_spied(server, monkeypatch, route, handler_name, path, {"model": "m", **body})
    getattr(server, route)()
    assert len(calls["handler"]) == 1, calls
    return calls["handler"][0]["enable_thinking"]


def _rejected(server, monkeypatch, route, handler_name, path, body):
    calls = _model_route_spied(server, monkeypatch, route, handler_name, path, {"model": "m", **body})
    with pytest.raises(server.ApiError) as info:
        getattr(server, route)()
    assert calls["handler"] == [], "the handler ran although the think value is invalid"
    return info.value


def _template_values(ask, path, body):  # noqa: F811
    """The thinking variables of each render."""
    renders = use_template(ask, lambda messages: None)
    ask.prompt(path, body)
    return [{name: kwargs[name] for name in ("enable_thinking", "reasoning_effort") if name in kwargs}
            for _, kwargs in renders]


@pytest.mark.parametrize("route, handler_name, path, body", ROUTES, ids=ROUTE_IDS)
@pytest.mark.parametrize("think, expected", [
    (True, {"enable_thinking": True}), (False, {"enable_thinking": False}),
    *[(level, {"enable_thinking": True, "reasoning_effort": level}) for level in ("low", "medium", "high", "max")]],
                         ids=["true", "false", "low", "medium", "high", "max"])
def test_a_valid_think_reaches_the_template_as_a_boolean(ask, route, handler_name, path, body, think, expected):  # noqa: F811
    """A level goes in a second variable (Ollama llm/llama_server.go, llamaServerChatTemplateKwargs). The
    template of Qwen3.5-2B tests `enable_thinking is true`, which is false for a string."""
    assert _template_values(ask, path, {**body, "think": think}) == [expected]
    # With a system prompt, the first render only asks whether the template accepts the system role
    assert _template_values(ask, path, {**body, "think": think, "system": "S"}) == [expected] * 2


def test_the_template_gets_the_level_of_a_v1_effort_and_no_level_without_one(ask):  # noqa: F811
    messages = {"messages": [{"role": "user", "content": "q"}]}
    for extra, level in (({"reasoning_effort": "low"}, "low"), ({"reasoning_effort": "minimal"}, "low"),
                         ({"reasoning_effort": "xhigh"}, "max"), ({"reasoning": {"effort": "high"}}, "high")):
        assert _template_values(ask, V1[2], {**messages, **extra}) == \
            [{"enable_thinking": True, "reasoning_effort": level}], extra
    for path, body in ((V1[2], messages), (V1[2], {**messages, "reasoning_effort": "none"}),
                       ("/api/chat", {**messages, "think": None}), ("/api/generate", {"prompt": "q"})):
        assert _template_values(ask, path, body) == [{"enable_thinking": False}], (path, body)


@pytest.mark.parametrize("route, handler_name, path, body", ROUTES, ids=ROUTE_IDS)
@pytest.mark.parametrize("extra", [{}, {"think": None}], ids=["absent", "null"])
def test_no_think_keeps_the_modelfile_default(server, monkeypatch, route, handler_name, path, body, extra):
    # The model has no ENABLE_THINKING and no chat template to check, so the default is off
    assert _run(server, monkeypatch, route, handler_name, path, {**body, **extra}) is False


@pytest.mark.parametrize("route, handler_name, path, body", ROUTES, ids=ROUTE_IDS)
def test_rkllamas_enable_thinking_key_is_normalised_too(server, monkeypatch, route, handler_name, path, body):
    assert _run(server, monkeypatch, route, handler_name, path, {**body, "enable_thinking": "high"}) == "high"
    err = _rejected(server, monkeypatch, route, handler_name, path, {**body, "enable_thinking": "on"})
    assert err.message == THINK_ERROR.format('"on"')


@pytest.mark.parametrize("route, handler_name, path, body", ROUTES, ids=ROUTE_IDS)
@pytest.mark.parametrize("enable_thinking, think, expected", [(False, "high", False), ("high", False, "high"),
                                                             (True, "bogus", True)],
                         ids=["enable-false-wins", "enable-level-wins", "think-not-checked"])
def test_enable_thinking_wins_over_think_when_both_are_sent(server, monkeypatch, route, handler_name, path, body,
                                                            enable_thinking, think, expected):
    """`enable_thinking` is a key of rkllama, not of Ollama. Only the value that wins is checked."""
    value = _run(server, monkeypatch, route, handler_name, path,
                 {**body, "enable_thinking": enable_thinking, "think": think})
    assert value == expected


@pytest.mark.parametrize("route, handler_name, path, body", ROUTES, ids=ROUTE_IDS)
@pytest.mark.parametrize("think, shown", [("HIGH", '"HIGH"'), ("true", '"true"'), ("", '""'), ("höch", '"höch"'),
                                          (1, "1"), (0, "0"), ({}, "{}"), (["high"], '["high"]')],
                         ids=["upper", "string-true", "empty", "unicode", "one", "zero", "object", "array"])
def test_any_other_think_is_400_before_the_handler(server, monkeypatch, route, handler_name, path, body,
                                                   think, shown):
    err = _rejected(server, monkeypatch, route, handler_name, path, {**body, "think": think})
    assert_api_error(err, 400, THINK_ERROR.format(shown), "invalid_request_error")


@pytest.mark.parametrize("route, handler_name, path", [r[:3] for r in ROUTES], ids=ROUTE_IDS)
def test_the_unload_runs_before_the_think_check_and_the_load_after_it(server, manager, monkeypatch, tmp_path, route,
                                                                      handler_name, path):
    """The order of Ollama (server/routes.go, GenerateHandler and ChatHandler)."""
    (tmp_path / "m").mkdir()
    stops = []
    manager.unload_when_idle = lambda *args, **kwargs: stops.append(args)
    calls = _model_route_spied(server, monkeypatch, route, handler_name, path,
                               {"model": "m", "think": "bogus", "keep_alive": 0})
    monkeypatch.setattr(server, "ollama_empty_answer", lambda *args, **kwargs: {})
    _, status = getattr(server, route)()
    assert (status, stops, calls["handler"]) == (200, [("m",)], [])

    err = _rejected(server, monkeypatch, route, handler_name, path, {"think": "bogus"})
    assert_api_error(err, 400, THINK_ERROR.format('"bogus"'), "invalid_request_error")
    assert stops == [("m",)]


V1 = ("chat_ollama", "ChatEndpointHandler", "/v1/chat/completions", {"messages": [{"role": "user", "content": "q"}]})


@pytest.mark.parametrize("extra, expected", [
    ({"reasoning_effort": "none"}, False),
    ({"reasoning_effort": "minimal"}, "low"),
    ({"reasoning_effort": "low"}, "low"),
    ({"reasoning_effort": "medium"}, "medium"),
    ({"reasoning_effort": "high"}, "high"),
    ({"reasoning_effort": "max"}, "max"),
    ({"reasoning_effort": "xhigh"}, "max"),
    ({"reasoning_effort": "ultra"}, "max"),
    ({"reasoning": {"effort": "none"}}, False),
    ({"reasoning": {"effort": "high"}}, "high"),
    ({"reasoning": {"effort": "none"}, "reasoning_effort": "high"}, False),
    ({"reasoning": {}, "reasoning_effort": "high"}, False),
    ({"reasoning_effort": ""}, False),
    ({"reasoning": None, "reasoning_effort": "high"}, "high"),
    ({"reasoning": None}, False),
    ({"reasoning": {"effort": None}}, False),
    ({}, False),
    ({"think": True}, False),
    ({"enable_thinking": True}, False),
], ids=["none", "minimal", "low", "medium", "high", "max", "xhigh", "ultra", "object-none", "object-high",
        "object-wins", "empty-object-wins", "empty-effort", "null-reasoning-falls-back", "null-reasoning",
        "null-effort", "absent", "think-ignored", "enable-thinking-ignored"])
def test_v1_reasoning_effort_maps_to_think_as_ollama_does(server, monkeypatch, extra, expected):
    """False is also the default of the model here. Only "none" means off, and the Modelfile tests below
    check that. The other False rows mean the default, because no effort of the request counts
    (server.py, _think_from_reasoning)."""
    route, handler_name, path, body = V1
    assert _run(server, monkeypatch, route, handler_name, path, {**body, **extra}) == expected


@pytest.mark.parametrize("extra, shown", [({"reasoning_effort": "turbo"}, '"turbo"'),
                                          ({"reasoning": {"effort": "HIGH"}}, '"HIGH"'),
                                          ({"reasoning_effort": 3}, "3"),
                                          ({"reasoning_effort": ["high"]}, '["high"]'),
                                          ({"reasoning": {"effort": {}}}, "{}"),
                                          ({"reasoning": "none"}, '"none"'),
                                          ({"reasoning": ["high"], "reasoning_effort": "high"}, '["high"]'),
                                          ({"reasoning": {}, "reasoning_effort": 5}, "5"),
                                          ({"reasoning": {}, "reasoning_effort": 0}, "0"),
                                          ({"reasoning": {"effort": False}}, "false")],
                         ids=["unknown", "upper-in-object", "number", "list", "object-effort", "string-reasoning",
                              "list-reasoning-wins", "number-effort-next-to-object", "zero-effort-next-to-object",
                              "false-effort"])
def test_v1_any_other_reasoning_value_is_400_before_the_handler(server, monkeypatch, extra, shown):
    route, handler_name, path, body = V1
    err = _rejected(server, monkeypatch, route, handler_name, path, {**body, **extra})
    assert_api_error(err, 400, REASONING_ERROR.format(shown), "invalid_request_error")


def _run_with_modelfile_on(server, monkeypatch, route, handler_name, path, body):
    calls = _model_route_spied(server, monkeypatch, route, handler_name, path, {"model": "m", **body})
    monkeypatch.setattr(server, "get_property_modelfile",
                        lambda name, key, path: "true" if key == "ENABLE_THINKING" else "")
    monkeypatch.setattr(server, "strtobool", lambda value: value.lower() == "true")   # None in harness
    getattr(server, route)()
    return calls["handler"][0]["enable_thinking"]


@pytest.mark.parametrize("route, handler_name, path, body", ROUTES + [V1], ids=ROUTE_IDS + ["v1-chat"])
def test_no_value_uses_a_modelfile_that_turns_thinking_on(server, monkeypatch, route, handler_name, path, body):
    assert _run_with_modelfile_on(server, monkeypatch, route, handler_name, path, body) is True


@pytest.mark.parametrize("route, handler_name, path, body, extra", [
    (*ROUTES[0], {"think": False}), (*ROUTES[1], {"think": False}),
    (*V1, {"reasoning_effort": "none"}), (*V1, {"reasoning": {"effort": "none"}})],
    ids=["api-chat-false", "api-generate-false", "v1-none", "v1-object-none"])
def test_an_explicit_off_beats_the_modelfile(server, monkeypatch, route, handler_name, path, body, extra):
    assert _run_with_modelfile_on(server, monkeypatch, route, handler_name, path, {**body, **extra}) is False
