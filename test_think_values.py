"""
Off-device tests for issue #233: the think value of a request, as the chat template gets it.

Ollama v0.40.21 for a model without thinking metadata (rkllama has none): `think` is true,
false, or one of the levels "low", "medium", "high", "max"; another string answers 400
`invalid think value: ...` (api/types.go ValidateLegacyThinking, called in server/routes.go
GenerateHandler and ChatHandler after the model lookup). Ollama rejects a number, object or
array at JSON decoding (thinkingInputError, text not pinned); rkllama answers its own message. The
template gets Think as a boolean (server/prompt.go, Think: think.Bool()): Qwen3.5's template tests
`enable_thinking is true`, so a level string passed as it is rendered a closed think block
while rkllama's stream counted the whole answer as thinking.

/v1/chat/completions: Ollama maps `reasoning.effort` (a reasoning object wins, even with an
empty effort) or else `reasoning_effort` (openai/openai.go ThinkingFromReasoningEffort and its
caller): "" keeps the default, "none" is false, "minimal" is low, "xhigh" and "ultra" are max;
any other value answers 400 `invalid reasoning value: ...`. `think` stays ignored on /v1.

server.py runs on the stubbed-import harness of test_api_errors.py, with the REAL /v1
converters; the handler is a spy that records its keyword arguments.
"""
import pytest

from test_api_errors import _model_route_spied, assert_api_error, manager, server  # noqa: F401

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


@pytest.mark.parametrize("route, handler_name, path, body", ROUTES, ids=ROUTE_IDS)
@pytest.mark.parametrize("think, expected", [(True, True), (False, False), ("low", True), ("medium", True),
                                             ("high", True), ("max", True)],
                         ids=["true", "false", "low", "medium", "high", "max"])
def test_a_valid_think_reaches_the_template_as_a_boolean(server, monkeypatch, route, handler_name, path, body,
                                                         think, expected):
    value = _run(server, monkeypatch, route, handler_name, path, {**body, "think": think})
    assert value is expected


@pytest.mark.parametrize("route, handler_name, path, body", ROUTES, ids=ROUTE_IDS)
@pytest.mark.parametrize("extra", [{}, {"think": None}], ids=["absent", "null"])
def test_no_think_keeps_the_modelfile_default(server, monkeypatch, route, handler_name, path, body, extra):
    # The spy's Modelfile has no ENABLE_THINKING: the default is off
    assert _run(server, monkeypatch, route, handler_name, path, {**body, **extra}) is False


@pytest.mark.parametrize("route, handler_name, path, body", ROUTES, ids=ROUTE_IDS)
def test_rkllamas_enable_thinking_key_is_normalised_too(server, monkeypatch, route, handler_name, path, body):
    assert _run(server, monkeypatch, route, handler_name, path, {**body, "enable_thinking": "high"}) is True
    err = _rejected(server, monkeypatch, route, handler_name, path, {**body, "enable_thinking": "on"})
    assert err.message == THINK_ERROR.format('"on"')


@pytest.mark.parametrize("route, handler_name, path, body", ROUTES, ids=ROUTE_IDS)
@pytest.mark.parametrize("enable_thinking, think, expected", [(False, "high", False), ("high", False, True),
                                                             (True, "bogus", True)],
                         ids=["enable-false-wins", "enable-level-wins", "think-not-checked"])
def test_enable_thinking_wins_over_think_when_both_are_sent(server, monkeypatch, route, handler_name, path, body,
                                                            enable_thinking, think, expected):
    """rkllama's own key wins when present (as before); only the winning value is checked."""
    value = _run(server, monkeypatch, route, handler_name, path,
                 {**body, "enable_thinking": enable_thinking, "think": think})
    assert value is expected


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
    """Issue #84, the order of Ollama's GenerateHandler and ChatHandler (server/routes.go): the unload,
    ValidateLegacyThinking, then the load."""
    (tmp_path / "m").mkdir()
    stops = []
    manager.unload_when_idle = lambda *args, **kwargs: stops.append(args)
    calls = _model_route_spied(server, monkeypatch, route, handler_name, path,
                               {"model": "m", "think": "bogus", "keep_alive": 0})
    monkeypatch.setattr(server, "ollama_empty_answer", lambda *args: {})
    _, status = getattr(server, route)()
    assert (status, stops, calls["handler"]) == (200, [("m",)], [])

    err = _rejected(server, monkeypatch, route, handler_name, path, {"think": "bogus"})
    assert_api_error(err, 400, THINK_ERROR.format('"bogus"'), "invalid_request_error")
    assert stops == [("m",)]


# --- /v1/chat/completions ---------------------------------------------------------------

V1 = ("chat_ollama", "ChatEndpointHandler", "/v1/chat/completions", {"messages": [{"role": "user", "content": "q"}]})


@pytest.mark.parametrize("extra, expected", [
    ({"reasoning_effort": "none"}, False),
    ({"reasoning_effort": "minimal"}, True),
    ({"reasoning_effort": "low"}, True),
    ({"reasoning_effort": "medium"}, True),
    ({"reasoning_effort": "high"}, True),
    ({"reasoning_effort": "max"}, True),
    ({"reasoning_effort": "xhigh"}, True),
    ({"reasoning_effort": "ultra"}, True),
    ({"reasoning": {"effort": "none"}}, False),
    ({"reasoning": {"effort": "high"}}, True),
    ({"reasoning": {"effort": "none"}, "reasoning_effort": "high"}, False),
    ({"reasoning": {}, "reasoning_effort": "high"}, False),        # the object wins even empty: default
    ({"reasoning_effort": ""}, False),                              # "" is the default
    ({"reasoning": None, "reasoning_effort": "high"}, True),        # a null object is no object
    ({"reasoning": None}, False),
    ({"reasoning": {"effort": None}}, False),
    ({}, False),
    ({"think": True}, False),                                       # think is ignored on /v1
    ({"enable_thinking": True}, False),
], ids=["none", "minimal", "low", "medium", "high", "max", "xhigh", "ultra", "object-none", "object-high",
        "object-wins", "empty-object-wins", "empty-effort", "null-reasoning-falls-back", "null-reasoning",
        "null-effort", "absent", "think-ignored", "enable-thinking-ignored"])
def test_v1_reasoning_effort_maps_to_think_as_ollama_does(server, monkeypatch, extra, expected):
    route, handler_name, path, body = V1
    assert _run(server, monkeypatch, route, handler_name, path, {**body, **extra}) is expected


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


# --- an explicit off must beat a Modelfile that turns thinking on ------------------------

def _run_with_modelfile_on(server, monkeypatch, route, handler_name, path, body):
    calls = _model_route_spied(server, monkeypatch, route, handler_name, path, {"model": "m", **body})
    monkeypatch.setattr(server, "get_property_modelfile",
                        lambda name, key, path: "true" if key == "ENABLE_THINKING" else "")
    monkeypatch.setattr(server, "strtobool", lambda value: value.lower() == "true")   # stubbed by the harness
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
