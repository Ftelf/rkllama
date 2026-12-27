"""The harness loads the real format_utils.py and server_utils.py by path, with stubs for flask, cv2,
numpy, PIL and transformers. A fake worker manager sends the answer tokens, and prepare_prompt is also
a fake by default. Other test files import this harness."""
import importlib.util
import json
import logging
import re
import sys
import time
import types

import pytest

from test_worker_pipe_guard import SRC, _install_fakes, _load_worker_module

FORMAT_UTILS = SRC / "rkllama" / "api" / "format_utils.py"
SERVER_UTILS = SRC / "rkllama" / "api" / "server_utils.py"


class FakeResponse:
    def __init__(self, response=None, status=None, mimetype=None, content_type=None, **kwargs):
        self.response = response
        self.mimetype = mimetype
        self.headers = {}

    def get_data(self):
        return self.response


def _jsonify(obj):
    return FakeResponse(json.dumps(obj).encode("utf-8"))


def _stub_module(monkeypatch, name, **attrs):
    mod = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(mod, key, value)
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


def _load_format_utils(monkeypatch, module_name="_test_tool_calls_format_utils"):
    """The default name is private, so that a stub of ``rkllama.api.format_utils`` that a test already
    installed stays in place."""
    _stub_module(monkeypatch, "flask", jsonify=_jsonify, Response=FakeResponse, stream_with_context=lambda gen: gen)
    _stub_module(monkeypatch, "cv2")
    _stub_module(monkeypatch, "numpy")
    # The annotations in format_utils.py use Image.Image
    pil_image = _stub_module(monkeypatch, "PIL.Image", Image=type("Image", (), {}))
    _stub_module(monkeypatch, "PIL", Image=pil_image)
    spec = importlib.util.spec_from_file_location(module_name, str(FORMAT_UTILS))
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, mod)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def fu(monkeypatch):
    return _load_format_utils(monkeypatch)


class FakePipe:
    def __init__(self, tokens):
        self.messages = list(tokens) + [("<RKLLM_TASK_FINISHED>", 7, len(tokens), 10, 20)]
        self.closed = False

    def poll(self, timeout=None):
        return True

    def recv(self):
        return self.messages.pop(0)

    def close(self):
        self.closed = True

    def request_abort(self):
        pass


class FakeManager:
    def __init__(self, tokens):
        self.tokens = tokens

    def load_and_begin_request(self, model_name, options=None, request_id=None):
        return None

    def end_request(self, model_name):
        pass

    def loaded_context_length(self, model_name):
        return None

    def update_expiration_date_for_model(self, model_name):
        pass

    def inference(self, model_name, prompt, prompt_cache_file, options, request_id=None):
        return FakePipe(self.tokens)


def _server_utils(monkeypatch, tokens, prompt_text="prompt", patch_prepare_prompt=True):
    """``prompt_text`` is the rendered prompt that the fake prepare_prompt returns. Its end decides
    whether an answer with thinking on starts inside the thinking."""
    _install_fakes()
    _load_format_utils(monkeypatch, "rkllama.api.format_utils")
    _stub_module(monkeypatch, "transformers", AutoTokenizer=object, PreTrainedTokenizerFast=object)
    _stub_module(monkeypatch, "transformers.utils", cached_file=None)
    _stub_module(monkeypatch, "rkllama.api.variables",
                 worker_manager_rkllm=FakeManager(tokens))
    _load_worker_module()
    spec = importlib.util.spec_from_file_location("rkllama.api.server_utils", str(SERVER_UTILS))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if patch_prepare_prompt:
        monkeypatch.setattr(mod.EndpointHandler, "prepare_prompt",
                            staticmethod(lambda *args, **kwargs: ([1, 2, 3], "prompt-cache-file", prompt_text)))
    return mod


def answer_of(server_utils, call, openai=False):
    """The return value of ``call()``, or the (response, status) that handle_api_error (server.py)
    builds from the ApiError that it raises."""
    try:
        return call()
    except server_utils.ApiError as error:
        errors = sys.modules[server_utils.ApiError.__module__]
        response = server_utils.jsonify(errors.error_body(errors.OPENAI if openai else errors.OLLAMA, error))
        response.headers.update(error.headers or {})
        return response, error.status


def route_answer(answer, openai, stream, is_chat):
    """Converts a /v1 answer as the ``convert`` argument of the chat and generate routes (server.py)
    does, but without include_usage. The tests call the handlers without that argument."""
    if not openai:
        return answer
    return sys.modules["rkllama.api.format_utils"].openai_answer(answer, stream, is_chat)


def embed_route_answer(answer, openai):
    """As route_answer, for the embed route."""
    response, code = answer
    if openai and code == 200:
        response = sys.modules["rkllama.api.format_utils"].handle_ollama_embedding_response(response)
    return response, code


def _chat(monkeypatch, tokens, tools, stream=False, openai=False, enable_thinking=False, prompt_text="prompt"):
    """Returns the body of the answer, or for a stream the list of its chunks without [DONE]."""
    server_utils = _server_utils(monkeypatch, tokens, prompt_text)
    result = route_answer(server_utils.ChatEndpointHandler.handle_request(
        "qwen-test", [{"role": "user", "content": "q"}], stream=stream, tools=tools,
        enable_thinking=enable_thinking, api="openai" if openai else "ollama"), openai, stream, is_chat=True)
    if not stream:
        response, code = result
        assert code == 200
        return json.loads(response.get_data())
    lines = [line for line in result.response]
    if openai:
        payloads = [line[len("data: "):].strip() for line in lines]
        return [json.loads(p) for p in payloads if p != "[DONE]"]
    return [json.loads(line) for line in lines]


WEATHER_TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "Get the current weather for a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
AB_TOOLS = [{"type": "function", "function": {"name": name}} for name in ("a", "b")]
TIME_TOOL = {"type": "function", "function": {"name": "get_time"}}

JSON_CALL = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>'
PARIS_CALL = [{"function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]


@pytest.mark.parametrize("answer, expected", [
    (JSON_CALL, PARIS_CALL),
    ('<tool_call>\n{"name": "get_weather", "parameters": {"city": "Paris"}}\n</tool_call>', PARIS_CALL),
    ('<tool_call> Output : {"name": "get_weather", "arguments": {"city": "Paris"}} </tool_call>', PARIS_CALL),
    ('Sure. {"name": "get_weather", "arguments": {"city": "Paris"}}', PARIS_CALL),
    ('<tool_call>{"name": "a", "arguments": {}}</tool_call>\n<tool_call>{"name": "b", "arguments": {"x": 1}, "id": 3}</tool_call>',
     [{"function": {"name": "a", "arguments": {}}}, {"function": {"name": "b", "arguments": {"x": 1}, "id": 3}}]),
    ('<tool_call>{"name": "a", "arguments": {}}\n{"name": "b", "arguments": {}}</tool_call>',
     [{"function": {"name": "a", "arguments": {}}}, {"function": {"name": "b", "arguments": {}}}]),
    ('{"name": "a", "arguments": {"x": 1}, "parameters": {"x": 2}}',
     [{"function": {"name": "a", "arguments": {"x": 1}, "parameters": {"x": 2}}}]),
    ('{"name": "a", "arguments": null, "parameters": {"x": 2}}', [{"function": {"name": "a", "arguments": {"x": 2}}}]),
    ('{"name": "a", "arguments": {"x": 1}, "parameters": null}',
     [{"function": {"name": "a", "arguments": {"x": 1}, "parameters": None}}]),
    (r'{"name": "a", "arguments": "{\"x\": 1}"}', [{"function": {"name": "a", "arguments": {"x": 1}}}]),
    ('{"name": 5, "arguments": {}}', []),
    ('{"name": "a", "arguments": null}', []),
    ('{"name": "a", "arguments": [1]}', []),
    ('{"name": "a", "arguments": "Paris"}', []),
    ('{"name": "a", "arguments": "[1]"}', []),
    ('{"name": "a", "arguments": {"x": NaN}}', []),
    ('{"name": "a", "parameters": 5}', []),
    (json.dumps({"name": "a", "arguments": '{"x":' * 100_000}), []),
    ('<tool_call>{"name": "a", "arguments": [1]}</tool_call><tool_call>{"name": "b", "arguments": {}}</tool_call>',
     [{"function": {"name": "b", "arguments": {}}}]),
    ('<tool_call>not json</tool_call>', []),
    ('{"name": "get_weather"} {"arguments": {}}', []),
    ('The weather in Paris is sunny.', []),
    ('', []),
])
def test_json_tool_call_forms(fu, answer, expected):
    assert fu.get_tool_calls(answer) == expected
    assert fu.get_tool_calls(answer, WEATHER_TOOLS + AB_TOOLS) == expected


def without_id_and_index(calls):
    """The calls of an /api/chat answer without the two fields, after a check of their values."""
    ids = [call["id"] for call in calls]
    assert len(set(ids)) == len(ids) and all(re.fullmatch("call_[a-z0-9]{8}", i) for i in ids), ids
    assert [call["function"]["index"] for call in calls] == list(range(len(calls)))
    return [{**{k: v for k, v in call.items() if k != "id"},
             "function": {k: v for k, v in call["function"].items() if k != "index"}} for call in calls]


def test_json_chat_complete_has_empty_content_and_tool_calls(monkeypatch):
    body = _chat(monkeypatch, [JSON_CALL[:11], JSON_CALL[11:]], WEATHER_TOOLS)

    assert without_id_and_index(body["message"]["tool_calls"]) == PARIS_CALL
    assert body["message"]["content"] == ""
    assert body["done_reason"] == "stop"


def test_json_chat_complete_keeps_no_text_around_the_call(monkeypatch):
    body = _chat(monkeypatch, ["Let me check.\n", JSON_CALL, "\nDone."], WEATHER_TOOLS)

    assert without_id_and_index(body["message"]["tool_calls"]) == PARIS_CALL
    assert body["message"]["content"] == ""


@pytest.mark.parametrize("answer", ['{"name": "get_weather", "arguments": ["Paris"]}',
                                    '<tool_call>{"name": "get_weather", "arguments": null}</tool_call>'],
                         ids=["no-tag", "tag"])
@pytest.mark.parametrize("stream", [False, True], ids=["complete", "stream"])
def test_a_call_whose_arguments_are_no_object_stays_text(monkeypatch, stream, answer):
    result = _chat(monkeypatch, [answer], WEATHER_TOOLS, stream=stream)

    chunks = result if stream else [result]
    assert "".join(c["message"]["content"] for c in chunks) == answer
    assert all("tool_calls" not in c["message"] for c in chunks)
    assert chunks[-1]["done_reason"] == "stop"


NOT_A_CALL = {
    "unknown name": '{"name": "Alice", "arguments": {"city": "Paris"}}',
    "other letter case": '{"name": "Get_Weather", "arguments": {"city": "Paris"}}',
    "longer name": '{"name": "get_weather2", "arguments": {"city": "Paris"}}',
    "name is a number": '{"name": 5, "arguments": {"city": "Paris"}}',
    "name is a list": '{"name": ["get_weather"], "arguments": {"city": "Paris"}}',
    "unknown name in a tag": '<tool_call>{"name": "Alice", "arguments": {"city": "Paris"}}</tool_call>',
    "too many digits": '{"name": "get_weather", "arguments": {"city": %s}}' % ("1" * 5000),
    "too many digits in a string": '{"name": "get_weather", "arguments": "{\\"city\\": %s}"}' % ("1" * 5000),
    "overflow": '{"name": "get_weather", "arguments": {"city": 1e999}}',
    "NaN beside the arguments": '{"name": "get_weather", "arguments": {"city": "Paris"}, "id": NaN}',
    "Infinity around a call": '{"x": -Infinity, "y": {"name": "get_weather", "arguments": {"city": "Paris"}}}',
    "deep, closed": '{"a":' * 20_000 + "1" + "}" * 20_000,
    "deep, not closed": '{"a":' * 20_000,
}


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "stream"])
def test_an_object_that_is_no_call_of_a_declared_tool_stays_text(monkeypatch, stream):
    for case, text in NOT_A_CALL.items():
        answer = f"Example: {text} Done."
        result = _chat(monkeypatch, [answer], WEATHER_TOOLS, stream=stream)

        chunks = result if stream else [result]
        assert "".join(c["message"]["content"] for c in chunks) == answer, case
        assert all("tool_calls" not in c["message"] for c in chunks), case
        assert chunks[-1]["done_reason"] == "stop", case


@pytest.mark.parametrize("closing", ["", "1" + "}" * 20_000], ids=["not-closed", "closed"])
def test_the_scan_ends_at_a_deeply_nested_object(fu, closing):
    """The bound is CPU time, so that other load on the machine does not count."""
    answer = JSON_CALL.replace("tool_call>", "x>") + '{"a":' * 20_000 + closing

    start = time.process_time()
    calls = fu.get_tool_calls(answer, WEATHER_TOOLS)
    elapsed = time.process_time() - start

    assert calls == PARIS_CALL
    assert elapsed < 1, f"the scan took {elapsed:.2f} s CPU"


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "stream"])
def test_arguments_in_a_string_are_an_object_on_api_chat_and_a_string_on_v1(monkeypatch, stream):
    answer = r'{"name": "get_weather", "arguments": "{\"city\":\"Zürich\"}"}'

    ollama, openai = [_chat(monkeypatch, [answer], WEATHER_TOOLS, stream=stream, openai=openai)
                      for openai in (False, True)]

    if stream:
        message = ollama[0]["message"]
        openai_message = next(c["choices"][0]["delta"] for c in openai if "tool_calls" in c["choices"][0]["delta"])
    else:
        message, openai_message = ollama["message"], openai["choices"][0]["message"]
    assert message["tool_calls"][0]["function"]["arguments"] == {"city": "Zürich"}
    assert openai_message["tool_calls"][0]["function"]["arguments"] == '{"city": "Zürich"}'


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "stream"])
def test_only_the_declared_call_of_an_answer_is_sent_and_the_log_says_why(monkeypatch, caplog, stream):
    caplog.set_level(logging.INFO, logger="rkllama.format_utils")
    unknown = '{"name": "Alice", "arguments": {"city": "Oslo"}}'
    declared = '{"name": "get_weather", "arguments": {"city": "Paris"}}'
    for answer in (f"{unknown} {declared}", f"<tool_call>{unknown}</tool_call><tool_call>{declared}</tool_call>",
                   f"<tool_call>{unknown}</tool_call>{declared}"):
        caplog.clear()
        result = _chat(monkeypatch, [answer], WEATHER_TOOLS, stream=stream)

        message = (result[0] if stream else result)["message"]
        assert without_id_and_index(message["tool_calls"]) == PARIS_CALL
        assert [(r.levelname, r.getMessage()) for r in caplog.records if r.name == "rkllama.format_utils"] == [
            ("INFO", "JSON object not used as a tool call: unknown tool name")]


def test_the_log_names_each_reason_once_and_no_ordinary_object(fu, caplog):
    caplog.set_level(logging.INFO, logger="rkllama.format_utils")

    fu.get_tool_calls('{"name": "Alice", "age": 5} {"arguments": {}} {"x": NaN} ' + JSON_CALL, WEATHER_TOOLS)
    assert caplog.records == []

    fu.get_tool_calls('{"name": "x", "arguments": {}} {"name": "y", "parameters": {}} {"name": "get_weather", '
                      '"arguments": 1} {"name": "get_weather", "arguments": {}, "z": NaN}', WEATHER_TOOLS)
    assert [r.getMessage() for r in caplog.records] == [
        "JSON object not used as a tool call: arguments are not an object, invalid number, unknown tool name"]


def test_a_malformed_tool_of_the_request_declares_no_name(fu):
    malformed = ["get_weather", {"name": "get_weather"}, {"function": None}, {"function": {}}]

    assert fu.get_tool_calls(JSON_CALL, malformed) == []
    assert fu.get_tool_calls(JSON_CALL, malformed + WEATHER_TOOLS) == PARIS_CALL


def test_a_call_whose_arguments_are_no_object_stays_beside_an_xml_call(monkeypatch):
    bad = '<tool_call>{"name": "get_weather", "arguments": [1]}</tool_call>'
    body = _chat(monkeypatch, [XML_CALL, bad], WEATHER_TOOLS)

    assert without_id_and_index(body["message"]["tool_calls"]) == PARIS_CALL
    assert body["message"]["content"] == bad


def test_chat_complete_without_tools_returns_the_text(monkeypatch):
    body = _chat(monkeypatch, [JSON_CALL], None)

    assert "tool_calls" not in body["message"]
    assert body["message"]["content"] == JSON_CALL
    assert body["done_reason"] == "stop"


@pytest.mark.parametrize("tokens", [
    ["<tool_call>", JSON_CALL[len("<tool_call>"):]],
    ["<tool", JSON_CALL[len("<tool"):]],
], ids=["tag-one-token", "tag-split"])
def test_json_chat_stream_sends_one_tool_chunk(monkeypatch, tokens):
    chunks = _chat(monkeypatch, tokens, WEATHER_TOOLS, stream=True)

    assert len(chunks) == 2, chunks
    assert without_id_and_index(chunks[0]["message"]["tool_calls"]) == PARIS_CALL
    assert chunks[0]["message"]["content"] == ""
    assert chunks[0]["done"] is False
    assert chunks[1]["done"] is True and chunks[1]["done_reason"] == "stop"


def test_chat_stream_text_answer_is_streamed_as_text(monkeypatch):
    tokens = ["The weather ", "is sunny."]
    chunks = _chat(monkeypatch, tokens, WEATHER_TOOLS, stream=True)

    assert [c["message"]["content"] for c in chunks[:-1]] == tokens
    assert all("tool_calls" not in c["message"] for c in chunks)
    assert chunks[-1]["done"] is True and chunks[-1]["done_reason"] == "stop"


def test_json_openai_complete_shape(monkeypatch):
    body = _chat(monkeypatch, [JSON_CALL], WEATHER_TOOLS, openai=True)

    choice = body["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    (call,) = choice["message"]["tool_calls"]
    assert call["id"].startswith("call_") and call["type"] == "function"
    assert call["function"] == {"name": "get_weather", "arguments": '{"city": "Paris"}'}


def test_json_openai_stream_arguments_are_a_json_string(monkeypatch):
    chunks = _chat(monkeypatch, [JSON_CALL], WEATHER_TOOLS, stream=True, openai=True)

    tool_deltas = [c["choices"][0]["delta"] for c in chunks if c["choices"] and "tool_calls" in c["choices"][0]["delta"]]
    assert len(tool_deltas) == 1, chunks
    (call,) = tool_deltas[0]["tool_calls"]
    assert call["id"].startswith("call_") and call["type"] == "function" and call["index"] == 0
    assert call["function"]["name"] == "get_weather"
    assert call["function"]["arguments"] == '{"city": "Paris"}'
    finish = [c["choices"][0]["finish_reason"] for c in chunks if c["choices"]]
    assert finish[-1] == "tool_calls"


TWO_CALLS = ('<tool_call>{"name": "a", "arguments": {"city": "Zürich", "days": 3, "due": null}}</tool_call>\n'
             '<tool_call>{"name": "b", "arguments": {}}</tool_call>')


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "stream"])
def test_each_openai_call_has_an_id_a_type_an_index_and_string_arguments(monkeypatch, stream):
    answer = _chat(monkeypatch, [TWO_CALLS], AB_TOOLS, stream=stream, openai=True)

    messages = [c["choices"][0]["delta"] for c in answer] if stream else [answer["choices"][0]["message"]]
    calls = [call for message in messages for call in message.get("tool_calls", [])]
    ids = [call.pop("id") for call in calls]
    assert len(set(ids)) == 2 and all(re.fullmatch("call_[a-z0-9]{8}", i) for i in ids)
    assert calls == [
        {"type": "function", "index": 0,
         "function": {"name": "a", "arguments": '{"city": "Zürich", "days": 3, "due": null}'}},
        {"type": "function", "index": 1, "function": {"name": "b", "arguments": "{}"}}]


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "stream"])
def test_the_calls_of_api_chat_have_an_id_an_index_and_object_arguments(monkeypatch, stream):
    text = TWO_CALLS.replace('"name": "b"', '"name": "b", "index": 7') + _xml_call("c", ("x", "1"))
    answers = [_chat(monkeypatch, [text], AB_TOOLS, stream=stream) for _ in range(2)]

    first, second = [(answer[0] if stream else answer)["message"]["tool_calls"] for answer in answers]
    assert without_id_and_index(first) == without_id_and_index(second) == [
        {"function": {"name": "a", "arguments": {"city": "Zürich", "days": 3, "due": None}}},
        {"function": {"name": "b", "arguments": {}}},
        {"function": {"name": "c", "arguments": {"x": "1"}}}]
    assert {call["id"] for call in first}.isdisjoint(call["id"] for call in second)


def _xml_call(name, *params, before="\n", after="\n"):
    body = "".join(f"<parameter={p}>{v}</parameter>\n" for p, v in params)
    return f"<tool_call>{before}<function={name}>\n{body}</function>{after}</tool_call>"


# The answer of Qwen3.5-2B on the board to "What is the weather in Paris right now?"
XML_CALL = _xml_call("get_weather", ("city", "\nParis\n"))

FORECAST_TOOLS = [{"type": "function", "function": {
    "name": "get_forecast", "parameters": {"type": "object", "properties": {
        "city": {"type": "string"}, "days": {"type": "integer"}, "metric": {"type": "boolean"}}}}}]

NOTE_TOOLS = [{"type": "function", "function": {
    "name": "add_note", "parameters": {"type": "object", "properties": {
        "text": {"type": "string"}, "urgent": {"type": "boolean"}, "due": {"type": ["string", "null"]}}}}}]
NOTE_CALL = _xml_call("add_note", ("text", "\nDon't forget the milk\n"), ("urgent", "\ntrue\n"), ("due", "\nnull\n"))
NOTE_ARGUMENTS = {"text": "Don't forget the milk", "urgent": True, "due": None}


def _same(actual, expected):
    # In Python, 1 == 1.0 == True
    return type(actual) is type(expected) and actual == expected


def test_xml_reproduction_answer_is_a_tool_call(fu):
    calls, content, used_xml = fu.extract_tool_calls(XML_CALL, WEATHER_TOOLS)

    assert calls == PARIS_CALL
    assert content == ""
    assert used_xml is True
    assert fu.get_tool_calls(XML_CALL, WEATHER_TOOLS) == PARIS_CALL


@pytest.mark.parametrize("raw, schema, expected", [
    ("\n42\n", {"type": "integer"}, 42),
    ("\n-7\n", {"type": "integer"}, -7),
    ("\n 12 \n", {"type": "integer"}, 12),
    ("\n2.5\n", {"type": "number"}, 2.5),
    ("\n3\n", {"type": "number"}, 3),
    ("\n-1.5e3\n", {"type": "number"}, -1500.0),
    ("\nTrue\n", {"type": "boolean"}, True),
    ("\nfalse\n", {"type": "boolean"}, False),
    ("\nnull\n", {"type": "null"}, None),
    ('\n{"unit": "C", "hours": [1, 2]}\n', {"type": "object"}, {"unit": "C", "hours": [1, 2]}),
    ('\n[1, "x", null]\n', {"type": "array"}, [1, "x", None]),
    ("\n42\n", {"type": "string"}, "42"),
    ("\n42\n", {"type": ["integer", "null"]}, 42),
    ("\nnull\n", {"type": ["integer", "null"]}, None),
    ("\nnull\n", {"type": ["string", "null"]}, None),
    ("\n42\n", {"type": ["string", "integer"]}, "42"),
    ("\n42\n", {"type": ["integer", "string"]}, 42),
    ("\nabc\n", {"type": ["integer", "string"]}, "abc"),
    ("\n5\n", {"anyOf": [{"type": "integer"}, {"type": "string"}]}, 5),
    ("\nfive\n", {"anyOf": [{"type": "integer"}, {"type": "string"}]}, "five"),
    ("\nnull\n", {"oneOf": [{"type": "boolean"}, {"type": "null"}]}, None),
    ("\ntrue\n", {"oneOf": [{"type": "boolean"}, {"type": "null"}]}, True),
])
def test_xml_value_types_follow_the_schema(fu, raw, schema, expected):
    assert _same(fu.coerce_xml_value(raw, schema), expected)


@pytest.mark.parametrize("raw, schema, expected", [
    ("\nnan\n", {"type": "number"}, "nan"),
    ("\ninf\n", {"type": "number"}, "inf"),
    ("\n1e999\n", {"type": "number"}, "1e999"),
    ("\n3.0x\n", {"type": "number"}, "3.0x"),
    ("\n4.5\n", {"type": "integer"}, "4.5"),
    ("\nyes\n", {"type": "boolean"}, "yes"),
    ("\nNone\n", {"type": "null"}, "None"),
    ("\n{bad\n", {"type": "object"}, "{bad"),
    ("\n[1]\n", {"type": "object"}, "[1]"),
    ('\n{"a": 1}\n', {"type": "array"}, '{"a": 1}'),
    ('\n{"a": NaN}\n', {"type": "object"}, '{"a": NaN}'),
    ('\n{"a": 1e999}\n', {"type": "object"}, '{"a": 1e999}'),
    ("[" * 100000, {"type": "array"}, "[" * 100000),       # json.loads raises RecursionError
    ("\nnan\n", {"type": ["number", "null"]}, "nan"),
    ("\nmaybe\n", {"anyOf": [{"type": "integer"}, {"type": "boolean"}]}, "maybe"),
])
def test_xml_value_that_does_not_convert_stays_a_string(fu, raw, schema, expected):
    assert _same(fu.coerce_xml_value(raw, schema), expected)


@pytest.mark.parametrize("schema", [{"type": "integer"}, {"type": "number"}])
def test_xml_integer_longer_than_int_accepts_stays_a_string(fu, schema):
    # 0 means that this Python has no limit, or that it is turned off
    limit = getattr(sys, "get_int_max_str_digits", lambda: 0)()
    if not limit:
        pytest.skip("this Python has no int() digit limit")
    digits = "9" * (limit + 1)

    assert _same(fu.coerce_xml_value(f"\n{digits}\n", schema), digits)


@pytest.mark.parametrize("schema", [None, {}, {"type": "weird"}, {"$ref": "#/$defs/Days"}, {"anyOf": [{"$ref": "#/x"}]}])
def test_xml_value_without_a_usable_schema_is_a_string(fu, schema):
    assert _same(fu.coerce_xml_value("\n42\n", schema), "42")


@pytest.mark.parametrize("tools", [
    None,
    WEATHER_TOOLS,
    [{"type": "function", "function": {"name": "get_forecast"}}],
], ids=["no-tools", "unknown-tool", "no-schema"])
def test_xml_values_are_strings_without_a_schema_for_the_tool(fu, tools):
    answer = _xml_call("get_forecast", ("days", "\n3\n"), ("metric", "\ntrue\n"))

    calls, _, _ = fu.extract_tool_calls(answer, tools)

    assert calls == [{"function": {"name": "get_forecast", "arguments": {"days": "3", "metric": "true"}}}]


def test_xml_values_are_typed_per_parameter_of_the_called_tool(fu):
    tools = WEATHER_TOOLS + FORECAST_TOOLS
    answer = _xml_call("get_forecast", ("city", "\n42\n"), ("days", "\n3\n"), ("metric", "\nfalse\n"), ("extra", "\n7\n"))

    (call,) = fu.get_tool_calls(answer, tools)

    arguments = call["function"]["arguments"]
    assert _same(arguments["city"], "42") and _same(arguments["days"], 3) and _same(arguments["metric"], False)
    assert _same(arguments["extra"], "7")


@pytest.mark.parametrize("raw, expected", [
    ("Paris", "Paris"),
    ("\n\nParis\n\n", "\nParis\n"),
    ("\n  two\nlines <b>a</b> x > y\n", "  two\nlines <b>a</b> x > y"),
    ("\n  leading spaces kept  \n", "  leading spaces kept  "),
    ("\n", ""),
    ("\r\nParis\r\n", "Paris"),
    ("\r\n\r\nParis\r\n\r\n", "\r\nParis\r\n"),
    ("\r\nParis\n", "Paris"),
    ("\r\n", ""),
    ("\r\n  two\r\nlines\r\n", "  two\r\nlines"),
])
def test_xml_string_values_keep_their_text(fu, raw, expected):
    (call,) = fu.get_tool_calls(_xml_call("get_weather", ("city", raw)), WEATHER_TOOLS)

    assert call["function"]["arguments"] == {"city": expected}


def test_xml_names_are_stripped_and_order_is_kept(fu):
    answer = "<tool_call>\n<function= get_forecast >\n<parameter= metric >\nfalse\n</parameter>\n" \
             "<parameter=city>\nOslo\n</parameter>\n</function>\n</tool_call>"

    (call,) = fu.get_tool_calls(answer, FORECAST_TOOLS)

    assert call["function"]["name"] == "get_forecast"
    assert list(call["function"]["arguments"].items()) == [("metric", False), ("city", "Oslo")]


def test_xml_duplicate_empty_and_no_parameters(fu):
    duplicate = _xml_call("get_weather", ("city", "\nParis\n"), ("city", "\nLyon\n"))
    empty = _xml_call("get_weather", ("city", ""))
    none = _xml_call("get_time")
    tight = "<tool_call><function=get_time></function></tool_call>"

    assert fu.get_tool_calls(duplicate) == [{"function": {"name": "get_weather", "arguments": {"city": "Lyon"}}}]
    assert fu.get_tool_calls(empty) == [{"function": {"name": "get_weather", "arguments": {"city": ""}}}]
    assert fu.get_tool_calls(none) == [{"function": {"name": "get_time", "arguments": {}}}]
    assert fu.get_tool_calls(tight) == [{"function": {"name": "get_time", "arguments": {}}}]


def test_several_blocks_give_several_calls_in_text_order(fu):
    json_call = '<tool_call>\n{"name": "get_time", "arguments": {"zone": "CET"}}\n</tool_call>'
    second_xml = _xml_call("get_weather", ("city", "\nLyon\n"))
    answer = f"Checking both.\n{XML_CALL}\nand\n{second_xml}\nthen\n{json_call}\nDone."

    calls, content, used_xml = fu.extract_tool_calls(answer, WEATHER_TOOLS + [TIME_TOOL])

    assert calls == [PARIS_CALL[0],
                     {"function": {"name": "get_weather", "arguments": {"city": "Lyon"}}},
                     {"function": {"name": "get_time", "arguments": {"zone": "CET"}}}]
    assert content == "Checking both.\n\nand\n\nthen\n\nDone."
    assert used_xml is True
    assert fu.get_tool_calls(json_call + XML_CALL) == [calls[2], calls[0]]


# Each parameter value looks like a JSON call. The search for JSON calls must not find it when the XML
# block is malformed
LOOKS_LIKE_JSON = '\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n'
MALFORMED = {
    "unclosed-tool_call": ("<tool_call>\n<function=get_weather>\n<parameter=city>" + LOOKS_LIKE_JSON
                           + "</parameter>\n</function>\n", None),
    "empty-function-name": (_xml_call("", ("city", LOOKS_LIKE_JSON)), "empty or invalid function name"),
    "blank-function-name": (_xml_call("  ", ("city", LOOKS_LIKE_JSON)), "empty or invalid function name"),
    "newline-in-function-name": (_xml_call("get\nweather", ("city", LOOKS_LIKE_JSON)), "empty or invalid function name"),
    "empty-parameter-name": (_xml_call("get_weather", ("", LOOKS_LIKE_JSON)), "empty or invalid parameter name"),
    "missing-</function>": ("<tool_call>\n<function=get_weather>\n<parameter=city>" + LOOKS_LIKE_JSON
                            + "</parameter>\n</tool_call>", "text between elements or missing </function>"),
    "missing-</parameter>": ("<tool_call>\n<function=get_weather>\n<parameter=city>" + LOOKS_LIKE_JSON
                             + "</function>\n</tool_call>", "missing </parameter>"),
    "text-between-elements": ("<tool_call>\n<function=get_weather>\nI will look it up.\n<parameter=city>"
                              + LOOKS_LIKE_JSON + "</parameter>\n</function>\n</tool_call>",
                              "text between elements or missing </function>"),
    "text-after-</function>": (_xml_call("get_weather", ("city", LOOKS_LIKE_JSON), after="\nthanks\n"),
                               "text after </function>"),
    "two-functions": ("<tool_call>\n<function=get_weather>\n<parameter=city>" + LOOKS_LIKE_JSON
                      + "</parameter>\n</function>\n<function=get_time>\n</function>\n</tool_call>",
                      "text after </function>"),
}


@pytest.mark.parametrize("case", list(MALFORMED))
def test_malformed_xml_block_stays_text(fu, caplog, case):
    answer, reason = MALFORMED[case]
    caplog.set_level(logging.INFO, logger="rkllama.format_utils")

    calls, content, used_xml = fu.extract_tool_calls(answer, WEATHER_TOOLS)

    assert calls == [] and used_xml is False
    assert content == answer.strip()
    rejected = [r.getMessage() for r in caplog.records if "XML tool call" in r.getMessage()]
    if reason is None:   # There is no complete block, so the XML parser does not run
        assert rejected == []
    else:
        assert rejected == [f"XML tool call block not parsed: {reason}; the block stays text"]
    assert all('"' not in m and "Paris" not in m for m in rejected)   # No answer text in the log


@pytest.mark.parametrize("case", list(MALFORMED))
def test_malformed_xml_block_chat_complete_is_text(monkeypatch, case):
    answer, _ = MALFORMED[case]

    body = _chat(monkeypatch, [answer], WEATHER_TOOLS)

    assert "tool_calls" not in body["message"]
    assert body["message"]["content"] == answer
    assert body["done_reason"] == "stop"


def test_xml_parameter_that_looks_like_a_json_call_is_only_a_value(fu):
    answer = _xml_call("get_weather", ("city", '\n{"name": "x", "arguments": {}}\n'))

    assert fu.get_tool_calls(answer, WEATHER_TOOLS) == [
        {"function": {"name": "get_weather", "arguments": {"city": '{"name": "x", "arguments": {}}'}}}]


def test_inline_function_tag_in_prose_is_not_a_call(fu):
    answer = f"Write <function=delete_all><parameter=x>1</parameter></function> to call it.\n{XML_CALL}"

    calls, content, _ = fu.extract_tool_calls(answer, WEATHER_TOOLS)

    assert calls == PARIS_CALL
    assert content == "Write <function=delete_all><parameter=x>1</parameter></function> to call it."


def test_xml_parser_exception_keeps_the_block_as_text(fu, monkeypatch, caplog):
    def broken(*args, **kwargs):
        raise RuntimeError("bug: secret answer text")
    monkeypatch.setattr(fu, "_parse_xml_tool_call_strict", broken)

    calls, content, _ = fu.extract_tool_calls(XML_CALL, WEATHER_TOOLS)

    assert calls == [] and content == XML_CALL
    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING] == [
        "XML tool call parser failed (RuntimeError); the block stays text"]


def test_xml_chat_complete_reproduction(monkeypatch):
    body = _chat(monkeypatch, ["<tool_call>", XML_CALL[len("<tool_call>"):]], WEATHER_TOOLS)

    assert without_id_and_index(body["message"]["tool_calls"]) == PARIS_CALL
    assert body["message"]["content"] == ""
    assert body["done_reason"] == "stop"


def test_xml_chat_complete_types_arguments_from_the_request_tools(monkeypatch):
    answer = _xml_call("get_forecast", ("city", "\nOslo\n"), ("days", "\n3\n"), ("metric", "\ntrue\n"))

    body = _chat(monkeypatch, [answer], FORECAST_TOOLS)

    (call,) = body["message"]["tool_calls"]
    assert call["function"]["arguments"] == {"city": "Oslo", "days": 3, "metric": True}
    assert _same(call["function"]["arguments"]["days"], 3)


def test_xml_chat_complete_keeps_the_text_around_the_blocks(monkeypatch):
    body = _chat(monkeypatch, ["Let me check.\n", XML_CALL, "\nOne moment. "], WEATHER_TOOLS)

    assert without_id_and_index(body["message"]["tool_calls"]) == PARIS_CALL
    assert body["message"]["content"] == "Let me check.\n\nOne moment."
    assert body["done_reason"] == "stop"


@pytest.mark.parametrize("tokens", [
    ["<tool_call>", XML_CALL[len("<tool_call>"):]],
    ["<tool", XML_CALL[len("<tool"):]],
], ids=["tag-one-token", "tag-split"])
def test_xml_chat_stream_sends_one_tool_chunk(monkeypatch, tokens):
    chunks = _chat(monkeypatch, tokens, WEATHER_TOOLS, stream=True)

    assert len(chunks) == 2, chunks
    assert without_id_and_index(chunks[0]["message"]["tool_calls"]) == PARIS_CALL
    assert chunks[0]["message"]["content"] == ""
    assert chunks[1]["done"] is True and chunks[1]["done_reason"] == "stop"


def test_xml_chat_stream_types_arguments_from_the_request_tools(monkeypatch):
    answer = _xml_call("get_forecast", ("days", "\n3\n"))

    chunks = _chat(monkeypatch, ["<tool_call>", answer[len("<tool_call>"):]], FORECAST_TOOLS, stream=True)

    assert without_id_and_index(chunks[0]["message"]["tool_calls"]) == [
        {"function": {"name": "get_forecast", "arguments": {"days": 3}}}]


@pytest.mark.parametrize("filler_tokens", [0, 150], ids=["short", "over-100-tokens"])
def test_stream_with_unparsable_tool_call_block_is_sent_as_text(monkeypatch, filler_tokens):
    tokens = ["<tool_call>", "\n<function=get_weather>\nPlease wait.\n"] + ["word "] * filler_tokens + ["</function>\n</tool_call>"]

    chunks = _chat(monkeypatch, tokens, WEATHER_TOOLS, stream=True)

    assert all("tool_calls" not in c["message"] for c in chunks), chunks[:2]
    assert "".join(c["message"]["content"] for c in chunks) == "".join(tokens)
    assert chunks[-1]["done"] is True and chunks[-1]["done_reason"] == "stop"


def test_xml_openai_complete_shape(monkeypatch):
    body = _chat(monkeypatch, [XML_CALL], WEATHER_TOOLS, openai=True)

    choice = body["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    (call,) = choice["message"]["tool_calls"]
    assert call["id"].startswith("call_") and call["type"] == "function"
    assert call["function"] == {"name": "get_weather", "arguments": '{"city": "Paris"}'}


def test_xml_openai_stream_arguments_are_valid_json(monkeypatch):
    ollama_chunks = _chat(monkeypatch, [NOTE_CALL], NOTE_TOOLS, stream=True)
    openai_chunks = _chat(monkeypatch, [NOTE_CALL], NOTE_TOOLS, stream=True, openai=True)

    assert ollama_chunks[0]["message"]["tool_calls"][0]["function"]["arguments"] == NOTE_ARGUMENTS
    tool_deltas = [c["choices"][0]["delta"] for c in openai_chunks if c["choices"] and "tool_calls" in c["choices"][0]["delta"]]
    (call,) = tool_deltas[0]["tool_calls"]
    assert call["id"].startswith("call_") and call["type"] == "function" and call["index"] == 0
    assert call["function"]["name"] == "add_note"
    assert json.loads(call["function"]["arguments"]) == NOTE_ARGUMENTS
    assert [c["choices"][0]["finish_reason"] for c in openai_chunks if c["choices"]][-1] == "tool_calls"


def _openai_stream_arguments(fu, arguments):
    line = json.dumps({"model": "m", "message": {"role": "assistant", "content": "",
                                                  "tool_calls": [{"id": "call_1", "function": {
                                                      "index": 0, "name": "f", "arguments": arguments}}]},
                       "done": False})
    (sse,) = list(fu.ollama_chat_stream_to_openai_chat_completions_chunks([line]))
    chunk = json.loads(sse[len("data: "):])
    return chunk["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"]


@pytest.mark.parametrize("arguments", [
    {"city": "Paris"},
    {"city": "Zürich", "days": 3, "ratio": 0.5, "nested": {"list": ["a", 1]}},
    {},
])
def test_openai_stream_arguments_bytes_unchanged_for_strings_and_numbers(fu, arguments):
    old_formula = str(arguments).replace("'", '"')

    assert _openai_stream_arguments(fu, arguments) == old_formula


@pytest.mark.parametrize("arguments", [
    {"urgent": True, "due": None},
    {"text": "Don't forget"},
    {"quote": 'say "hi"', "path": "C:\\tmp"},
])
def test_openai_stream_arguments_are_json_for_any_value(fu, arguments):
    assert json.loads(_openai_stream_arguments(fu, arguments)) == arguments


def test_unclosed_tool_call_tags_are_scanned_in_linear_time(fu):
    """An answer full of unclosed tags must not stall the request thread. On a laptop, a quadratic scan
    with the regex <tool_call>(.*?)</tool_call> takes about 3.4 s of CPU time for this answer, and the
    linear scan less than 1 ms. The bound is CPU time, so that other load on the machine does not
    count."""
    answer = "<tool_call>" * 10_000

    start = time.process_time()
    calls, content, used_xml = fu.extract_tool_calls(answer, WEATHER_TOOLS)
    elapsed = time.process_time() - start

    assert (calls, content, used_xml) == ([], answer, False)
    assert elapsed < 0.25, f"scanning {len(answer)} chars took {elapsed:.2f} s CPU"


_REFERENCE_BLOCK_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)


@pytest.mark.parametrize("text", [
    "",
    "no tags at all",
    "<tool_call></tool_call>",
    "<tool_call>x</tool_call>",
    "a<tool_call>x</tool_call>b<tool_call>y</tool_call>c",
    "<tool_call>\nmulti\nline\n</tool_call>",
    "<tool_call>a<tool_call>b</tool_call>",
    "<tool_call><tool_call></tool_call></tool_call>",
    "<tool_call>x</tool_call><tool_call>",
    "<tool_call>x</tool_call>" + "<tool_call>" * 3,
    "</tool_call><tool_call>x</tool_call>",
    "<tool_call>x</tool_call></tool_call>",
    "<tool_call>" * 3,
    "<tool_call" + "x</tool_call>",
])
def test_block_scan_finds_the_same_blocks_as_the_lazy_regex(fu, text):
    expected = [(m.start(), m.end(), m.group(1)) for m in _REFERENCE_BLOCK_RE.finditer(text)]
    assert list(fu._tool_call_blocks(text)) == expected


def test_closed_call_after_an_unclosed_tag_is_found(fu):
    # The block starts at the unclosed tag, so "oops" leaves the content together with the call
    answer = "Let me check. <tool_call>oops " + JSON_CALL + " Done."
    calls, content, used_xml = fu.extract_tool_calls(answer, WEATHER_TOOLS)
    assert (calls, content, used_xml) == (PARIS_CALL, "Let me check.  Done.", False)


def test_closed_call_followed_by_unclosed_tags_is_found(fu):
    answer = JSON_CALL + "\n<tool_call>" * 3
    calls, content, used_xml = fu.extract_tool_calls(answer, WEATHER_TOOLS)
    assert (calls, content, used_xml) == (PARIS_CALL, "<tool_call>\n<tool_call>\n<tool_call>", False)


THINKING = "<think>\nThe user wants the weather in Paris.\n</think>\n\n"
# The end of a rendered prompt of Qwen3.5 with thinking on
THINK_PROMPT = "<|im_start|>assistant\n<think>\n"


def test_xml_chat_complete_keeps_thinking_out_of_content(monkeypatch):
    body = _chat(monkeypatch, [THINKING, "I will check.\n", XML_CALL], WEATHER_TOOLS, enable_thinking=True)

    assert without_id_and_index(body["message"]["tool_calls"]) == PARIS_CALL
    content = body["message"]["content"]
    assert "<think>" not in content and "The user wants" not in content, content
    assert body["message"]["thinking"] == "The user wants the weather in Paris.\n"


@pytest.mark.parametrize("call", [JSON_CALL, XML_CALL], ids=["json", "xml"])
def test_chat_complete_ignores_a_tool_call_inside_thinking(monkeypatch, call):
    tokens = ["<think>\nI could call ", call, " but I know it.\n</think>\n\n", "It is sunny in Paris."]

    body = _chat(monkeypatch, tokens, WEATHER_TOOLS, enable_thinking=True)
    chunks = _chat(monkeypatch, tokens, WEATHER_TOOLS, stream=True, enable_thinking=True)

    assert all("tool_calls" not in c["message"] for c in chunks) and chunks[-1]["done_reason"] == "stop"
    assert "tool_calls" not in body["message"], body["message"]
    assert body["done_reason"] == "stop"


def _stream_result(chunks):
    calls = [c["message"]["tool_calls"] for c in chunks if "tool_calls" in c.get("message", {})]
    return (without_id_and_index(calls[0]) if calls else None), chunks[-1]["done_reason"]


@pytest.mark.parametrize("call", [JSON_CALL, XML_CALL], ids=["json", "xml"])
def test_call_after_thinking_gives_the_same_result_stream_and_non_stream(monkeypatch, call):
    tokens = ["<think>\nThe user wants the weather in Paris.\n", "</think>", "\n\nI will check.\n", call]

    body = _chat(monkeypatch, tokens, WEATHER_TOOLS, enable_thinking=True)
    chunks = _chat(monkeypatch, tokens, WEATHER_TOOLS, stream=True, enable_thinking=True)

    assert (without_id_and_index(body["message"]["tool_calls"]), body["done_reason"]) == (PARIS_CALL, "stop")
    assert _stream_result(chunks) == (PARIS_CALL, "stop")
    assert "The user wants" not in body["message"]["content"]


@pytest.mark.parametrize("call", [JSON_CALL, XML_CALL], ids=["json", "xml"])
def test_thinking_without_end_tag_gives_no_call(monkeypatch, call):
    # For example an answer that the token limit cuts inside the thinking: a call in it is only a draft
    tokens = ["<think>\nMaybe ", call, " later."]

    body = _chat(monkeypatch, tokens, WEATHER_TOOLS, enable_thinking=True)
    chunks = _chat(monkeypatch, tokens, WEATHER_TOOLS, stream=True, enable_thinking=True)

    assert ("tool_calls" not in body["message"], body["done_reason"]) == (True, "stop")
    assert _stream_result(chunks) == (None, "stop")


def test_thinking_answer_without_a_call_has_the_thinking_apart_from_the_content(monkeypatch):
    tokens = [THINKING, "It is sunny in Paris."]

    body = _chat(monkeypatch, tokens, WEATHER_TOOLS, enable_thinking=True)

    assert "tool_calls" not in body["message"]
    assert body["message"]["content"] == "It is sunny in Paris."
    assert body["message"]["thinking"] == "The user wants the weather in Paris.\n"


def test_call_with_thinking_off_is_still_found_after_a_think_block(monkeypatch):
    body = _chat(monkeypatch, [THINKING, JSON_CALL], WEATHER_TOOLS)

    assert (without_id_and_index(body["message"]["tool_calls"]), body["done_reason"]) == (PARIS_CALL, "stop")


# With tools, a stream holds the answer tokens back until the 100th (max_token_to_wait_for_tool_call in
# server_utils.py), or to the end of the answer if a <tool_call> tag comes before it. The token counts
# in the tests below are chosen around that number

def test_a_long_text_answer_with_tools_streams_every_token_in_order(monkeypatch):
    tokens = [f"w{i} " for i in range(150)]

    chunks = _chat(monkeypatch, tokens, WEATHER_TOOLS, stream=True)

    assert [c["message"]["content"] for c in chunks[:-1]] == tokens
    assert chunks[-1]["done"] is True


def test_a_tool_call_start_in_the_first_tokens_gives_one_tool_chunk_whatever_follows(monkeypatch):
    # With fewer than 100 answer tokens, the search at the end of the answer also finds the call and
    # hides a broken check of the first tokens
    tokens = ["<tool_call>", JSON_CALL[len("<tool_call>"):]] + [" "] * 120

    chunks = _chat(monkeypatch, tokens, WEATHER_TOOLS, stream=True)

    assert len(chunks) == 2
    assert without_id_and_index(chunks[0]["message"]["tool_calls"]) == PARIS_CALL
    assert chunks[-1]["done"] is True


@pytest.mark.parametrize("tokens", [
    [f"w{i} " for i in range(150)],
    ["<tool_call>", "no json here", " at all"],
    ["Hel", "lo"],
], ids=["held-past-100", "tag-without-call", "short"])
def test_held_tokens_are_replayed_in_order_without_a_pause(monkeypatch, tokens):
    pauses = []
    monkeypatch.setattr(time, "sleep", pauses.append)   # server_utils.py uses the same time module

    chunks = _chat(monkeypatch, tokens, WEATHER_TOOLS, stream=True)

    assert [c["message"]["content"] for c in chunks[:-1]] == tokens
    assert chunks[-1]["done"] is True
    assert pauses == []


def _pairs(chunks):
    return [(c["message"].get("thinking", ""), c["message"]["content"]) for c in chunks[:-1]]


# No token of these answers counts as an answer token, so nothing is held back. The replay of held
# tokens at the end of the answer must not send a token again
@pytest.mark.parametrize("tokens, tools, thinking, sent", [
    (["a", " b"], None, True, [("a", ""), (" b", "")]),
    (["</think>"], None, False, [("", "</think>")]),
    (["a", " b", "</think>"], None, True, [("a", ""), (" b", "")]),
    (["a", " b"], WEATHER_TOOLS, True, [("a", ""), (" b", "")]),
], ids=["thinking-only", "only-end-think", "thinking-then-end-think", "tools-thinking-only"])
def test_each_token_is_streamed_exactly_once(monkeypatch, tokens, tools, thinking, sent):
    chunks = _chat(monkeypatch, tokens, tools, stream=True, enable_thinking=thinking,
                   prompt_text=THINK_PROMPT if thinking else "prompt")

    assert _pairs(chunks) == sent
    assert chunks[-1]["done"] is True


THINKING_WITH_TAG = ["<think>", "maybe <tool_call> later ", "</think>"]


def test_a_tool_call_tag_inside_the_thinking_does_not_hold_the_stream(monkeypatch):
    tokens = THINKING_WITH_TAG + [f"w{i} " for i in range(150)]
    server_utils = _server_utils(monkeypatch, tokens)
    pipes = []
    manager = sys.modules["rkllama.api.variables"].worker_manager_rkllm
    inference = manager.inference

    def recording_inference(*args, **kwargs):
        pipes.append(inference(*args, **kwargs))
        return pipes[-1]

    monkeypatch.setattr(manager, "inference", recording_inference)

    result = server_utils.ChatEndpointHandler.handle_request(
        "qwen-test", [{"role": "user", "content": "q"}], stream=True, tools=WEATHER_TOOLS,
        enable_thinking=True, api="ollama")
    lines = iter(result.response)
    first = json.loads(next(lines))
    unread_at_first_chunk = len(pipes[0].messages)
    chunks = [first] + [json.loads(line) for line in lines]

    assert unread_at_first_chunk > 0
    assert all("tool_calls" not in c["message"] for c in chunks)
    assert _pairs(chunks) == [("maybe <tool_call> later ", "")] + [("", token) for token in tokens[3:]]
    assert chunks[-1]["done"] is True


def test_a_tag_inside_the_thinking_and_a_call_after_100_answer_tokens_is_no_call(monkeypatch):
    # From the 100th answer token on, the stream sends the answer as text, also a later call
    call = ["<tool_call>", '{"name": "get_weather", "arguments": {"city": "Paris"}}', "</tool_call>"]
    tokens = THINKING_WITH_TAG + ["w "] * 100 + call

    chunks = _chat(monkeypatch, tokens, WEATHER_TOOLS, stream=True, enable_thinking=True)

    assert all("tool_calls" not in c["message"] for c in chunks), chunks[-3:]
    assert chunks[-1]["done"] is True and chunks[-1]["done_reason"] == "stop"


def _stream_ending_in(monkeypatch, tokens, end, tools=WEATHER_TOOLS, openai=False):
    """In place of the finished tuple, the worker sends nothing (``end`` is "timeout") or an error
    message ("error")."""
    server_utils = _server_utils(monkeypatch, tokens)
    init = FakePipe.__init__

    def init_ending(self, tokens):
        init(self, tokens)
        if end == "timeout":
            self.messages.pop()
        else:
            self.messages[-1] = (server_utils.WORKER_TASK_ERROR, "boom")

    monkeypatch.setattr(FakePipe, "__init__", init_ending)
    monkeypatch.setattr(FakePipe, "poll", lambda self, timeout=None: bool(self.messages))
    result = route_answer(server_utils.ChatEndpointHandler.handle_request(
        "qwen-test", [{"role": "user", "content": "q"}], stream=True, tools=tools,
        enable_thinking=False, api="openai" if openai else "ollama"), openai, True, is_chat=True)
    lines = [line for line in result.response]
    if openai:
        payloads = [line[len("data: "):].strip() for line in lines]
        # As Ollama (middleware/openai.go, writeMidStreamError)
        assert payloads[-1] == "[DONE]" and payloads.count("[DONE]") == 1, payloads
        return [json.loads(p) for p in payloads[:-1]]
    return [json.loads(line) for line in lines]


def _texts(chunks):
    return [c["message"]["content"] for c in chunks[:-1]]


def _openai_texts(chunks):
    return [c["choices"][0]["delta"]["content"] for c in chunks[:-1]]


@pytest.mark.parametrize("end, error", [("timeout", "did not answer"), ("error", "boom")])
def test_held_tokens_are_sent_before_the_error_line(monkeypatch, end, error):
    chunks = _stream_ending_in(monkeypatch, ["Hello ", "world ", "again "], end)

    assert _texts(chunks) == ["Hello ", "world ", "again "]
    assert error in chunks[-1]["error"]
    assert not any(c.get("done") for c in chunks)


@pytest.mark.parametrize("end, error", [("timeout", "did not answer"), ("error", "boom")])
def test_held_tokens_are_sent_before_the_error_on_v1(monkeypatch, end, error):
    chunks = _stream_ending_in(monkeypatch, ["Hello ", "world "], end, openai=True)

    assert _openai_texts(chunks) == ["Hello ", "world "]
    assert error in chunks[-1]["error"]["message"]
    assert chunks[-1]["error"]["type"] == "api_error"    # As Ollama (openai/openai.go, NewError)


@pytest.mark.parametrize("count", [99, 100, 150])
@pytest.mark.parametrize("end", ["timeout", "error"])
def test_nothing_is_sent_twice_around_the_100th_token_replay(monkeypatch, end, count):
    # 99 tokens are still held when the error comes, 100 and 150 are already sent
    tokens = [f"w{i} " for i in range(count)]
    chunks = _stream_ending_in(monkeypatch, tokens, end)

    assert _texts(chunks) == tokens
    assert "error" in chunks[-1]


@pytest.mark.parametrize("end", ["timeout", "error"])
def test_a_pending_tool_call_tag_and_what_follows_are_dropped_on_an_error(monkeypatch, end):
    chunks = _stream_ending_in(monkeypatch, ["Hello ", "world ", "<tool_call>", '{"name": '], end)

    assert _texts(chunks) == ["Hello ", "world "]
    assert "error" in chunks[-1]


@pytest.mark.parametrize("end", ["timeout", "error"])
def test_an_error_without_tools_ends_the_live_stream_unchanged(monkeypatch, end):
    chunks = _stream_ending_in(monkeypatch, ["Hello ", "world "], end, tools=None)

    assert _texts(chunks) == ["Hello ", "world "]
    assert "error" in chunks[-1]


def _stream_with_unread_count(monkeypatch, tokens, enable_thinking):
    """Returns the chunks, and how many worker messages were unread when the first chunk came."""
    server_utils = _server_utils(monkeypatch, tokens, THINK_PROMPT if enable_thinking else "prompt")
    pipes = []
    manager = sys.modules["rkllama.api.variables"].worker_manager_rkllm
    inference = manager.inference

    def recording_inference(*args, **kwargs):
        pipes.append(inference(*args, **kwargs))
        return pipes[-1]

    monkeypatch.setattr(manager, "inference", recording_inference)

    result = server_utils.ChatEndpointHandler.handle_request(
        "qwen-test", [{"role": "user", "content": "q"}], stream=True, tools=WEATHER_TOOLS,
        enable_thinking=enable_thinking, api="ollama")
    lines = iter(result.response)
    first = json.loads(next(lines))
    unread_at_first_chunk = len(pipes[0].messages)
    return [first] + [json.loads(line) for line in lines], unread_at_first_chunk


def test_thinking_is_streamed_live_with_tools(monkeypatch):
    thinking = [f"t{i} " for i in range(300)]
    tokens = thinking + ["</think>"] + [f"w{i} " for i in range(150)]

    chunks, unread_at_first_chunk = _stream_with_unread_count(monkeypatch, tokens, enable_thinking=True)

    assert unread_at_first_chunk > len(thinking)
    assert _pairs(chunks) == [(token, "") for token in thinking] + [("", token) for token in tokens[300 + 1:]]
    assert chunks[-1]["done"] is True


def test_a_tool_call_after_streamed_thinking_gives_thinking_chunks_then_one_tool_chunk(monkeypatch):
    tokens = ["<think>\n", "The user wants the weather.\n", "</think>", "\n\n", JSON_CALL]

    chunks = _chat(monkeypatch, tokens, WEATHER_TOOLS, stream=True, enable_thinking=True)

    assert _pairs(chunks[:-1]) == [("The user wants the weather.\n", "")]
    assert all("tool_calls" not in c["message"] for c in chunks[:-2])
    assert without_id_and_index(chunks[-2]["message"]["tool_calls"]) == PARIS_CALL and chunks[-2]["message"]["content"] == ""
    assert chunks[-1]["done"] is True and chunks[-1]["done_reason"] == "stop"


def test_a_lone_end_think_after_held_answer_tokens_does_not_lose_them(monkeypatch):
    # With thinking off, </think> is text. It does not count for the hold, but it must keep its place
    # among the held tokens
    tokens = ["Hello ", "wor", "</think>", "ld ", "again "]

    chunks = _chat(monkeypatch, tokens, WEATHER_TOOLS, stream=True, enable_thinking=False)

    assert [c["message"]["content"] for c in chunks[:-1]] == tokens
    assert chunks[-1]["done"] is True


def test_thinking_only_with_tools_sends_each_token_once(monkeypatch):
    tokens = ["a", " b", " c"]

    chunks = _chat(monkeypatch, tokens, WEATHER_TOOLS, stream=True, enable_thinking=True, prompt_text=THINK_PROMPT)

    assert _pairs(chunks) == [("a", ""), (" b", ""), (" c", "")]
    assert chunks[-1]["done"] is True
