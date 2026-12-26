"""The content of an answer to a request with ``format``, through the real routes and handlers. A scripted
worker sends the text of the model."""
import json
import logging
import sys
import time

import pytest

from test_answer_at_route import MODEL, ROUTES, _answer, _request, _route
from test_gguf_proxy_busy import FakeRequest
from test_request_log import ScriptedManager, chat, sm  # noqa: F401
from test_tool_calls import JSON_CALL, PARIS_CALL, WEATHER_TOOLS, fu, without_id_and_index  # noqa: F401

NESTED = '{"user": {"address": {"city": "Brno"}}, "id": 1}'
LIST = '[{"a": 1}, {"a": 2}]'
PYTHON_STYLE = "{'city': 'Plzeň', 'temp': '25°C'}"
TRAILING_COMMA = '{"a": "x}y", "b": {"c": 1}, "n": 1,}'

OBJECT = {"type": "object"}
NESTED_SCHEMA = {"type": "object", "required": ["user"],
                 "properties": {"user": {"type": "object"}, "id": {"type": "integer"}}}


def _object_with(**types):
    return {"type": "object", "properties": {name: {"type": name_type} for name, name_type in types.items()}}


@pytest.fixture(params=["chat", "generate"])
def ask(request, monkeypatch, tmp_path, caplog):
    """The content that the client gets for the ``text`` of the model."""
    caplog.set_level(logging.DEBUG)
    name, path, _ = ROUTES[request.param]
    manager = ScriptedManager([], "finished")
    server, _ = _route(monkeypatch, tmp_path, manager)

    def content(text, format_spec):
        manager.tokens = [text]
        monkeypatch.setattr(server, "request", FakeRequest(path, {**_request(request.param, False), "format": format_spec}))
        status, data, _, _ = _answer(getattr(server, name)())
        assert status == 200
        body = json.loads(data)
        return body["message"]["content"] if request.param == "chat" else body["response"]

    return content


def format_lines(caplog):
    return [(r.levelname, r.getMessage()) for r in caplog.records
            if r.name == "rkllama.server_utils" and r.levelno >= logging.INFO]


NOT_FIT = [("INFO", f"The answer of model {MODEL} does not fit format; sending it unchanged")]


def cut(part, text):
    return [("INFO", f"Cut the answer of model {MODEL} to its JSON ({len(part)} of {len(text)} characters)")]


@pytest.mark.parametrize("text, format_spec", [
    (NESTED, "json"), (NESTED, {"type": "json"}), (NESTED, NESTED_SCHEMA),
    (LIST, "JSON"), (LIST, {"type": "array", "items": OBJECT}),
    ("{}", "json"), ("{}", OBJECT), ("[]", "json"),
    ('{"name": "A", "age": 3}', _object_with(name="string")),
    ('{"n":5.0,\n "city":"Plzeň"}\n', _object_with(n="integer", city="string")),
])
def test_an_answer_that_is_json_stays_as_it_is(ask, caplog, text, format_spec):
    assert (ask(text, format_spec), format_lines(caplog)) == (text, [])


@pytest.mark.parametrize("text, format_spec", [
    (PYTHON_STYLE, "json"), (PYTHON_STYLE, _object_with(city="string")),
    (TRAILING_COMMA, "json"), (TRAILING_COMMA, OBJECT),
    ("{a: 1, b: 'x'}", "json"), ("{a: 1, b: 'x'}", _object_with(a="integer")),
    ("no JSON", "json"), ("", "json"),
    ('{"a": {"b": 1}, "c": ', "json"),
    (LIST, OBJECT), (f"```json\n{LIST}\n```", OBJECT), ("```\nnull\n```", "json"),
    ('See [1]: {"a": 1, "b": "cut of', "json"), ('See [1]: {"a": 1,}', "json"),
    ('Sure: {"b": 1}', {"type": "object", "required": ["a"]}),
    ('Sure: {"a": "1"}', _object_with(a="integer")),
    ('Sure: {"a": 1.5}', _object_with(a="integer")),
    ('Sure: {"a": true}', _object_with(a="integer")), ('Sure: {"a": true}', _object_with(a="number")),
])
def test_an_answer_that_does_not_fit_stays_as_it_is(ask, caplog, text, format_spec):
    assert (ask(text, format_spec), format_lines(caplog)) == (text, NOT_FIT)
    assert not text or text not in caplog.text


def test_the_debug_line_names_the_model_and_the_reason(ask, caplog):
    ask("no JSON", "json")
    lines = [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG and "does not fit format: " in r.getMessage()]
    assert len(lines) == 1 and lines[0].startswith(f"The answer of model {MODEL} does not fit format: ")
    assert lines[0].split("format: ", 1)[1].strip() not in ("", "None")


def test_each_field_type_refuses_another_type(fu):
    wrong = {"string": 1, "number": "1", "integer": "1", "boolean": 1, "array": {}, "object": []}
    fits = [name for name, value in wrong.items()
            if fu.validate_format_response(json.dumps({"a": value}), _object_with(a=name))[0]]
    assert fits == []


def test_the_json_search_leaves_out_the_thinking(sm):
    manager = ScriptedManager(['<think>\nTry {"b": 1}\n</think>\n\n', 'Sure: {"a": 1}'], "finished")
    message = json.loads(chat(sm, manager, False, enable_thinking=True, format_spec="json")[0].get_data())["message"]
    assert (message["content"], message["thinking"]) == ('{"a": 1}', 'Try {"b": 1}\n')


def test_an_answer_with_a_tool_call_is_not_searched(sm, caplog):
    manager = ScriptedManager([JSON_CALL], "finished")
    message = json.loads(chat(sm, manager, False, tools=WEATHER_TOOLS, format_spec="json")[0].get_data())["message"]
    assert (message["content"], format_lines(caplog)) == ("", [])
    assert without_id_and_index(message["tool_calls"]) == PARIS_CALL


@pytest.mark.parametrize("before, part, after, format_spec", [
    ("See [1]: ", '{"a": 1}', "", "json"),
    ("Here: ", LIST, " Done.", "json"),
    ("Here: ", NESTED, "\nIt's 5\" wide.", NESTED_SCHEMA),
    ('It\'s 5" wide: ', '{"a": 1}', "", "json"),
    ("```json\n\n ", NESTED, " \n```", "json"),
    ("Text\n```\n", LIST, "\n```\nand {\"a\": 1}", "json"),
    ("Sure: ", '{"name": "A", "age": 3}', "", _object_with(name="string")),
    ("Sure: ", "{}", "", OBJECT),
    ("Sure: ", '{"a": true}', "", _object_with(a="boolean")),
    ("Sure: ", '{"a": 2}', "", _object_with(a="number")), ("Sure: ", '{"a": 1.5}', "", _object_with(a="number")),
])
def test_text_around_the_json_is_removed(ask, caplog, before, part, after, format_spec):
    text = before + part + after
    assert (ask(text, format_spec), format_lines(caplog)) == (part, cut(part, text))


@pytest.mark.parametrize("format_spec", ["json", NESTED_SCHEMA], ids=["json", "schema"])
@pytest.mark.parametrize("endpoint", ["chat", "generate"])
def test_a_stream_sends_the_text_of_the_model_without_a_check(monkeypatch, tmp_path, caplog, endpoint, format_spec):
    caplog.set_level(logging.INFO)
    name, path, _ = ROUTES[endpoint]
    server, _ = _route(monkeypatch, tmp_path, ScriptedManager(["Sure: ", NESTED, " Done."], "finished"))
    checked = []
    handler = sys.modules["rkllama.api.server_utils"].ChatEndpointHandler
    monkeypatch.setitem(handler.handle_streaming.__func__.__globals__, "validate_format_response",
                        lambda *args: checked.append(args) or (False, None, "", None))

    def stream(**fields):
        monkeypatch.setattr(server, "request", FakeRequest(path, {**_request(endpoint, True), **fields}))
        return _answer(getattr(server, name)())[:3]

    assert stream(format=format_spec) == stream()
    assert (checked, format_lines(caplog)) == ([], [])


@pytest.mark.parametrize("text, found", [
    ('```json{"a": 1}```', '{"a": 1}'),
    ('```python\nx = 1\n``` then ```json\n{"a": 1}\n```', '{"a": 1}'),
    ('```json\n{"code": "```x```"}\n```', '{"code": "```x```"}'),
    ('```json\n{"a": 1}', '{"a": 1}'),
    ('```json\n[1]\n``` {"a": 1}', '[1]'),
    ('{"a": 1} ```[1]', '{"a": 1}'),
    ('{"code": "```[1]```"}', '{"code": "```[1]```"}'),
    ('{"a": "}", } then {"b": "\\"}{"}', '{"b": "\\"}{"}'),
    ('```null``` {"a": 1}', '{"a": 1}'),
    ('[x] [1] and [2]', '[1]'),
    ('See [1]: [{"a": 1,}] or [x]', None),
    ('"[1]"', '"[1]"'),
    ('See [1]: [2, 3', None),
    ('{"a": [1, 2}, "n": {"c": 1}}', None),
    ('{"a": 1], "n": {"c": 1}}', None),
    ("[" * 100000 + "]" * 100000, None),
])
def test_the_search_for_json(fu, text, found):
    assert fu.extract_json(text) == ((found, json.loads(found)) if found else (None, None))


def test_an_integer_with_too_many_digits_for_python_does_not_fail(ask):
    text = '{"a": ' + "9" * 5000 + "}"
    assert ask(text, "json") == text


# The smaller size comes first, so that a search with cubic time fails after some seconds
@pytest.mark.parametrize("start, repeated", [("```json", "\n"), ("", "["), ("", "[x]"), ('{"', '\\"'), ("", "``` ")],
                         ids=["open-code-block", "open-brackets", "broken-lists", "escaped-quotes", "fences"])
def test_the_search_time_grows_in_line_with_the_text(fu, start, repeated):
    for count in (2000, 20000):
        begin = time.process_time()
        assert fu.extract_json(start + repeated * count) == (None, None)
        elapsed = time.process_time() - begin
        assert elapsed < 1, f"{count} times {repeated!r} took {elapsed:.2f} s CPU"
