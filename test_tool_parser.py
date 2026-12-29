"""The tool parser for a model without a parser name. The vectors of ToolParser come from Ollama v0.40.21,
tools/tools_test.go (TestParser, TestDone, TestContent, TestFindTag, TestFindArguments), without those with the
tag "[", which rkllama never selects. The other expected values come from a run of tools/tools.go,
except where rkllama differs from Ollama on purpose."""
import json
import sys
import time

import pytest

from test_tool_calls import JSON_CALL, WEATHER_TOOLS, _server_utils

TAG = "<tool_call>"
DEEPSEEK = "<|tool▁calls▁begin|>"
OLLAMA_TOOLS = [{"function": {"name": name}} for name in (
    "get_temperature", "get_conditions", "say_hello", "say_hello_world", "get_address", "add")]
PARIS = '{"name": "get_weather", "arguments": {"city": "Paris"}}'
LYON = '{"name": "get_weather", "arguments": {"city": "Lyon"}}'


@pytest.fixture
def parsers(monkeypatch):
    _server_utils(monkeypatch, [])
    return sys.modules["rkllama.api.parsers"]


def parse(parser, pieces):
    """(content before finish, calls)"""
    content, calls = "", []
    for piece in pieces:
        text, found = parser.add(piece)
        content += text
        calls += [call["function"] for call in found]
    assert [call["index"] for call in calls] == list(range(len(calls)))
    return content, [(call["name"], call["arguments"]) for call in calls]


HELLO, WORLD = ("say_hello", {}), ("say_hello_world", {})
LONDON_F = ("get_temperature", {"city": "London", "format": "fahrenheit"})
TOKYO = ("get_conditions", {"location": "Tokyo"})
LONDON_CALL = '{"name": "get_temperature", "arguments": {"city": "London", "format": "fahrenheit"}}'
TOKYO_CALL = '{"name": "get_conditions", "arguments": {"location": "Tokyo"}}'
COLLISION = [TAG, "{", '"name": "say_hello', '_world",', '"arguments": {}}']


@pytest.mark.parametrize("tag, pieces, content, calls", [
    (TAG, ["Hello, how can I help you today?"], "Hello, how can I help you today?", []),
    (TAG, [""], "", []),
    (TAG, [f"{TAG}{TOKYO_CALL}</tool_call>"], "", [TOKYO]),
    (TAG, [TAG + '{"name": "get_conditions", "arguments": {}}</tool_call>'], "", [("get_conditions", {})]),
    (TAG, [f"Let me check the weather. {TAG}{LONDON_CALL}</tool_call>"], "Let me check the weather. ", [LONDON_F]),
    (TAG, ["I'll use the say_hello tool. "], "I'll use the say_hello tool. ", []),
    ("[TOOL_CALLS] [", [f"[TOOL_CALLS] [{LONDON_CALL}, {TOKYO_CALL}][/TOOL_CALLS]"], "", [LONDON_F, TOKYO]),
    (TAG, [f"Both! {TAG}{LONDON_CALL}</tool_call>{TAG}{TOKYO_CALL}</tool_call>"], "Both! ", [LONDON_F, TOKYO]),
    (TAG, [f'{TAG}{{"name": "say_hello", "arguments": {{}}}}</tool_call>{TAG}{LONDON_CALL}'], "", [HELLO, LONDON_F]),
    (DEEPSEEK, ["<think>Wait", ", I need", " to call", " a tool</think><|too", "l▁calls▁begin", "|>",
                "<|tool▁call▁begin|>function<|tool▁sep|>get_temperature\n", "```json\n", '{"city": "Tokyo"}\n', "```",
                "<|tool▁c", "all▁end|>", "<|tool▁calls▁end|>"],
     "<think>Wait, I need to call a tool</think>", [("get_temperature", {"city": "Tokyo"})]),
    ("{", ["{", '"name": "get_temperature",', '"arguments": {', '"city": "Tokyo"', "}", "}"], "",
     [("get_temperature", {"city": "Tokyo"})]),
    ("{", ["{", '"name": "get_temperature",', '"arguments": {'], "", []),
    ("{", ["{", '"name": "search", ', '"arguments": {', '"query": "x"', "}", "}"],
     '{"name": "search", "arguments": {"query": "x"}}', []),
    ("{", ['{"name": "jeff"}', TOKYO_CALL], '{"name": "jeff"}' + TOKYO_CALL, []),
    ("{", ['{"name": "jeff"} {', TOKYO_CALL[1:]], '{"name": "jeff"} ' + TOKYO_CALL, []),
    ("{", ['for { fmt.Println("hello") }'], 'for { fmt.Println("hello") }', []),
    (TAG, COLLISION + ["}"], "", [WORLD]),
    (TAG, COLLISION + ["</tool_call>", TAG, "{", '"name": "say_hello', '",', '"arguments": {}}', "</tool_call>"], "",
     [WORLD, HELLO]),
    (TAG, [TAG + '{"name": "say_hello'], "", []),
    (TAG, [TAG + '{"name": "say_hello", "arguments": {}}</tool_call><tool_call>'
           '{"name": "say_hello_world", "arguments": {}}'], "", [HELLO, WORLD]),
    ("{", ["{", '"name": "get_address",', '"arguments": {', '"location": "London"', "}", "}"], "",
     [("get_address", {"location": "London"})]),
    (TAG, [TAG + '{"arguments": {"a": "5", "b": "10"}, "name": "add"}</tool_call>'], "", [("add", {"a": "5", "b": "10"})]),
])
def test_ollama_parser_vectors(parsers, tag, pieces, content, calls):
    assert parse(parsers.ToolParser(OLLAMA_TOOLS, tag), pieces) == (content, calls)


@pytest.mark.parametrize("text, start, found", [
    ("hello world", 11, False), (TAG, 0, True), ('    <tool_call>\n {"name": "bob"}', 4, True), ("text <tool_call>", 5, True),
    ("<tool>", 6, False), ("", 0, False), ("test<", 4, False), ("hello <tool_", 6, False),
])
def test_ollama_find_tag_vectors(parsers, text, start, found):
    parser = parsers.ToolParser(OLLAMA_TOOLS, TAG)
    assert parser.add(text) == (text[:start], [])
    assert (parser.acc, parser.state == "calls") == (text[start:], found)


@pytest.mark.parametrize("text, closed", [
    ("", False), ('{"name": "get_weather"', False), ('{"name": "get_weather"}', True), ("{}", True),
    ('{"note": "a}b"', False), ('{"note": "a}b"}', True),
])
def test_ollama_done_vectors(parsers, text, closed):
    parser = parsers.ToolParser(OLLAMA_TOOLS, "{")
    parser.acc = text
    assert parser._closed() is closed


@pytest.mark.parametrize("tag, held, index, rest", [
    ("{", "", 0, ""), (TAG, TAG + '{"name": "get_temperature"', 0, ""), ("{", '{"hello": "world"', 0, '{"hello": "world"'),
    ("{", '{"hello": "world"', 1, ""),
])
def test_ollama_content_vectors(parsers, tag, held, index, rest):
    parser = parsers.ToolParser(OLLAMA_TOOLS, tag)
    parser.acc, parser.index = held, index
    assert parser.finish() == rest


FORMAT = {"format": "fahrenheit", "location": "San Francisco, CA"}


@pytest.mark.parametrize("text, arguments", [
    ("", None), (" \n\t ", None), ('{"format": "fahrenheit"', None), ('{"format": "fahrenheit"}}', {"format": "fahrenheit"}),
    ('{format: fahrenheit, location: "San Francisco"}', None),
    (json.dumps({"name": "t", "arguments": FORMAT}), FORMAT),
    ("[tool]t[args]" + json.dumps(FORMAT) + "[end]", FORMAT),
    ("[" + json.dumps({"name": "t", "arguments": FORMAT}), FORMAT),
    (json.dumps({"function": {"name": "t", "arguments": FORMAT}}), FORMAT),
    ('t({"location": "x"})', {"location": "x"}),
    ('"arguments": {"location": "Tokyo"}}</tool_call>', {"location": "Tokyo"}),
    (json.dumps({"name": "t", "arguments": {"code": "if (x > 0) { return true; }"}}), {"code": "if (x > 0) { return true; }"}),
    (json.dumps({"name": "t", "arguments": {"p": '{"nested": {"key": "val{ue}"}'}}), {"p": '{"nested": {"key": "val{ue}"}'}),
    ('{"name": "t", "arguments": {"q": "find } in text"}} {"name": "other"}', {"q": "find } in text"}),
    (r'{"name": "t", "arguments": {"text": "Unicode: \u007B and \u007D"}}', {"text": "Unicode: { and }"}),
    ('{"name": "t", "arguments": ["item1", "{\\"nested\\": true}"]}', None),
    (r'{"name": "t", "arguments": {"dir": "C:\\Program Files\\{App}\\"}}', {"dir": "C:\\Program Files\\{App}\\"}),
    ('{"name": "t", "arguments": {"data": "some {"', None),
    (r'{"name": "t", "arguments": {"path": "C:\\\\{folder}\\\\"}}', {"path": r"C:\\{folder}" + "\\\\"}),
    ('{"name": "t", "arguments": {"key{": "value", "key}": "value2"}}', {"key{": "value", "key}": "value2"}),
    (json.dumps({"name": "t", "arguments": {"items": ["{", "}", {"key": "value"}]}}), {"items": ["{", "}", {"key": "value"}]}),
    (json.dumps({"name": "t", "arguments": json.dumps(FORMAT)}), FORMAT),
    (json.dumps({"name": "t", "parameters": json.dumps(FORMAT)}), FORMAT),
    (json.dumps({"t": FORMAT}), FORMAT), (json.dumps({"t": json.dumps(FORMAT)}), FORMAT),
])
def test_ollama_find_arguments_vectors(parsers, text, arguments):
    assert parsers._find_arguments("t", text)[0] == arguments


@pytest.mark.parametrize("answer, calls", [
    ('{"name": "get_weather", "id": 7, "arguments": {"city": "Paris"}}', [{"city": "Paris"}]),
    ('{"type": "function", "function": %s}' % PARIS, [{"city": "Paris"}]),
    ('{"function": "get_weather", "arguments": {"city": "Paris"}}', [{"function": "get_weather", "arguments": {"city": "Paris"}}]),
    (PARIS.replace("get_weather", "my_get_weather"), [{"city": "Paris"}]),
    (PARIS.replace("get_weather", "Get_Weather"), []),
    (PARIS.replace('"Paris"', "1" * 400), []),
    (PARIS.replace('"Paris"', "1e999"), []),
    (PARIS.replace('"Paris"', "NaN"), []),
    (PARIS.replace('"Paris"', "12345678901234567890"), [{"city": 12345678901234567890}]),
    ('{"name": "get_weather", "arguments": null, "parameters": {"city": "Paris"}}', [{"city": "Paris"}]),
    ('{"name": "get_weather", "arguments": {"city": "Paris"}, "parameters": {"city": "Lyon"}}', [{"city": "Paris"}]),
    ('{"name": "get_weather", "arguments": "null", "parameters": {"city": "Paris"}}', []),
    ('{"get_weather": "null"}', []),
    ('{"name": "get_weather"}', []),
    ('{"name": "get_weather", "arguments": [1]} ' + PARIS, []),
    ('{"name": "other", "arguments": {"city": "Oslo"}} ' + PARIS, [{"city": "Oslo"}]),
    ('{x} ' + PARIS, [{"city": "Paris"}]),
    ('{"calls": [%s, {"name": "x", "arguments": {}}], "more": %s}' % (PARIS, LYON), [{"city": "Paris"}]),
    (PARIS.replace("Paris", r'5\" {wide'), [{"city": '5" {wide'}]),
])
def test_what_counts_as_a_call(parsers, answer, calls):
    for tag, text in (("{", answer), (TAG, f"{TAG}\n{answer}\n</tool_call>")):
        found = parse(parsers.ToolParser(WEATHER_TOOLS, tag), [text])[1]
        assert found == [("get_weather", arguments) for arguments in calls]


def test_the_name_at_the_end_of_a_piece_waits_for_a_longer_name(parsers):
    for rest, name in (("_world</tool_call>", "say_hello_world"), ("</tool_call>", "say_hello")):
        pieces = [TAG + '{"q": 1} say_hello', rest]
        assert parse(parsers.ToolParser(OLLAMA_TOOLS, TAG), pieces) == ("", [(name, {"q": 1})])


def test_a_name_after_its_arguments_is_used_once_and_needs_no_text_after_it(parsers):
    pieces = [TAG + '{"q": 1} say_hello</tool_call>' + TAG + TOKYO_CALL]
    assert parse(parsers.ToolParser(OLLAMA_TOOLS, TAG), pieces) == ("", [("say_hello", {"q": 1}), TOKYO])
    assert parse(parsers.ToolParser(OLLAMA_TOOLS, TAG), [TAG + '{"q": 1} add']) == ("", [("add", {"q": 1})])


def test_only_a_tool_with_a_function_and_a_name_counts(parsers):
    malformed = ["get_weather", {"name": "get_weather"}, {"function": None}, {"function": {}}, {"function": {"name": 5}},
                 {"function": {"name": ""}}]
    assert parse(parsers.ToolParser(malformed, TAG), [JSON_CALL])[1] == []
    assert parse(parsers.ToolParser(malformed + WEATHER_TOOLS, TAG), [JSON_CALL])[1] == [("get_weather", {"city": "Paris"})]


def test_a_text_in_front_of_a_brace_is_sent_once(parsers):
    parser = parsers.ToolParser(WEATHER_TOOLS, "{")
    assert parse(parser, ["Use {", "x}"]) == ("Use {x}", [])
    assert (parser.finish(), parser.unsent()) == ("", "")


@pytest.mark.parametrize("answer", ['{"a":' * 20_000, '{"a":' * 20_000 + "1" + "}" * 20_000, TAG * 10_000],
                         ids=["deep-not-closed", "deep-closed", "tags"])
def test_a_large_answer_without_a_call_takes_no_time(parsers, answer):
    """The bound is CPU time, so that other load on the machine does not count."""
    parser = parsers.ToolParser(WEATHER_TOOLS, TAG)
    start = time.process_time()
    assert parse(parser, [f"{TAG}get_weather {answer}"]) == ("", [])
    assert time.process_time() - start < 1
