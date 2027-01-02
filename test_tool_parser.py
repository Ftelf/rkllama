"""The tool parser for a model without a parser name. The vectors of ToolParser are most of those in Ollama v0.40.26,
tools/tools_test.go (TestParser, TestDone, TestContent, TestFindTag, TestFindArguments). Those with the tag "[" are
left out, because rkllama never selects it. The other expected values come from a run of tools/tools.go,
except where rkllama differs from Ollama on purpose."""
import json
import logging
import sys
import time

import pytest

from test_tool_calls import (JSON_CALL, JSON_TEMPLATE, PARIS_CALL, THINK_PROMPT, WEATHER_TOOLS, XML_CALL, XML_TEMPLATE,
                             _chat, _server_utils, answer_of, without_id_and_index)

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


def test_white_space_before_a_brace_is_allowed(parsers):
    parser = parsers.ToolParser(WEATHER_TOOLS, "{")
    assert parse(parser, ["\n ", " {"]) == ("\n  ", []) and parser.state == "calls"
    assert parse(parser, [PARIS[1:]]) == ("", [("get_weather", {"city": "Paris"})])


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


@pytest.mark.parametrize("depth", [900, 5_000])
def test_a_deeply_nested_object_is_a_call_or_text_but_no_error(monkeypatch, depth):
    nested = '{"a":' * depth + "1" + "}" * depth
    for answer in (f"get_weather {nested}", PARIS.replace('{"city": "Paris"}', nested)):
        for openai in (False, True):
            (_, _, calls, _), _ = answers(monkeypatch, [f"{TAG}{answer}</tool_call>"], openai=openai)
            # The JSON decoder of Python before 3.12 refuses the deeper object
            assert [name for name, _ in calls] in (["get_weather"], [])


# The lines of the chat templates that tell the model the form of a call
QWEN25 = ('{{- "\\n</tools>\\n\\nFor each function call, return a json object with function name and arguments within '
          '<tool_call></tool_call> XML tags:\\n<tool_call>\\n{\\"name\\": <function-name>, \\"arguments\\": '
          '<args-json-object>}\\n</tool_call><|im_end|>\\n" }}')
LLAMA32 = ("{{- 'Respond in the format {\"name\": function name, \"parameters\": dictionary of argument name and its "
           "value}.' }}")
GRANITE42 = ("{{- '\\n\\nIf you choose to call a function ONLY reply in the following format with NO suffix:\\n\\n"
             "<tool_call>\\n<function=example_function_name>\\n<parameter=example_parameter_1>\\nvalue_1\\n</parameter>\\n"
             "</function>\\n</tool_call>' }}")


@pytest.mark.parametrize("template, tag", [(QWEN25, TAG), (LLAMA32, "{"), (GRANITE42, None), ("{{ messages }}", "{")],
                         ids=["qwen2.5", "llama3.2", "granite4.2", "no-tools"])
def test_the_chat_template_selects_the_form_of_a_call(parsers, template, tag):
    parser = parsers.GenericParser(WEATHER_TOOLS, template, None).call_parser
    assert type(parser) is (parsers.ToolParser if tag else parsers.Qwen3CoderParser)
    assert getattr(parser, "tag", None) == tag
    assert parsers.GenericParser(None, template, None).call_parser is None


def test_the_template_is_the_one_that_the_prompt_was_made_with(monkeypatch):
    class Tokenizer:
        def get_chat_template(self, tools=None):
            return LLAMA32 if tools == WEATHER_TOOLS else QWEN25

    server_utils = _server_utils(monkeypatch, [])
    monkeypatch.undo()
    monkeypatch.setattr(server_utils, "new_answer_parser", lambda *args: None)
    monkeypatch.setattr(server_utils.EndpointHandler, "get_tokenizer", staticmethod(lambda model_name: Tokenizer()))
    parser = server_utils.ChatEndpointHandler.answer_parser("m", WEATHER_TOOLS, False, "prompt")
    assert parser.call_parser.tag == "{"


def answers(monkeypatch, pieces, template=JSON_TEMPLATE, openai=False, thinking=False):
    """(content, thinking, calls, reason) of the answer, the same with and without a stream, and the chunks."""
    kwargs = dict(tools=WEATHER_TOOLS, openai=openai, enable_thinking=thinking, template=template,
                  prompt_text=THINK_PROMPT if thinking else "prompt")
    body = _chat(monkeypatch, pieces, **kwargs)
    chunks = _chat(monkeypatch, pieces, stream=True, **kwargs)

    def result(messages, reason):
        calls = [call["function"] for message in messages for call in message.get("tool_calls") or []]
        joined = ["".join(message.get(key) or "" for message in messages)
                  for key in ("content", "reasoning" if openai else "thinking")]
        return *joined, [(call["name"], call["arguments"]) for call in calls], reason

    if openai:
        choices = [chunk["choices"][0] for chunk in chunks if chunk["choices"]]
        streamed = result([choice["delta"] for choice in choices], choices[-1]["finish_reason"])
        complete = result([body["choices"][0]["message"]], body["choices"][0]["finish_reason"])
    else:
        streamed = result([chunk["message"] for chunk in chunks], chunks[-1]["done_reason"])
        complete = result([body["message"]], body["done_reason"])
    assert streamed == complete
    return complete, chunks


def split(text, size=3):
    return [text[i:i + size] for i in range(0, len(text), size)]


def paris(openai=False):
    return ("get_weather", '{"city": "Paris"}' if openai else {"city": "Paris"})


@pytest.mark.parametrize("openai", [False, True], ids=["api", "v1"])
@pytest.mark.parametrize("pieces, template, content", [
    (["Let me check. ", TAG, JSON_CALL[len(TAG):]], JSON_TEMPLATE, "Let me check. "),
    (split("Let me check. " + JSON_CALL), JSON_TEMPLATE, "Let me check. "),
    (["w "] * 150 + split(JSON_CALL + "\nDone."), JSON_TEMPLATE, "w " * 150),
    (["Let me check. " + JSON_CALL], JSON_TEMPLATE, "Let me check. "),
    (split(PARIS), LLAMA32, ""),
    ([PARIS + " Done."], LLAMA32, ""),
    (split("I will check.\n" + XML_CALL), XML_TEMPLATE, "I will check."),
    (["w "] * 150 + split(XML_CALL), XML_TEMPLATE, ("w " * 150).strip()),
], ids=["tag-token", "tag-split", "after-100-tokens", "one-piece", "no-tag-split", "no-tag", "xml-split", "xml-after-100"])
def test_a_call_is_found_and_keeps_the_text_before_it(monkeypatch, pieces, template, content, openai):
    result, _ = answers(monkeypatch, pieces, template, openai)
    assert result == (content, "", [paris(openai)], "tool_calls" if openai else "stop")


@pytest.mark.parametrize("pieces, template, content", [
    (split(f"I {PARIS}"), LLAMA32, f"I {PARIS}"),
    (split(f"```json\n{PARIS}\n```"), LLAMA32, f"```json\n{PARIS}\n```"),
    (split(f"[{PARIS}]"), LLAMA32, f"[{PARIS}]"),
    (split('{"a": 1} b'), LLAMA32, '{"a": 1} b'),
    (split(PARIS[:-9]), LLAMA32, PARIS[:-9]),
    (split(PARIS), JSON_TEMPLATE, PARIS),
    (split("a < b, <tool or <tool_calls>"), JSON_TEMPLATE, "a < b, <tool or <tool_calls>"),
], ids=["text-first", "fence", "list", "other-object", "cut", "tag-missing", "part-of-a-tag"])
def test_an_answer_without_a_call_is_sent_unchanged(monkeypatch, caplog, pieces, template, content):
    caplog.set_level(logging.INFO, logger="rkllama.server_utils")
    assert answers(monkeypatch, pieces, template)[0] == (content, "", [], "stop")
    assert "not sent" not in caplog.text


@pytest.mark.parametrize("pieces, content", [
    (split(f"Hi {TAG}not json</tool_call> later"), "Hi "),
    (split("Hi " + JSON_CALL.replace("get_weather", "other")), "Hi "),
    (split("Hi " + JSON_CALL.replace('{"city": "Paris"}', "[1]")), "Hi "),
    (split("Hi " + JSON_CALL[:-20]), "Hi "),
], ids=["no-json", "unknown-tool", "arguments-no-object", "cut"])
def test_a_tag_without_a_usable_call_is_only_logged(monkeypatch, caplog, pieces, content):
    caplog.set_level(logging.INFO, logger="rkllama.server_utils")
    assert answers(monkeypatch, pieces)[0] == (content, "", [], "stop")
    logged = [record.getMessage() for record in caplog.records if "not sent" in record.getMessage()]
    assert len(logged) == 2 and all("a tool call that is not usable" in line for line in logged)
    assert "Paris" not in caplog.text and "json" not in caplog.text


def test_a_good_call_writes_no_line_about_unsent_text(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="rkllama.server_utils")
    for pieces, template in ((split(JSON_CALL * 2), JSON_TEMPLATE), (split(f"{TAG}[{PARIS}]</tool_call>"), JSON_TEMPLATE),
                             (split(PARIS), LLAMA32), (split(XML_CALL), XML_TEMPLATE)):
        answers(monkeypatch, pieces, template)
    assert "not sent" not in caplog.text
    answers(monkeypatch, split(JSON_CALL + " Done."))
    assert caplog.text.count("not sent") == 2


def test_an_unfinished_end_of_the_thinking_is_logged(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="rkllama.server_utils")
    for template in (JSON_TEMPLATE, XML_TEMPLATE):
        assert answers(monkeypatch, ["Hm", "</thi"], template, thinking=True)[0] == ("", "Hm", [], "stop")
    assert caplog.text.count("not sent") == 4


@pytest.mark.parametrize("first", [['"}}'], ['"}', "}"]], ids=["first-joined", "first-split"])
def test_the_braces_of_a_second_call_without_a_tag_decide_if_it_is_found_as_in_ollama(monkeypatch, first):
    start = [PARIS[:-3], *first, "; ", LYON[:-3]]
    result, _ = answers(monkeypatch, [*start, '"}', "}"], LLAMA32)
    assert result == ("}; " + LYON, "", [paris()], "stop")
    result, _ = answers(monkeypatch, [*start, '"}}'], LLAMA32)
    assert result == ("", "", [paris(), ("get_weather", {"city": "Lyon"})], "stop")


def test_only_a_possible_part_of_the_tag_is_held(monkeypatch):
    pieces = ["Let ", "me <", "b> <tool", "_call", ">", JSON_CALL[len(TAG):], "\n"]
    _, chunks = answers(monkeypatch, pieces)
    assert [chunk["message"]["content"] for chunk in chunks[:-1]] == ["Let ", "me ", "<b> ", ""]
    assert without_id_and_index(chunks[3]["message"]["tool_calls"]) == PARIS_CALL


@pytest.mark.parametrize("call, template", [(JSON_CALL, JSON_TEMPLATE), (XML_CALL, XML_TEMPLATE), (PARIS, LLAMA32)],
                         ids=["json", "xml", "no-tag"])
@pytest.mark.parametrize("size", [3, 1000])
def test_a_call_in_the_thinking_is_no_call_and_one_after_it_is(monkeypatch, call, template, size):
    thinking = f"Maybe {call} no"
    result, _ = answers(monkeypatch, split(f"{thinking}</think>\n\n{call}", size), template, thinking=True)
    assert result == ("", thinking, [paris()], "stop")
    result, _ = answers(monkeypatch, split(f"{thinking}</think>\n\nIt is sunny.", size), template, thinking=True)
    assert result == ("It is sunny.", thinking, [], "stop")


def test_a_piece_that_ends_the_thinking_and_starts_a_tag_sends_no_part_of_the_tag(monkeypatch):
    result, _ = answers(monkeypatch, ["Hm</think><tool", JSON_CALL[len("<tool"):]], thinking=True)
    assert result == ("", "Hm", [paris()], "stop")


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "stream"])
def test_a_broken_xml_call_is_an_error(monkeypatch, stream):
    server_utils = _server_utils(monkeypatch, [XML_CALL.replace("</parameter>", "")], template=XML_TEMPLATE)
    response, status = answer_of(server_utils, lambda: server_utils.ChatEndpointHandler.handle_request(
        "m", [{"role": "user", "content": "q"}], stream=stream, tools=WEATHER_TOOLS))
    assert status == 500 and "XML syntax error" in json.loads(response.get_data())["error"]
