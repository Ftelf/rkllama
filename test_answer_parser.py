"""The parser qwen3.5, its other names and its selection. The expected values come from Ollama v0.40.26: the
tests qwen35_test.go, qwen3coder_test.go and qwen4_test.go in model/parsers, those of create/metadata.go, or a run
of qwen35.go and qwen3coder.go. These are different in Ollama: it reads 1_000 as 1000, 0x1p4
as 16 and a large whole number in an array as a float64."""
import json
import logging
import re
import sys
from pathlib import Path

import pytest

from test_gguf_proxy_busy import FakeManager as ServerManager, _load_server
from test_show_from_model_folder import _show
from test_tokenizer_code import MODEL as SAVED_MODEL, env, warnings, write_files  # noqa: F401  (fixture)
from test_tool_calls import JSON_TEMPLATE, FakeManager, FakePipe, _server_utils, answer_of, route_answer

MODEL = "qwen-test"
QWEN35 = {"architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5"}
QWEN4 = {"architectures": ["Qwen4MoeForCausalLM"]}
# Ollama v0.40.26, model/parsers/parsers.go, ParserForName, and model/parsers/inkling2.go
OLLAMA_NAMES = """ripple qwen3 qwen3-thinking qwen3.5 qwen4 ornith qwen3-coder qwen3-vl-instruct qwen3-vl-thinking
ministral passthrough harmony cogito deepseek3 olmo3 olmo3-think nemotron-3-nano nemotron-3.5-nano functiongemma
glm-4.7 flint gemma4 gemma4-no-thinking glm-ocr lfm2 lfm2-thinking lfm3 lfm3-omni lfm3-audio laguna poolside-v1
cohere glimmer inkling2 molmoweb2 nemochonk deepseek-v41 glm-5.3""".split()


def tool(name, **types):
    return {"type": "function", "function": {"name": name, "parameters": {
        "type": "object", "properties": {key: {"type": kind} for key, kind in types.items()}}}}


TOOLS = [tool("w", city="string", days="integer")]
CALL = "<tool_call>\n<function=w>\n<parameter=city>\nBrno\n</parameter>\n</function>\n</tool_call>"
BRNO = ("w", {"city": "Brno"})
JSON_CALL = '<tool_call>\n{"name": "w", "arguments": {"city": "Brno"}}\n</tool_call>'


@pytest.fixture
def sm(monkeypatch, tmp_path):
    module = _server_utils(monkeypatch, [])
    monkeypatch.setattr(module.rkllama.config, "get_path", lambda key: str(tmp_path))
    return module


@pytest.fixture
def parsers(sm):
    return sys.modules["rkllama.api.parsers"]


def write_model(folder, modelfile=None, config=None):
    (folder / "tokenizer").mkdir(parents=True, exist_ok=True)
    if modelfile is not None:
        (folder / "Modelfile").write_text(modelfile)
    if config is not None:
        (folder / "tokenizer" / "config.json").write_text(config if isinstance(config, str) else json.dumps(config))


def pairs(calls):
    return [(call["function"]["name"], call["function"]["arguments"]) for call in calls]


@pytest.mark.parametrize("thinking, pieces, expected", [
    (True, ["Need it" + CALL], [("", "Need it", [BRNO])]),
    (True, ["Need it<tool_c", CALL[len("<tool_c"):]], [("", "Need it", []), ("", "", [BRNO])]),
    (True, ["Need it<tool_c", "</thi", "nk>"], [("", "Need it", []), ("", "<tool_c", []), ("", "", [])]),
    (True, ["Need it \n", "</think>\n\n", "Yes", " \n" + CALL + "\n ", "Done. ", "Bye"],
     [("", "Need it", []), ("", "", []), ("Yes", "", []), ("", "", [BRNO]), ("Done.", "", []), (" Bye", "", [])]),
    (True, [" <thi", "nk>\n", " a</think>b"], [("", "", []), ("", "", []), ("b", "a", [])]),
    (True, [" \na <think>b"], [("", " \na <think>b", [])]),
    (True, ["use <tool_call> now</think>Hello"], [("Hello", "use <tool_call> now", [])]),
    (True, ["a<tool_call>b<t", "x"], [("", "a<tool_call>b", []), ("", "<tx", [])]),
    (True, ["a<tool_call>b</", "x"], [("", "a<tool_call>b", []), ("", "</x", [])]),
    (True, ["a<tool_call>\x0b<function=w></function></tool_call>"], [("", "a", [("w", {})])]),
    (True, ["a" + CALL, "b</think>c"], [("", "a", [BRNO]), ("b</think>c", "", [])]),
    (True, ["a" + CALL + "b</think>c"], [("c", "a" + CALL + "b", [])]),
    (False, ["<think>a</think>b"], [("<think>a</think>b", "", [])]),
    (False, ["a <", "b>\u3000", "c\u3000<tool_call", ">x"], [("a", "", []), (" <b>", "", []), ("\u3000c", "", []), ("", "", [])]),
    (False, ["a" + CALL + "b" + CALL + "c"], [("abc", "", [BRNO, BRNO])]),
])
def test_an_answer_gives_the_pieces_of_ollama(parsers, thinking, pieces, expected):
    parser = parsers.Qwen35Parser(TOOLS, thinking)
    answer = [parser.add(piece) for piece in pieces]
    assert [(content, thought, pairs(calls)) for content, thought, calls in answer] == expected


@pytest.mark.parametrize("types, text, expected", [
    ([], "\n\n a \n\n", "\n a \n"), ([], "7", "7"), ([], "NULL", None), (["string"], "a\r\nb", "a\nb"),
    (["string"], "7", "7"), (["integer"], "007", 7), (["integer"], "+5", 5), (["integer"], "2147483648", 2147483648),
    (["integer"], "99999999999999999999", "99999999999999999999"), (["integer"], "3.5", "3.5"), (["integer"], "1_0", "1_0"),
    (["number"], "100.0", 100), (["number"], "9007199254740993", 9007199254740993), (["number"], "9007199254740993.0", 9007199254740992),
    (["number"], "9223372036854775807", 2**63 - 1), (["number"], "-9223372036854775808", -2**63), (["number"], "9223372036854775808", 2**63),
    (["number"], "1e30", int(1e30)), (["number"], "12345678901234567890", 12345678901234567168), (["string", "number"], "-9007199254740993", -9007199254740993),
    (["integer"], "9223372036854775807", 2**63 - 1), (["integer"], "-9223372036854775808", -2**63), (["integer"], "9223372036854775808", "9223372036854775808"),
    (["integer"], "0" * 5000 + "7", 7), (["number"], "0" * 40 + "9007199254740993", 9007199254740993), (["integer", "number"], "3.5", 3.5),
    (["number"], "1.5e-3", 0.0015), (["number"], "3.14.1", "3.14.1"), (["number"], "1e400", "1e400"), (["number"], "1_000", "1_000"), (["number"], "0x1p4", "0x1p4"),
    (["boolean"], "True", True), (["boolean"], "yes", False), (["boolean", "string"], "yes", "yes"),
    (["array"], '["a", 1, null]', ["a", 1, None]), (["array"], "[1, 2", "[1, 2"), (["array"], '{"a": 1}', '{"a": 1}'),
    (["array"], "[1e400]", "[1e400]"), (["array"], "[12345678901234567890]", [12345678901234567890]), (["array"], "[NaN]", "[NaN]"), (["object"], '{"a": {"b": 1}}', {"a": {"b": 1}}),
    (["string", "number"], "42.5", 42.5), (["null", "integer"], "5", 5), (["string"], "a </function> b", "a </function> b"),
    (["string"], "", ""), (["array"], "[" * 100_000, "[" * 100_000), (["string"], "a && <b> <b=3>", 'a && <b> <b name="3">'), (["string"], "a<parameter=x>b</parameter>c", "ac"),
])
def test_a_value_has_the_type_of_ollama(parsers, types, text, expected):
    for schema in ({"type": types}, {"anyOf": [{"type": kind} for kind in types]}):
        tools = [{"function": {"name": "w", "parameters": {"properties": {"p": schema}}}}]
        _, _, calls = parsers.Qwen35Parser(tools).add(
            f"<tool_call><function=w><parameter=p>{text}</parameter></function></tool_call>")
        assert pairs(calls) == [("w", {"p": expected})]
        assert type(calls[0]["function"]["arguments"]["p"]) is type(expected)


def test_the_last_value_of_a_repeated_parameter_counts(parsers):
    _, _, calls = parsers.Qwen35Parser().add("<tool_call><function=w><parameter=a>1</parameter><parameter=a>2</parameter>"
                                             "</function></tool_call>")
    assert pairs(calls) == [("w", {"a": "2"})]


@pytest.mark.parametrize("name, expected", [
    ("a b", "a b"), ('"a" & <\'b\'', '"a" & <\'b\''), ("a\n\tb", "a\n\tb"), ("a\x01b", "a\ufffdb"), ("a&amp;b", "a&amp;b")])
def test_a_name_keeps_its_characters(parsers, name, expected):
    _, _, calls = parsers.Qwen35Parser().add(f"<tool_call>x<function={name}><parameter={name}>1</parameter></function>"
                                             f"</function></tool_call>")
    assert pairs(calls) == [(expected, {expected: "1"})]


def test_a_tag_can_have_the_xml_form(parsers):
    _, _, calls = parsers.Qwen35Parser().add('<tool_call><function name="w"><parameter\nname="a&amp;\nb">1</parameter>'
                                             '</function></tool_call>')
    assert pairs(calls) == [("w", {"a&\nb": "1"})]


@pytest.mark.parametrize("text, error", [
    ('{"name": "w"}', "EOF"), ("", "EOF"), ("<parameter=a>1</parameter>", "expected element type <function> but have <parameter>"),
    ("<function=w>", None), ("</function>", None), ("<function=w><parameter=a>1</function>", None),
    ("<function=w>\x01</function>", None), ('<function name="a&b"></function>', None)])
def test_a_closed_call_that_cannot_be_parsed_is_an_error(parsers, text, error):
    with pytest.raises(parsers.ParserError) as raised:
        parsers.Qwen35Parser(TOOLS).add(f"<tool_call>{text}</tool_call>")
    assert str(raised.value) == error or error is None and str(raised.value).startswith("XML syntax error: ")


@pytest.mark.parametrize("tools", [None, []], ids=["no-tools", "empty-tools"])
@pytest.mark.parametrize("thinking, pieces, expected", [
    (False, ['Hi \n<tool_call>\n{"name": "w"}\n</tool_call>\n\nBye'],
     [('Hi \n<tool_call>\n{"name": "w"}\n</tool_call>\n\nBye', "", [])]),
    (False, ["Hi", " \n", "<tool_", "call>", '\n{"name": "w"}\n</tool_', "call>", "\n\n", "Bye"],
     [("Hi", "", []), ("", "", []), ("", "", []), ("", "", []), ("", "", []), (' \n<tool_call>\n{"name": "w"}\n</tool_call>', "", []), ("", "", []), ("\n\nBye", "", [])]),
    (False, ['a\u3000<tool_call>{"name": "w"}</tool_call> <tool_call></tool_call>\u0085b'],
     [('a\u3000<tool_call>{"name": "w"}</tool_call> <tool_call></tool_call>\u0085b', "", [])]),
    (False, ['a <tool_call><function=w></function></tool_call> <tool_call>{"name": "w"}</tool_call>\n<tool_call><function=x></function></tool_call> b'],
     [('a<tool_call>{"name": "w"}</tool_call>\nb', "", [(0, "w", {}), (1, "x", {})])]),
    (False, ['a <tool_call>{"name": "w"}</tool_call> ', " "],
     [('a <tool_call>{"name": "w"}</tool_call> ', "", []), ("", "", [])]),
    (False, ['a <tool_call>{"name": "w"}</tool_call>', " "],
     [('a <tool_call>{"name": "w"}</tool_call>', "", []), ("", "", [])]),
    (False, ["a \n<tool_call><function=w><parameter=p>1</function></tool_call>\nb"],
     [("a \n<tool_call><function=w><parameter=p>1</function></tool_call>\nb", "", [])]),
    (False, ['a <tool_call>{"name": "w"}</tool_call>\n<tool_call>{"name": "w"}'],
     [('a <tool_call>{"name": "w"}</tool_call>\n', "", [])]),
    (True, ['Need it\n<tool_call>\n{"name": "w"}\n</tool_call>\nb'],
     [('<tool_call>{"name": "w"}\n</tool_call>\nb', "Need it", [])]),
    (True, ['Need it</think>\n\n<tool_call>{"name": "w"}</tool_call> b'],
     [('<tool_call>{"name": "w"}</tool_call> b', "Need it", [])]),
    (True, ['Need it <tool_call>{"name": "w"}</tool_call> x</think>b'],
     [("b", 'Need it <tool_call>{"name": "w"}</tool_call> x', [])]),
])
def test_without_tools_a_closed_call_that_cannot_be_parsed_is_content(parsers, tools, thinking, pieces, expected):
    parser = parsers.Qwen35Parser(tools, thinking)
    answer = [parser.add(piece) for piece in pieces]
    assert [(content, thought, [(call["function"]["index"], *pairs([call])[0]) for call in calls])
            for content, thought, calls in answer] == expected


@pytest.mark.parametrize("identifiers, name", [
    (["Qwen3_5ForCausalLM", "qwen3"], "qwen3.5"), (["Qwen3NextForCausalLM"], "qwen3.5"), (["qwen4_exp"], "qwen3.5"),
    (["Qwen4MoeForConditionalGeneration"], "qwen4"), (["Qwen3ForCausalLM", "qwen3_5"], "qwen3"),
    (["RicursiveForCausalLM"], "ripple"), (["ricursive"], "ripple"), (["Lfm3ForCausalLM"], "lfm3"),
    (["Lfm3OmniForConditionalGeneration"], "lfm3-omni"), (["lfm3_audio"], "lfm3-audio"), (["muse_glimmer"], "glimmer"),
    (["Cohere2MoeForCausalLM"], "cohere"), (["Glm4MoeLiteForCausalLM"], "glm-4.7"), (["DeepseekV3ForCausalLM"], "deepseek3"),
    (["Gemma4ForConditionalGeneration"], "gemma4"), (["NemotronHForCausalLM"], "nemotron-3-nano"),
    (["LagunaForCausalLM"], "laguna"), (["FlintForCausalLM"], "flint"), (["LlamaForCausalLM", "llama"], ""),
    (["GlmMoeDsaForCausalLM", "qwen3_5"], "glm-5.3"), (["glm_moe_dsa"], "glm-5.3"), (["glm_moe_dsa_text"], ""),
    (["Glm5NextForConditionalGeneration"], "glm-5.3"), (["glm5_next"], "glm-5.3"), (["Glm5NextForCausalLM"], ""),
    (["DeepseekV41ForCausalLM"], "deepseek-v41"), (["deepseek_v41"], "deepseek-v41"),
    (["DeepseekV41ForConditionalGeneration"], "deepseek3"), (["deepseek_v41_text"], "deepseek3"),
    (["NemoChonkForCausalLM"], "nemochonk"), (["nemochonk"], "nemochonk"), (["nemochonk_text"], ""),
    (["Qwen2ForCausalLM", "qwen2"], ""), ([], "")])
def test_the_name_for_a_config_is_that_of_ollama(parsers, identifiers, name):
    assert parsers.parser_name_for_config({"architectures": identifiers, "model_type": "gemma4"}) == (name or "gemma4")
    if identifiers:
        assert parsers.parser_name_for_config({"model_type": identifiers[0]}) == name
        assert parsers.parser_name_for_config({"architectures": None, "llm_config": {"model_type": identifiers[0]}}) == name


@pytest.mark.parametrize("modelfile, config, selected, level, logged", [
    ("PARSER=qwen3.5", None, True, "INFO", "answer parser qwen3.5"),
    ("PARSER=ornith", None, True, "INFO", "answer parser ornith"),
    ("PARSER=", QWEN35, True, "INFO", "answer parser qwen3.5"),
    ("", QWEN4, True, "INFO", "answer parser qwen4"),
    ("PARSER=none", QWEN35, False, "WARNING", "'none'"),
    ("", {"architectures": ["Qwen3ForCausalLM"]}, False, "INFO", "answer parser generic"),
    ("", None, False, "INFO", "tokenizer/config.json is missing"),
    ("", "{broken", False, "WARNING", "tokenizer/config.json cannot be read"),
    (None, QWEN35, True, "INFO", "answer parser qwen3.5"),
], ids=["declared", "ornith", "empty", "qwen4", "unknown", "other-family", "no-config", "broken-config", "no-modelfile"])
def test_the_selection_and_its_log_line(parsers, tmp_path, caplog, modelfile, config, selected, level, logged):
    write_model(tmp_path / MODEL, modelfile, config)
    with caplog.at_level(logging.INFO):
        parsers.log_parser_selection(MODEL)
    [record] = caplog.records
    assert record.levelname == level and MODEL in record.getMessage() and logged in record.getMessage()
    assert isinstance(parsers.new_answer_parser(MODEL, TOOLS, True), parsers.Qwen35Parser if selected else type(None))
    assert len(caplog.records) == 1


def test_the_reference_answer_of_qwen4_at_every_split(parsers, tmp_path):
    write_model(tmp_path / MODEL, "PARSER=qwen4")
    tools = [tool("get_weather", city="string"), tool("set_uv_threshold", index="integer")]
    answer = ("Need weather and UV for Montréal.</think>I'll check both."
              "<tool_call>\n<function=get_weather>\n<parameter=city>\nMontréal\n</parameter>\n</function>\n</tool_call>"
              "<tool_call>\n<function=set_uv_threshold>\n<parameter=index>\n5\n</parameter>\n</function>\n</tool_call>")
    for pieces in [list(answer), *([answer[:split], answer[split:]] for split in range(len(answer) + 1))]:
        parser = parsers.new_answer_parser(MODEL, tools, True)
        content, thinking, calls = zip(*map(parser.add, pieces))
        assert ("".join(content), "".join(thinking)) == ("I'll check both.", "Need weather and UV for Montréal.")
        assert pairs(sum(calls, [])) == [("get_weather", {"city": "Montréal"}), ("set_uv_threshold", {"index": 5})]


def test_each_parser_name_of_ollama_is_present_or_documented_as_missing(parsers):
    text = Path(__file__).with_name("documentation").joinpath("api", "ollama-compatibility.md").read_text(encoding="utf-8")
    section = text.partition("**Parsers that rkllama does not have**")[2].partition("\n## ")[0]
    missing = [name for line in section.splitlines() if line.startswith("| `")
               for name in re.findall("`(.+?)`", line.split("|")[1])]
    assert sorted([*parsers.PARSERS, *missing]) == sorted(OLLAMA_NAMES)
    assert f"has {len(OLLAMA_NAMES)} parser names" in section


class Pipe(FakePipe):
    aborted = False

    def poll(self, timeout=None):
        return self.messages[0] != TIMEOUT

    def request_abort(self):
        assert not self.closed
        self.aborted = True


TIMEOUT = "no message in time"


class Run:
    """One request for a model with the parser qwen3.5, or without a parser."""
    def __init__(self, sm, folder, pieces, endpoint="chat", stream=False, openai=False, tools=TOOLS, thinking=True,
                 parser="qwen3.5", read=True, **kwargs):
        write_model(folder / MODEL, f"PARSER={parser}")
        self.pipe = Pipe(pieces)
        manager = FakeManager([])
        manager.inference = lambda *args, **more: self.pipe
        sys.modules["rkllama.api.variables"].worker_manager_rkllm = manager
        if endpoint == "chat":
            handler, prompt, more = sm.ChatEndpointHandler, [{"role": "user", "content": "q"}], {"tools": tools}
        else:
            handler, prompt, more = sm.GenerateEndpointHandler, "q", {}
        result = answer_of(sm, lambda: route_answer(handler.handle_request(
            MODEL, prompt, stream=stream, enable_thinking=thinking, **more, **kwargs), openai, stream,
            is_chat=endpoint == "chat"), openai)
        self.status, self.lines, self.stream = 200, [], None
        if isinstance(result, tuple):
            response, self.status = result
            self.headers = response.headers
            self.body = json.loads(response.get_data())
        elif read:
            text = [line.removeprefix("data: ").strip() for line in result.response]
            self.lines = [line if line == "[DONE]" else json.loads(line) for line in text]
        else:
            self.stream = result.response


THINK_THEN_CALL = ["Need", " it", "\n<tool", "_call>", CALL[len("<tool_call>"):-3], "ll>"]
LATE_CALL = ["Need it</think>"] + ["x"] * 150 + [" ", CALL + "\n", "end"]


def test_a_level_turns_the_thinking_on(sm, tmp_path):
    assert Run(sm, tmp_path, ["Need it</think>a"], thinking="low").body["message"] == {
        "role": "assistant", "content": "a", "thinking": "Need it"}


@pytest.mark.parametrize("openai", [False, True], ids=["ollama", "openai"])
@pytest.mark.parametrize("pieces, content, thinking, count", [
    (THINK_THEN_CALL, "", "Need it", 1), (LATE_CALL, "x" * 150 + "end", "Need it", 1),
    (["</think>a", CALL + CALL, "b", CALL], "ab", "", 3)], ids=["forgotten-close", "late-call", "several"])
def test_a_chat_answer_is_the_same_with_and_without_a_stream(sm, tmp_path, openai, pieces, content, thinking, count):
    whole = Run(sm, tmp_path, pieces, openai=openai)
    streamed = Run(sm, tmp_path, pieces, openai=openai, stream=True)
    if openai:
        messages = [[whole.body["choices"][0]["message"]], [line["choices"][0]["delta"] for line in streamed.lines[:-1]]]
        assert whole.body["choices"][0]["finish_reason"] == "tool_calls"
        assert streamed.lines[-2]["choices"][0]["finish_reason"] == "tool_calls"
        reasoning = "reasoning"
    else:
        messages = [[whole.body["message"]], [line["message"] for line in streamed.lines]]
        assert whole.body["done_reason"] == streamed.lines[-1]["done_reason"] == "stop"
        reasoning = "thinking"
    for parts in messages:
        calls = [call for part in parts for call in part.get("tool_calls") or []]
        assert "".join(part.get("content") or "" for part in parts) == content
        assert "".join(part.get(reasoning) or "" for part in parts) == thinking
        assert [call["index"] if openai else call["function"]["index"] for call in calls] == list(range(count))
        assert len({call["id"] for call in calls}) == count and all(call["id"].startswith("call_") for call in calls)
        arguments = [call["function"]["arguments"] for call in calls]
        assert [json.loads(value) if openai else value for value in arguments] == [{"city": "Brno"}] * count
    # The text before a call does not wait for it
    assert len(streamed.lines) > content.count("x")


def test_calls_without_tools_in_the_request(sm, tmp_path):
    pieces = ["</think>a", CALL]
    assert "tool_calls" not in Run(sm, tmp_path, pieces, tools=None).body["message"]
    assert Run(sm, tmp_path, pieces, tools=None).body["message"]["content"] == "a"
    [_, call, _] = Run(sm, tmp_path, pieces, tools=None, stream=True).lines
    assert pairs(call["message"]["tool_calls"]) == [BRNO]


@pytest.mark.parametrize("endpoint", ["chat", "generate"])
def test_format_cuts_the_content_to_its_json(sm, tmp_path, endpoint):
    body = Run(sm, tmp_path, ["Need</think>Sure: ", '{"a": 1}', " ok"], endpoint, format_spec="json").body
    assert (body["message"]["content"] if endpoint == "chat" else body["response"]) == '{"a": 1}'
    assert (body["message"] if endpoint == "chat" else body)["thinking"] == "Need"


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("endpoint, openai, tools", [
    ("chat", False, None), ("chat", False, []), ("chat", True, None), ("chat", True, []),
    ("generate", False, None), ("generate", True, None)])
def test_without_tools_a_broken_call_is_in_the_answer(sm, tmp_path, caplog, endpoint, openai, tools, stream):
    pieces = ["Hi", " \n", "<tool_call>", "\n{secret}\n</tool_", "call>", "\n\n", "Bye"]
    with caplog.at_level(logging.DEBUG):
        run = Run(sm, tmp_path, pieces, endpoint, stream, openai, tools, thinking=False)
    texts = ["Hi", " \n<tool_call>\n{secret}\n</tool_call>", "\n\nBye"]
    lines = [line for line in run.lines if line != "[DONE]"] if stream else [run.body]
    if openai:
        choices = [line["choices"][0] for line in lines]
        found = [(choice.get("delta" if stream else "message") or choice).get("content" if endpoint == "chat" else "text")
                 for choice in choices]
        reason, usage = choices[-1]["finish_reason"], lines[-1].get("usage")
        counts = usage and (usage["prompt_tokens"], usage["completion_tokens"])
    else:
        found = [line["message"]["content"] if endpoint == "chat" else line["response"] for line in lines]
        reason, counts = lines[-1]["done_reason"], (lines[-1]["prompt_eval_count"], lines[-1]["eval_count"])
    assert run.status == 200 and [text for text in found if text] == (texts if stream else ["".join(texts)])
    # A /v1 stream has the counts only with include_usage
    assert reason == "stop" and counts == (None if openai and stream else (3, len(pieces)))
    assert run.pipe.closed and not run.pipe.aborted
    assert caplog.text.count("cannot be parsed") == 1 and "secret" not in caplog.text


class RefusingParser:
    """Raises ParserError for each call."""
    def __init__(self, tools, thinking):
        self.error = sys.modules["rkllama.api.parsers"].ParserError

    def add(self, text):
        if "<tool_call>" in text:
            raise self.error("EOF")
        return text, "", []


@pytest.mark.parametrize("endpoint, openai, parser", [
    ("chat", False, "qwen3.5"), ("chat", True, "qwen3.5"), ("generate", False, "refusing"), ("generate", True, "refusing")])
def test_a_broken_call_ends_the_run_with_an_error(sm, parsers, monkeypatch, tmp_path, endpoint, openai, parser):
    monkeypatch.setitem(parsers.PARSERS, "refusing", RefusingParser)
    error = {"error": {"message": "EOF", "type": "api_error", "param": None, "code": None} if openai else "EOF"}
    for stream, text in ((False, "a"), (True, "")):
        run = Run(sm, tmp_path, [text, JSON_CALL, "later"], endpoint, stream, openai, thinking=False, parser=parser)
        assert (run.status, run.body) == (500, error)
        assert run.pipe.aborted and run.pipe.closed
    run = Run(sm, tmp_path, ["a", JSON_CALL, "later"], endpoint, True, openai, thinking=False, parser=parser)
    assert run.status == 200 and len(run.lines) == (3 if openai else 2)
    assert run.lines[1] == error or run.lines[1]["error"]["message"] == "EOF"
    assert run.pipe.aborted and run.pipe.closed


@pytest.mark.parametrize("endpoint, openai", [("chat", False), ("chat", True), ("generate", False), ("generate", True)])
def test_a_worker_failure_keeps_its_status_before_the_first_line(sm, tmp_path, monkeypatch, endpoint, openai):
    failure = (sys.modules["rkllama.api.worker"].WORKER_TASK_ERROR, "boom")
    for ending, status, message in ((failure, 500, "boom"), (TIMEOUT, 504, sm.worker_timeout_message(MODEL, 5))):
        monkeypatch.setattr(sm.rkllama.config, "get", lambda section, key, default=None: 5)

        def run(text, parser="qwen3.5", template=JSON_TEMPLATE):
            monkeypatch.setattr(sm.EndpointHandler, "chat_template", staticmethod(lambda model_name, tools: template))
            return Run(sm, tmp_path, [text, ending], endpoint, True, openai, thinking=False, parser=parser)
        # /api/generate has no tools, so only a parser name holds a tag there
        for held in [run("<tool_call>")] + (
                [run("<tool_call>", parser="none"), run('{"name', parser="none", template="")] if endpoint == "chat" else []):
            assert held.status == status and (held.body["error"]["message"] if openai else held.body["error"]) == message
            assert held.headers.get("x-should-retry") == ("false" if ending is TIMEOUT else None)
            assert held.pipe.closed and held.pipe.aborted == (ending is TIMEOUT)
        for started in (run("a"), run("a", parser="none")):
            errors = [line["error"] for line in started.lines if "error" in line]
            assert started.status == 200 and [error["message"] if openai else error for error in errors] == [message]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("endpoint", ["chat", "generate"])
def test_the_unfinished_end_is_only_logged(sm, tmp_path, caplog, endpoint, stream):
    for end, kind, thinking in ((" <tool_call><function=secret>", "an unfinished tool call", False),
                                (" \n", "white space", False), ("<tool", "a tag", False), ("</thi", "(5 characters)", True)):
        caplog.clear()
        with caplog.at_level(logging.INFO):
            run = Run(sm, tmp_path, ["a", end], endpoint, stream, thinking=thinking)
        messages = [line["message"] if endpoint == "chat" else line for line in (run.lines if stream else [run.body])]
        key = "thinking" if thinking else "content" if endpoint == "chat" else "response"
        assert "".join(message.get(key, "") for message in messages) == "a"
        assert (run.lines[-1] if stream else run.body)["done_reason"] == "stop"
        [logged] = [record.getMessage() for record in caplog.records if "not sent" in record.getMessage()]
        assert kind in logged and MODEL in logged and "secret" not in caplog.text


@pytest.mark.parametrize("stream", [False, True])
def test_generate_removes_the_calls_and_raw_does_not(sm, tmp_path, monkeypatch, stream):
    monkeypatch.setattr(sm.EndpointHandler, "raw_prompt_tokens", staticmethod(lambda model_name, prompt: [1]))
    for raw, expected in ((False, ("ab", "Need")), (True, ("Need</think>a" + CALL + "b", ""))):
        run = Run(sm, tmp_path, ["Need", "</think>", "a", CALL, "b"], "generate", stream, thinking=not raw, raw=raw)
        lines = run.lines if stream else [run.body]
        assert ("".join(line["response"] for line in lines), "".join(line.get("thinking", "") for line in lines)) == expected
        assert not any("tool_calls" in line for line in lines)
        if stream:
            assert len(lines) == (6 if raw else 4)


@pytest.mark.parametrize("stream", [False, True])
def test_an_unknown_parser_keeps_the_generic_code(sm, tmp_path, stream):
    run = Run(sm, tmp_path, [JSON_CALL], stream=stream, thinking=False, parser="none")
    message = (run.lines[0] if stream else run.body)["message"]
    assert pairs(message["tool_calls"]) == [BRNO]


def test_a_started_stream_closes_the_inner_one(sm):
    closed = []

    def lines():
        try:
            yield "a"
            yield "b"
        finally:
            closed.append(True)

    inner = lines()  # The reference keeps the garbage collector away
    stream = sm.started(inner)
    assert next(stream) == "a"
    stream.close()
    assert closed


@pytest.mark.parametrize("read_lines", [0, 1])
def test_a_client_that_leaves_ends_the_run(sm, tmp_path, read_lines):
    run = Run(sm, tmp_path, ["</think>a", "b", "c"], stream=True, read=False)
    lines = iter(run.stream)
    for _ in range(read_lines):
        next(lines)
    lines.close()
    del lines, run.stream
    assert run.pipe.aborted and run.pipe.closed


def test_a_call_without_a_closed_thinking_is_logged_once(sm, tmp_path, caplog):
    with caplog.at_level(logging.DEBUG):
        Run(sm, tmp_path, ["secret", CALL, CALL])
        Run(sm, tmp_path, ["secret</think>", CALL])
        Run(sm, tmp_path, ["secret <tool_call> is a tag"])
    assert sum("tool call without </think>" in record.getMessage() for record in caplog.records) == 1
    assert "secret" not in caplog.text


@pytest.mark.parametrize("modelfile, config, model_file, expected", [
    ("PARSER=qwen3.5", None, "a.rkllm", "qwen3.5"), ("PARSER=none", QWEN35, "a.rkllm", "none"),
    ("PARSER=", QWEN35, "a.rkllm", "qwen3.5"), ("", QWEN4, "a.rkllm", "qwen4"),
    ("", {"model_type": "qwen3"}, "a.rkllm", None), ("", QWEN35, "a.gguf", None)])
def test_show_has_the_parser(parsers, monkeypatch, tmp_path, modelfile, config, model_file, expected):
    server = _load_server(monkeypatch, tmp_path, ServerManager())
    monkeypatch.setattr(server, "derived_parser_name", parsers.derived_parser_name)
    monkeypatch.setattr(server, "extract_model_details", lambda path: {})
    monkeypatch.setattr(server, "modelfile_context_length", lambda model_name, models_dir: 2048)
    files = {model_file: "", "Modelfile": modelfile}
    if config:
        files["tokenizer/config.json"] = json.dumps(config)
    assert _show(server, monkeypatch, tmp_path, files).get("parser") == expected


def test_a_downloaded_tokenizer_has_the_config_of_the_model(env, monkeypatch, caplog):  # noqa: F811
    caplog.set_level(logging.INFO)
    write_files(env.repo, tokenizer={}, tokenizer_config={"tokenizer_class": "LlamaTokenizer"}, config=QWEN35)
    find = env.sm.cached_file

    def failed_download(source, name, **kwargs):
        if name == "config.json":
            raise OSError("no connection")
        return find(source, name, **kwargs)

    def disk_full(source, target):
        raise OSError("No space left on device")

    for module, name, fail, reason in ((env.sm, "cached_file", failed_download, "no connection"),
                                       (env.sm.shutil, "copyfile", disk_full, "No space left on device")):
        caplog.clear()
        with monkeypatch.context() as m:
            m.setattr(module, name, fail)
            env.load()
        assert sorted(path.name for path in env.folder.iterdir()) == ["tokenizer.json", "tokenizer_config.json"]
        [warning] = warnings(caplog)
        assert SAVED_MODEL in warning and reason in warning
        caplog.clear()
        env.load()
        assert "tokenizer/config.json is missing" in caplog.text
        env.sm.shutil.rmtree(env.folder)

    env.load()
    assert json.loads((env.folder / "config.json").read_text()) == QWEN35
    assert "answer parser qwen3.5" in caplog.text

    env.sm.shutil.rmtree(env.folder)
    (env.repo / "config.json").unlink()
    caplog.clear()
    env.load()
    assert "no config.json to save" in caplog.text and env.folder.is_dir()
