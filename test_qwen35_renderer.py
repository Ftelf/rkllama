"""The renderer qwen3.5, its selection and the answer after it.

test_qwen35_renderer.jsonl has one chat in each line with the prompt that Ollama v0.40.21 writes for it:
server/prompt.go, chatPrompt, for a model with the renderer qwen3.5. A small Go test in the package server read
the chats and wrote the prompts. It put the arguments of the tool calls into the messages as json.Number, so their
numbers keep the form of the client. {END} is the fixed text after the tools, which one of the prompts has in full.
The n in a mark [img-n] is the number of the image in the chat, from 0. Ollama v0.40.26 gives the images to the model
in the order of these marks (llm/llama_server.go, Completion), so the tests take the order from the prompt.
``template`` is the prompt of the same function for a model without a renderer and with the Go template
{{ range .Messages }}<{{ .Role }}>{{ .Content }}{{ end }}. test_image_marks.py compares it."""
import copy
import json
import logging
import re
import sys
from pathlib import Path

import pytest

from test_answer_parser import MODEL as PARSER_MODEL, QWEN35, QWEN4, parsers, sm, write_model
from test_chat_message_content import CALL, CHAT, GENERATE, IMAGE, V1, ask, texts
from test_create_validates_before_writing import _create
from test_empty_prompt import MODEL
from test_image_marks import GENERATED, check, check_ollama, image, message
from test_model_path_containment import MODELFILE, manager, server, tree
from test_tokenizer_code import env, write_files

CASES = [json.loads(line) for line in Path(__file__).with_suffix(".jsonl").read_text(encoding="utf-8").splitlines()]
END = re.search("\n</tools>.*?</IMPORTANT>", next(case for case in CASES if case["name"] == "tools, one turn")["prompt"],
                re.DOTALL)[0]
USER = {"role": "user", "content": "q"}
OPEN, CLOSED = "<|im_start|>assistant\n<think>\n", "<|im_start|>assistant\n<think>\n\n</think>\n\n"
V1_THINK = {True: "high", False: "none"}


def turn(role, content):
    return f"<|im_start|>{role}\n{content}<|im_end|>\n"


@pytest.fixture
def qwen(ask, tmp_path):
    write_model(tmp_path / MODEL, config=QWEN35)
    return ask


@pytest.mark.parametrize("case", CASES, ids=[case["name"] for case in CASES])
def test_the_prompt_is_that_of_ollama(qwen, case):
    check_ollama(qwen, CHAT, {key: case[key] for key in ("think", "tools", "messages")}, case["prompt"].replace("{END}", END))


def test_v1_gives_the_prompt_of_api_chat(qwen):
    messages = [{"role": "developer", "content": "s"}, {"role": "user", "content": [*texts("a"), IMAGE, *texts("b")]},
                {"role": "assistant", "content": "c", "reasoning": "t", "tool_calls": [
                    {**CALL, "function": {"name": "f", "arguments": '{"n": 2.0, "a": [1000000]}'}}]}]
    call = "<tool_call>\n<function=f>\n<parameter=n>\n2.0\n</parameter>\n<parameter=a>\n[1000000]\n</parameter>\n</function>\n</tool_call>"
    assert qwen.prompt(V1, {"messages": messages, "reasoning_effort": "high"})[0] == (
        turn("system", "s") + turn("user", "a") + turn("user", "<image>") + turn("user", "b")
        + f"<|im_start|>assistant\n<think>\nt\n</think>\n\nc\n\n{call}")


def test_the_prompt_of_generate(qwen):
    for body, prompt in (({"system": "S"}, turn("system", "S") + turn("user", "q")), ({}, turn("user", "q")),
                         ({"images": ["QUJD"]}, turn("user", "<image> q"))):
        assert qwen.prompt(GENERATE, {"prompt": "q", "think": True, **body})[0] == prompt + OPEN
    assert qwen.prompt(GENERATE, {"prompt": "q", "think": True, "raw": True})[0] == "q"


@pytest.mark.parametrize("body, _, prompt", GENERATED)
def test_an_img_of_generate_is_the_place_of_an_image(qwen, body, _, prompt):
    check_ollama(qwen, GENERATE, {**body, "think": False}, prompt)


@pytest.mark.parametrize("text, expected", [("a", " a"), ("", ""), (" a", " a"), ("\n\u3000a", "\n\u3000a"), ("\x1ca", " \x1ca"), ("\ufffda", "\ufffda")])
def test_a_space_comes_between_the_images_and_a_text(qwen, text, expected):
    message = {**USER, "content": text, "images": ["QUJD", "QUJD"]}
    assert qwen.prompt(CHAT, {"messages": [message]})[0] == turn("user", "<image><image>" + expected) + CLOSED


def test_a_space_comes_between_the_images_of_the_field_and_the_first_part(qwen):
    sent = message("user", [*texts("a [img] b"), image("C")], "AB")
    check(qwen, V1, {"messages": [sent], "reasoning_effort": "none"}, turn("user", "{B} a {A} b") + turn("user", "{C}") + CLOSED)


@pytest.mark.parametrize("message", [{"role": "developer", "content": "a"}, {"role": "assistant", "content": "t</think>a"}])
def test_an_image_in_a_text_that_is_left_out_is_a_400(qwen, message):
    assert qwen.prompt(CHAT, {"messages": [message, USER]})[0].endswith(turn("user", "q") + CLOSED)
    status, text = qwen(CHAT, {"messages": [{**message, "images": ["QUJD"]}, USER], "stream": False})
    assert status == 400 and '"<image>\\" 0 time(s) for 1 image(s)' in text


def test_each_system_message_stays_at_its_place(qwen, tmp_path, caplog):
    def prompt(path, *messages, **body):
        return qwen.prompt(path, {"messages": list(messages), **body})[0]

    def system(content, **fields):
        return {"role": "system", "content": content, **fields}

    answer = {"role": "assistant", "content": "a"}
    rest = turn("user", "q") + turn("assistant", "a") + turn("system", "B") + turn("user", "q") + CLOSED
    for path in (CHAT, V1):
        extra = {"reasoning_effort": "none"} if path == V1 else {}
        assert prompt(path, system("A"), USER, answer, system("B"), USER, **extra) == turn("system", "A") + rest
        assert prompt(path, USER, answer, system("B"), USER, **extra) == rest
        assert prompt(path, USER, answer, system("B"), **extra) == rest.replace(turn("system", "B") + turn("user", "q"), turn("system", "B"))
        assert prompt(path, system(""), **extra) == turn("system", "") + CLOSED
    assert prompt(CHAT, USER, answer, system("B"), USER, system="F") == rest
    assert prompt(CHAT, USER, system="F") == turn("system", "F") + turn("user", "q") + CLOSED
    with open(tmp_path / MODEL / "Modelfile", "a") as file:
        file.write("SYSTEM=D\n")
    assert prompt(CHAT, USER, answer, system("B"), USER) == turn("system", "D") + rest
    assert "Dropped" not in caplog.text
    check(qwen, CHAT, {"messages": [message("system", "A [img]", "C"), message("user", "q [img]", "AB")]},
          turn("system", "A [img]") + turn("user", "{B} q {A}") + CLOSED)
    assert "Dropped 1 images of a chat: the images of system messages are not read" in caplog.text


@pytest.mark.parametrize("role", ["system", "developer"])
def test_each_text_part_of_a_v1_system_message_is_a_turn(qwen, tmp_path, caplog, role):
    def prompt(*messages):
        return qwen.prompt(V1, {"messages": list(messages), "reasoning_effort": "high"})[0]

    def system(*parts):
        return {"role": role, "content": list(parts)}

    a, b, q = turn("system", "a"), turn("system", "b"), turn("user", "q")
    answer = {"role": "assistant", "content": "c"}
    with open(tmp_path / MODEL / "Modelfile", "a") as file:
        file.write("SYSTEM=D\n")
    assert prompt(system(*texts("a", "", "b")), USER) == a + turn("system", "") + b + q + OPEN
    assert prompt(USER, system(*texts("a", "b"))) == turn("system", "D") + q + a + b + OPEN
    assert prompt(system(), USER) == turn("system", "D") + q + OPEN
    assert prompt({**system(), "tool_calls": [CALL]}, USER) == turn("system", "") + q + OPEN
    assert "Dropped" not in caplog.text
    assert prompt(system(IMAGE, *texts("a"), IMAGE, *texts("b")), USER) == a + b + q + OPEN
    assert prompt(system(IMAGE), USER) == turn("system", "") + q + OPEN
    assert prompt(system(IMAGE)) == turn("system", "") + OPEN
    assert [record.getMessage()[:16] for record in caplog.records] == ["Dropped 2 images", "Dropped 1 images", "Dropped 1 images"]
    assert prompt(USER, answer, system(IMAGE)) == turn("system", "D") + q + turn("assistant", "<think>\n\n</think>\n\nc") + turn("system", "") + OPEN


def test_the_format_instruction_is_in_the_last_user_message(qwen):
    prompt, _, _ = qwen.prompt(CHAT, {"messages": [{**USER, "images": ["QUJD"]}, {"role": "assistant", "content": "{"}], "format": "json"})
    assert prompt.startswith("<|im_start|>user\n<image> q") and "JSON" in prompt and prompt.endswith("<|im_start|>assistant\n{")


def test_the_next_turn_finds_the_prompt_cache_of_this_turn(qwen):
    first = [{"role": "system", "content": "A"}, USER]
    parts = [{"role": "system", "content": texts("A", "B")}, USER]
    marks = [{"role": "system", "content": "A"}, {**USER, "content": "a [img]", "images": ["QUFB", "QkJC"]}]
    for path, first in ((CHAT, first), (CHAT, marks), (V1, parts)):
        second = [*first, {"role": "assistant", "content": "a"}, USER]
        names = [qwen.prompt(path, {"messages": messages})[1] for messages in (first, second)]
        assert [name[-4:] for name in names] == ["_002", "_004"] and names[0][:-4] == names[1][:-4]


def test_an_empty_list_of_messages_is_no_failure(qwen):
    handler = sys.modules["rkllama.api.server_utils"].ChatEndpointHandler
    assert handler.prepare_prompt(MODEL, [])[2] == turn("system", "") + CLOSED
    assert handler.renderer(MODEL)([], None, True) == ""


LAST = {"capital role": {"role": "Assistant", "content": "a"}, "text": {"content": "The answer is"}, "empty": {"content": ""}, "blank": {"content": " \n"},
        "thinking": {"content": "", "thinking": "t"}, "calls": {"content": "", "tool_calls": [CALL]},
        "open tag": {"content": "a <think>"}}


def answer(ask, path, messages, stream, think, pieces, **fields):
    """(content, thinking) of the answer"""
    ask.manager.tokens = pieces
    think = {"reasoning_effort": V1_THINK[think]} if path == V1 else {"think": think}
    status, text = ask(path, {"messages": copy.deepcopy(messages), "stream": stream, **think, **fields})
    assert status == 200, text
    lines = [json.loads(line.removeprefix("data: ")) for line in text.splitlines() if line and line != "data: [DONE]"]
    parts = [line["message"] if path == CHAT else line["choices"][0]["delta" if stream else "message"] for line in lines]
    return tuple("".join(part.get(field) or "" for part in parts) for field in ("content", "thinking" if path == CHAT else "reasoning"))


@pytest.mark.parametrize("think", [True, False], ids=["think", "no-think"])
@pytest.mark.parametrize("stream", [True, False], ids=["stream", "complete"])
@pytest.mark.parametrize("path", [CHAT, V1])
def test_a_last_assistant_message_is_continued_as_content(qwen, path, stream, think):
    for name, fields in LAST.items():
        fields = dict(fields)
        if path == V1 and "thinking" in fields:
            fields["reasoning"] = fields.pop("thinking")
        messages = [USER, {"role": "assistant", **fields}]
        assert answer(qwen, path, messages, stream, think, [" 42", " is it"]) == (" 42 is it", ""), name
    expected = ("b", "a") if think else ("a</think>b", "")
    for messages in ([USER], [USER, {"role": "assistant", "content": "c"}, {"role": "system", "content": "s"}]):
        assert answer(qwen, path, messages, stream, think, ["a", "</think>", "b"]) == expected


@pytest.mark.parametrize("think", [True, False], ids=["think", "no-think"])
@pytest.mark.parametrize("stream", [True, False], ids=["stream", "complete"])
@pytest.mark.parametrize("path", [CHAT, V1])
def test_the_rest_of_a_json_document_comes_back_whole(qwen, path, stream, think):
    format_spec = {"format": "json"} if path == CHAT else {"response_format": {"type": "json_object"}}
    for pieces in (['"a": ', '{"b": 1}}'], ['"xs": [1, 2]', ', "n": 3}']):
        messages = [USER, {"role": "assistant", "content": "{"}]
        assert answer(qwen, path, messages, stream, think, pieces, **format_spec) == ("".join(pieces), "")
    whole = ["</think>"] * think + ["Here: ", '{"a": 1}', " Done"]
    content = "".join(whole[-3:]) if stream else '{"a": 1}'
    assert answer(qwen, path, [USER], stream, think, whole, **format_spec) == (content, "")


def test_a_continued_message_is_content_without_an_answer_parser(qwen, tmp_path):
    write_model(tmp_path / MODEL, "PARSER=none")
    assert answer(qwen, CHAT, [USER, {"role": "assistant", "content": "a"}], False, True, [" 42"]) == (" 42", "")
    assert answer(qwen, CHAT, [USER], False, True, ["a", "</think>", "b"]) == ("b", "a")


QWEN38 = "{{ resolved_reasoning_effort }} {{ preserve_thinking }}"


@pytest.mark.parametrize("modelfile, config, template, name", [
    (None, QWEN35, "", "qwen3.5"),
    ("", {"architectures": ["Qwen3_5MoeForConditionalGeneration"]}, "{{ preserve_thinking }}", "qwen3.5"),
    ("", QWEN35, "{{ resolved_reasoning_effort }}", "qwen3.5"),
    ("", {"model_type": "qwen3next"}, None, "qwen3.5"),
    ("", QWEN35, QWEN38, ""),
    ("", {"architectures": ["Qwen4ExpForConditionalGeneration"]}, "", ""),
    ("", {"model_type": "qwen4_exp"}, "", ""),
    ("", QWEN4, "", ""),
    ("", {"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3_5"}, "", ""),
    ("", {"architectures": ["LlamaForCausalLM"]}, "", ""),
    ("", None, "", ""),
    ("", "{broken", "", ""),
    ("PARSER=qwen3.5", "{broken", "", "qwen3.5"),
    ("PARSER=none", QWEN35, "", "qwen3.5"),
    ("PARSER=ornith", QWEN35, "", ""),
    ("PARSER=qwen4", QWEN35, "", ""),
    ("PARSER=qwen3.5", {"architectures": ["LlamaForCausalLM"]}, "", ""),
    ("PARSER=qwen3.5", None, "", "qwen3.5"),
    ("PARSER=qwen3.5", None, QWEN38, ""),
    ("RENDERER=", QWEN35, "", "qwen3.5"),
    ("RENDERER=qwen3.5", None, "", "qwen3.5"),
    ("RENDERER=qwen3.5", QWEN4, QWEN38, "qwen3.5"),
    ('RENDERER="none"', QWEN35, "", "none"),
    ("RENDERER=none", "{broken", "", "none"),
], ids=["qwen3.5", "qwen3.6", "one-word", "qwen3next", "qwen3.8", "qwen4exp", "qwen4_exp", "qwen4", "first-match-wins",
        "other-family", "no-config", "broken-config", "broken-config-and-parser-line", "parser-none", "ornith", "parser-qwen4", "parser-of-other-family",
        "parser-line-without-config", "parser-line-and-qwen3.8", "empty-line", "line", "line-wins", "line-none", "line-and-broken-config"])
def test_the_renderer_of_a_model(sm, parsers, tmp_path, caplog, modelfile, config, template, name):
    write_model(tmp_path / PARSER_MODEL, modelfile, config)
    assert parsers.renderer_name(PARSER_MODEL, lambda: template) == name
    with caplog.at_level(logging.INFO):
        parsers.log_renderer_selection(PARSER_MODEL, lambda: template)
    *broken, record = caplog.records
    assert [(item.levelname, "tokenizer/config.json" in item.getMessage()) for item in broken] == (
        [("WARNING", True)] if config == "{broken" and name != "none" else [])
    text = {"qwen3.5": "renderer qwen3.5", "": "no renderer, the chat template is used", "none": "no renderer with the name 'none'"}[name]
    assert record.levelname == ("WARNING" if name == "none" else "INFO")
    assert PARSER_MODEL in record.getMessage() and text in record.getMessage()


def test_the_load_of_the_tokenizer_logs_the_renderer(env, caplog):
    write_files(env.repo, tokenizer={}, tokenizer_config={"tokenizer_class": "LlamaTokenizer"}, config=QWEN35)
    with caplog.at_level(logging.INFO):
        env.load()
    assert "renderer qwen3.5" in caplog.text


def test_without_the_renderer_the_chat_template_writes_the_prompt(qwen, tmp_path):
    with open(tmp_path / MODEL / "Modelfile", "a") as file:
        file.write("RENDERER=none\n")
    system = {"role": "system", "content": "A"}
    last = {"role": "assistant", "content": "a", "tool_calls": "x"}
    messages = [system, {**USER, "images": ["QUJD"]}, system, last]
    assert qwen.prompt(CHAT, {"messages": messages, "tools": "x"})[0] == "<system>A\n\nA<user><image>q<assistant>a[tool_calls]"
    assert answer(qwen, CHAT, [USER, {"role": "assistant", "content": "a"}], False, True, ["t</think>b"]) == ("b", "t")


def test_create_keeps_the_renderer_line(server, monkeypatch, tree, caplog):
    text = MODELFILE + "\nRENDERER=none\nPARSER=qwen3.5\n"
    assert _create(server, monkeypatch, {"model": "alpaca", "modelfile": text})[1] == 200
    assert (tree / "models" / "alpaca" / "Modelfile").read_text() == text
    assert "skipped" not in caplog.text


def parameters(**fields):
    return [{"function": {"name": "f", "parameters": fields}}]


def deep(levels):
    schema = {}
    for _ in range(levels):
        schema = {"properties": {"a": schema}}
    return schema


@pytest.mark.parametrize("tools, field", [
    ("x", "tools"), ({}, "tools"), (["x"], "tools.0"), ([{"function": "x"}], "tools.0.function"), ([{"type": 5}], "tools.0.type"),
    ([{"function": {"name": 5}}], "tools.0.function.name"), ([{"function": {"parameters": "x"}}], "tools.0.function.parameters"),
    ([{"function": {"description": {}}}], "tools.0.function.description"),
    (parameters(type=["object"]), "tools.0.function.parameters.type"),
    (parameters(required="a"), "tools.0.function.parameters.required"),
    (parameters(properties=["a"]), "tools.0.function.parameters.properties"),
    (parameters(properties={"a": True}), "tools.0.function.parameters.properties.a"),
    (parameters(properties={"a": {"type": ["string", 5]}}), "tools.0.function.parameters.properties.a.type.1"),
    (parameters(properties={"a": {"enum": "b"}}), "tools.0.function.parameters.properties.a.enum"),
    (parameters(properties={"a": {"anyOf": {}}}), "tools.0.function.parameters.properties.a.anyOf"),
    (parameters(properties={"a": {"properties": {"b": 5}}}), "tools.0.function.parameters.properties.a.properties.b"),
    (parameters(**deep(245)), "tools"),
])
def test_tools_that_the_renderer_cannot_write_are_a_400(qwen, tools, field):
    status, text = qwen(CHAT, {"messages": [USER], "tools": tools, "stream": False})
    message = json.loads(text)["error"]
    assert status == 400 and message.startswith(f"{field}: ")
    status, text = qwen(V1, {"messages": [USER], "tools": tools, "stream": True})
    assert (status, json.loads(text)["error"]) == (400, {"message": message, "type": "invalid_request_error", "param": "tools", "code": None})


def test_calls_with_a_too_deep_nesting_are_a_400(qwen):
    arguments = {}
    for _ in range(50000):
        arguments = {"a": arguments}
    message = {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "f", "arguments": arguments}}]}
    error = "tool_calls: the nesting is too deep"
    status, text = qwen(CHAT, {"messages": [USER, message, USER], "stream": False})
    assert (status, json.loads(text)) == (400, {"error": error})
    status, text = qwen(V1, {"messages": [USER, message, USER]})
    assert (status, json.loads(text)["error"]) == (400, {"message": error, "type": "invalid_request_error", "param": "messages", "code": None})


@pytest.mark.parametrize("levels", [245, 2000])
def test_tools_with_a_too_deep_nesting_are_a_400(qwen, levels):
    for path in (CHAT, V1):
        status, text = qwen(path, {"messages": [USER], "tools": parameters(**deep(levels)), "stream": False})
        error = "tools: the nesting is too deep"
        if path == V1:
            error = {"message": error, "type": "invalid_request_error", "param": "tools", "code": None}
        assert (status, json.loads(text)["error"]) == (400, error)


NAN, INFINITE = float("nan"), float("-inf")


def refuse_number(ask, caplog, field, param, **body):
    for path in (CHAT, V1):
        status, text = ask(path, {"messages": [USER], "stream": False, **body})
        message = f"{field}: a number is NaN or too large"
        error = {"message": message, "type": "invalid_request_error", "param": param, "code": None}
        assert (status, json.loads(text)["error"]) == (400, error if path == V1 else message)
        assert caplog.messages[-1] == f"Rejected request for model {MODEL}: {message}"


@pytest.mark.parametrize("schema", [{"enum": [NAN]}, {"enum": [10 ** 400]}, {"items": {"x": INFINITE}}, {"maximum": INFINITE}],
                         ids=["nan", "integer", "items", "unknown-key"])
def test_a_tool_with_a_number_that_is_no_float64_is_a_400(qwen, caplog, schema):
    refuse_number(qwen, caplog, "tools", "tools", tools=parameters(properties={"a": schema}))


@pytest.mark.parametrize("number", [NAN, INFINITE])
def test_a_call_with_a_number_that_is_no_float64_is_a_400(qwen, caplog, number):
    call = {**CALL, "function": {"name": "f", "arguments": {"x": [number]}}}
    message = {"role": "assistant", "content": "", "tool_calls": [call]}
    refuse_number(qwen, caplog, "tool_calls", "messages", messages=[USER, message, USER])


def test_the_text_of_the_400_is_short_and_has_no_class_name(qwen):
    def error(key):
        return json.loads(qwen(CHAT, {"messages": [USER], "tools": parameters(properties={key: 5}), "stream": False})[1])["error"]

    assert error("a") == "tools.0.function.parameters.properties.a: Input should be a valid dictionary"
    start, end = error("k" * 5000).split("...")
    assert start == ("tools.0.function.parameters.properties." + "k" * 200)[:200] and end == ": Input should be a valid dictionary"


@pytest.mark.parametrize("fields, field", [
    ({"tool_calls": "x"}, "tool_calls"), ({"tool_calls": {}}, "tool_calls"), ({"tool_calls": ["x"]}, "tool_calls.0"),
    ({"tool_calls": [{"function": 5}]}, "tool_calls.0.function"),
    ({"tool_calls": [CALL, {"function": {"name": 5}}]}, "tool_calls.1.function.name"),
    ({"tool_calls": [{"function": {"arguments": "{}"}}]}, "tool_calls.0.function.arguments"),
    ({"thinking": 5}, "thinking")])
def test_an_assistant_message_that_the_renderer_cannot_write_is_a_400(qwen, fields, field):
    message = {"role": "assistant", "content": "a", **fields}
    status, text = qwen(CHAT, {"messages": [USER, message, USER], "stream": True})
    assert status == 400 and json.loads(text)["error"].startswith(f"{field}: ")
    if fields["tool_calls" if "tool_calls" in fields else "thinking"] == "x":
        status, text = qwen(V1, {"messages": [USER, message, USER]})
        error = json.loads(text)["error"]
        assert (status, error["type"], error["param"]) == (400, "invalid_request_error", "messages")
        assert error["message"].startswith(f"{field}: ")
    assert qwen(CHAT, {"messages": [{**message, "role": "user"}], "stream": False})[0] == 200


def test_the_text_of_the_400_cannot_forge_a_log_line(qwen, caplog):
    status, text = qwen(CHAT, {"messages": [USER], "stream": False, "tools": parameters(properties={"a\nERROR forged": 5})})
    assert (status, "a\nERROR forged" in json.loads(text)["error"]) == (400, True)
    assert "a?ERROR forged" in caplog.messages[-1]
    assert "\n" not in caplog.messages[-1]
