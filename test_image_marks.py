"""The place of each image in the prompt of a chat with an .rkllm model: the message that has the image
(Ollama openai/openai.go, FromChatRequest, and server/prompt.go, imageTaggedMessages).

In an expected prompt, {A} is the <image> of the image A. So the letters also give the order of the
images that the worker must get.

The prompts with [img-0] are the output of Ollama v0.40.21. Those of /api/chat are in test_qwen35_renderer.jsonl, and
test_qwen35_renderer.py says how they were made. Those of GENERATED come from a small Go test in the package server,
which sent each request to GenerateHandler with a mock runner and wrote the prompt that the runner got."""
import copy
import json
import logging
import re
import sys
from pathlib import Path

import pytest

from test_chat_message_content import CALL, CHAT, COMPLETIONS, GENERATE, V1, ConcatenatingTokenizer, ask, texts  # noqa: F401 (fixture)
from test_empty_prompt import MODEL
from test_template_refusal import TemplateError, in_turn, refuses_system, use_template

DATA = {"A": "QUFB", "B": "QkJC", "C": "Q0ND"}
USER = {"role": "user", "content": "U"}
ANSWER = {"role": "assistant", "content": "R"}
CALLS = {"role": "assistant", "content": "", "tool_calls": [CALL]}
CASES = [json.loads(line) for line in Path(__file__).with_name("test_qwen35_renderer.jsonl").read_text(encoding="utf-8").splitlines()]
NO_THINKING = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
# (request, prompt with the Go template of test_qwen35_renderer.py, prompt with the renderer qwen3.5)
GENERATED = [
    ({"prompt": "a [img] b", "images": [DATA["A"]]}, "<user>a [img-0] b",
     "<|im_start|>user\na [img-0] b<|im_end|>\n" + NO_THINKING),
    ({"prompt": "a [img] b [img] c", "images": [DATA["A"]]}, "<user>a [img-0] b [img] c",
     "<|im_start|>user\na [img-0] b [img] c<|im_end|>\n" + NO_THINKING),
    ({"prompt": "a [img] b"}, "<user>a [img] b", "<|im_start|>user\na [img] b<|im_end|>\n" + NO_THINKING),
    ({"prompt": "a [img] b", "images": [*DATA.values()], "system": "s [img]"}, "<system>s [img]<user>[img-1][img-2]a [img-0] b",
     "<|im_start|>system\ns [img]<|im_end|>\n<|im_start|>user\n[img-1][img-2] a [img-0] b<|im_end|>\n" + NO_THINKING),
]


def image(name):
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{DATA[name]}"}}


def constants():
    """The names of the real server_utils. sys.modules has a stub with the real handler classes."""
    return sys.modules["rkllama.api.server_utils"].ChatEndpointHandler.prepare_prompt.__globals__


def message(role, content, images="", **fields):
    """A message with the named ``images`` in its field."""
    return {"role": role, "content": content, **({"images": [DATA[name] for name in images]} if images else {}), **fields}


def check(ask, path, body, expected):  # noqa: F811
    prompt, _, images = ask.prompt(path, body)
    assert prompt == re.sub("{.}", "<image>", expected)
    assert [url.rpartition(",")[2] for url in images or []] == [DATA[name] for name in re.findall("{(.)}", expected)]


def check_ollama(ask, path, body, prompt):  # noqa: F811
    """The worker gets the ``prompt`` of Ollama, and the images of ``body`` in the order of its marks."""
    sent = [image for each in [*body.get("messages", []), body] for image in each.get("images", [])]
    got, _, images = ask.prompt(path, body)
    assert got == re.sub(r"\[img-\d+\]", "<image>", prompt)
    assert (images or []) == [sent[int(number)] for number in re.findall(r"\[img-(\d+)\]", prompt)]


@pytest.mark.parametrize("case", [pytest.param(case, id=case["name"]) for case in CASES if "template" in case])
def test_an_img_of_api_chat_is_the_place_of_an_image(ask, case):  # noqa: F811
    check_ollama(ask, CHAT, {"messages": case["messages"]}, case["template"])


@pytest.mark.parametrize("body, prompt, _", GENERATED)
def test_an_img_of_api_generate_is_the_place_of_an_image(ask, body, prompt, _):  # noqa: F811
    check_ollama(ask, GENERATE, body, prompt)


def test_a_raw_prompt_and_its_images_do_not_change(ask):  # noqa: F811
    check(ask, GENERATE, {"prompt": "a [img] <image><image>", "images": [DATA["B"], DATA["A"]], "raw": True}, "a [img] {B}{A}")


def test_an_img_in_a_schema_stays_a_text(ask):  # noqa: F811
    schema = {"type": "object", "description": "[img]"}
    for path, body in ((CHAT, {"messages": [message("user", "a", "AB")]}),
                       (GENERATE, {"prompt": "a", "images": [DATA["A"], DATA["B"]]})):
        prompt, _, images = ask.prompt(path, {**body, "format": schema})
        assert prompt.startswith("<user><image><image>a\n") and prompt.endswith(json.dumps(schema, separators=(",", ":")))
        assert images == [DATA["A"], DATA["B"]]


@pytest.mark.parametrize("messages, expected", [
    ([message("user", "a [img]")], "<user>a [img]"),
    ([message("user", [*texts("a [img]"), image("A"), *texts("[img] b")])], "<user>a [img]<user>{A}<user>[img] b"),
    ([message("tool", [*texts("[img]"), image("A")], tool_call_id="a")], "<tool>[img][tool_call_id]<tool>{A}[tool_call_id]"),
    ([message("user", "a [img] b", "AB")], "<user>{B}a {A} b"),
    ([message("tool", texts("a", "[img] b"), "A", tool_call_id="a")], "<tool>a{A} b[tool_call_id]"),
    ([message("user", [*texts("a [img] b", "[img]"), image("C")], "AB")], "<user>{B}a {A} b<user>[img]<user>{C}"),
    ([message("user", [image("C"), *texts("[img]")], "AB")], "<user>{A}{B}{C}<user>[img]"),
], ids=["no-image", "image-part", "tool", "field", "tool-field", "field-and-parts", "field-and-image-first"])
def test_an_img_of_v1_is_the_place_of_an_image_only_with_the_field_images(ask, messages, expected):  # noqa: F811
    check(ask, V1, {"messages": messages}, expected)


def test_an_img_is_also_the_place_of_an_image_beside_the_messages_or_the_prompt(ask):  # noqa: F811
    check(ask, CHAT, {"messages": [message("user", "a [img] b", "A")], "images": [DATA["B"]]}, "<user>{A}a {B} b")
    check(ask, COMPLETIONS, {"prompt": "a [img] b", "images": [image("A"), image("B")]}, "<user>{B}a {A} b")


@pytest.mark.parametrize("messages, expected", [
    ([message("user", [*texts("a"), image("A"), *texts("b")])], "<user>a<user>{A}<user>b"),
    ([message("user", [image("A"), *texts("a"), image("B"), *texts("b")])], "<user>{A}<user>a<user>{B}<user>b"),
    ([message("user", [image("A"), image("B")])], "<user>{A}<user>{B}"),
    ([message("user", [image("A"), *texts("a")]), ANSWER, message("user", [*texts("b"), image("B")])],
     "<user>{A}<user>a<assistant>R<user>b<user>{B}"),
    ([message("assistant", [*texts("a"), image("A")], tool_calls=[CALL], reasoning="T"), USER],
     "<assistant>a<assistant>{A}[reasoning_content][tool_calls]<user>U"),
    ([CALLS, message("tool", [*texts("a"), image("A"), *texts("b")], tool_call_id="a")],
     "<assistant>[tool_calls]<tool>a[tool_call_id]<tool>{A}[tool_call_id]<tool>b[tool_call_id]"),
    ([message("Tool", [image("A"), *texts("a")], tool_call_id="a"), message("User", [image("B")])],
     "<Tool>{A}[tool_call_id]<Tool>a[tool_call_id]<User>{B}"),
    ([message("user", [*texts("a"), image("C")], "AB")], "<user>{A}{B}a<user>{C}"),
    ([message("user", [image("C"), *texts("a")], "AB")], "<user>{A}{B}{C}<user>a"),
    ([message("user", [image("B")], "A")], "<user>{A}{B}"),
    ([message("tool", texts("a", "b"), "A")], "<tool>{A}ab"),
    ([message("user", texts("a", "b"), "A"), USER], "<user>{A}a<user>b<user>U"),
    ([message("user", [], "AB"), ANSWER, message("assistant", [], "C")], "<user>{A}{B}<assistant>R<assistant>{C}"),
    ([message("System", [], "A"), USER], "<System>{A}<user>U"),
], ids=["text-image-text", "two-images", "only-images", "two-turns", "assistant", "tool", "capital-roles", "field-and-parts",
        "field-and-image-first", "field-and-one-part", "tool-field", "field-and-texts",
        "field-and-empty-list", "capital-system-and-empty-list"])
def test_each_image_part_of_v1_is_a_message_at_its_place(ask, caplog, messages, expected):  # noqa: F811
    check(ask, V1, {"messages": messages}, expected)
    assert "Dropped" not in caplog.text


@pytest.mark.parametrize("messages, images, expected", [
    ([message("user", "a", "AB")], "", "<user>{A}{B}a"),
    ([message("user", "a", "A"), ANSWER, USER], "", "<user>{A}a<assistant>R<user>U"),
    ([message("user", "a", "B"), message("assistant", "b", "A"), message("user", "c", "C")], "",
     "<user>{B}a<assistant>{A}b<user>{C}c"),
    ([CALLS, message("tool", "a", "BA", tool_name="f")], "", "<assistant>[tool_calls]<tool>{B}{A}a"),
    ([message("x", "a", "A")], "", "<x>{A}a"),
    ([message("user", "a", "A"), message("user", "b", "C"), message("assistant", "c", "B")], "", "<user>{A}a<user>{C}b<assistant>{B}c"),
    ([message("user", "a", "A"), ANSWER, message("user", "b", "C"), ANSWER], "B", "<user>{A}a<assistant>R<user>{B}{C}b<assistant>R"),
], ids=["two-images", "earlier-turn", "assistant", "tool", "other-role", "neighbours", "beside-the-messages"])
def test_the_marks_of_api_chat_are_in_front_of_the_text_of_their_message(ask, caplog, messages, images, expected):  # noqa: F811
    check(ask, CHAT, {"messages": messages, "images": [DATA[name] for name in images]}, expected)
    assert "Dropped" not in caplog.text


def test_each_message_of_a_tool_result_with_an_image_has_its_name_and_id(ask):  # noqa: F811
    renders = use_template(ask, lambda messages: None)
    ask.prompt(V1, {"messages": [CALLS, message("tool", [*texts("a"), image("A"), *texts("b")], tool_call_id="a", name="f")]})
    assert [(each["content"], each["tool_call_id"], each["name"]) for each in renders[-1][0][1:]] == [
        ("a", "a", "f"), (constants()["IMAGE_MARK"] % 0, "a", "f"), ("b", "a", "f")]


def test_a_join_and_a_moved_system_prompt_keep_the_order_of_the_marks(ask):  # noqa: F811
    parts = [message("system", "S"), message("user", [*texts("a"), image("A"), image("B"), *texts("b")]), message("user", "c", "C")]
    fields = [message("system", "S"), message("user", "a", "B"), message("user", "b", "AC")]
    use_template(ask, in_turn)
    check(ask, V1, {"messages": parts}, "<system>S<user>a\n\n{A}\n\n{B}\n\nb\n\n{C}c")
    check(ask, CHAT, {"messages": fields}, "<system>S<user>{B}a\n\n{A}{C}b")
    use_template(ask, refuses_system("No system role"))
    check(ask, V1, {"messages": parts}, "<user>S\na<user>{A}<user>{B}<user>b<user>{C}c")
    check(ask, CHAT, {"messages": fields}, "<user>S\n{B}a<user>{A}{C}b")


def test_an_image_of_a_system_message_is_dropped_with_one_warning(ask, caplog):  # noqa: F811
    for path, messages in (
            (CHAT, [message("system", "S [img]", "AB"), message("system", "T", "C"), message("user", "a", "A")]),
            (V1, [message("system", [*texts("S [img]"), image("A"), image("B")]), message("developer", [*texts("T"), image("C")]),
                  message("user", [image("A")])])):
        caplog.clear()
        check(ask, path, {"messages": messages}, "<system>S [img]\n\nT<user>{A}" + "a" * (path == CHAT))
        assert [record.getMessage() for record in caplog.records if record.levelname == "WARNING"] == [
            "Dropped 3 images of a chat: the images of system messages are not read"], path


def test_a_v1_system_message_with_an_empty_list_and_images_does_not_count(ask, tmp_path):  # noqa: F811
    (tmp_path / MODEL / "Modelfile").write_text('SYSTEM="D"\n')
    for role in ("system", "developer"):
        check(ask, V1, {"messages": [message(role, [], "A"), USER]}, "<system>D<user>U")
        status, text = ask(V1, {"messages": [message(role, [], "A")], "stream": False})
        assert (status, json.loads(text)["choices"][0]["finish_reason"]) == (200, "load")


class CutsThinking(ConcatenatingTokenizer):
    """Like the chat template of Qwen3.5: writes the tools, and leaves out the thinking in the text of an
    earlier answer."""
    def apply_chat_template(self, messages, tools=None, **kwargs):
        return json.dumps(tools or "") + super().apply_chat_template([
            {**each, "content": each["content"].rpartition("</think>")[2]} if each["role"] == "assistant" else each
            for each in messages])


def wrong_marks(ask, path, marks, images, messages, **fields):  # noqa: F811
    """Whether the request is the 400 for this number of marks and images."""
    status, text = ask(path, copy.deepcopy({"messages": messages, "stream": False, **fields}))
    if status != 400:
        return False
    error = json.loads(text)["error"]
    message = error["message"] if path == V1 else error
    return f'has the text "<image>" {marks} time(s) for {images} image(s)' in message


def test_a_word_of_the_client_never_takes_the_image_of_a_mark_that_the_template_leaves_out(ask):  # noqa: F811
    lost, word = message("assistant", "<think>x</think>a", "A"), "What does <image> mean?"
    tool = {"type": "function", "function": {"name": "f", "description": word, "parameters": {}}}
    ask.manager.tokenizer = lambda model_name, load: CutsThinking()
    assert wrong_marks(ask, CHAT, 0, 1, [USER, lost, USER])
    for path in (CHAT, V1):
        assert wrong_marks(ask, path, 1, 2, [USER, lost, message("user", word, "B")])
        assert wrong_marks(ask, path, 0, 1, [message("system", word), USER, lost, USER])
        for text in ("<rkllama-image>", "<im<image>age>", "<rkllama-<image>image>"):
            assert wrong_marks(ask, path, 0, 1, [USER, lost, message("user", text)]), text
            assert wrong_marks(ask, path, 1, 2, [USER, lost, message("user", text, "B")]), text
    assert wrong_marks(ask, CHAT, 0, 1, [USER, lost, USER], format={"type": "object", "description": word})
    assert wrong_marks(ask, CHAT, 0, 1, [USER, lost, USER], tools=[tool])
    lost = message("assistant", "<think>[img]</think>a [img]", "A")
    assert wrong_marks(ask, CHAT, 0, 1, [USER, lost, message("user", word + " [img]")])
    assert wrong_marks(ask, CHAT, 1, 2, [USER, lost, message("user", word + " [img] [img]", "B")])


class Rearranges(ConcatenatingTokenizer):
    """A chat template that writes the messages of ``rearrange(messages)``."""
    def __init__(self, rearrange):
        self.rearrange = rearrange

    def apply_chat_template(self, messages, **kwargs):
        return super().apply_chat_template(self.rearrange(messages))


def test_the_images_have_the_order_of_their_marks_in_the_final_prompt(ask):  # noqa: F811
    ask.manager.tokenizer = lambda model_name, load: Rearranges(lambda messages: sorted(messages, key=lambda each: each["role"] == "tool"))
    messages = [USER, message("tool", "T", "A"), message("user", "b [img]", "BC")]
    check(ask, CHAT, {"messages": messages[:2] + [message("user", "b", "B")]}, "<user>U<user>{B}b<tool>{A}T")
    check(ask, CHAT, {"messages": messages}, "<user>U<user>{C}b {B}<tool>{A}T")
    check(ask, V1, {"messages": [message("tool", [*texts("T"), image("A")], tool_call_id="a"), message("user", [image("B"), *texts("b")])]},
          "<user>{B}<user>b<tool>T[tool_call_id]<tool>{A}[tool_call_id]")


def test_a_mark_that_the_template_repeats_never_takes_the_place_of_a_missing_one(ask):  # noqa: F811
    def tokenizer(rearrange):
        ask.manager.tokenizer = lambda model_name, load: Rearranges(rearrange)

    messages = [USER, message("tool", "T", "A"), message("user", "b", "B")]
    tokenizer(lambda messages: [each for each in [*messages, messages[-1]] if each["role"] != "tool"])
    assert wrong_marks(ask, CHAT, 1, 2, messages)
    for text in ("<image>", "<ima[img]ge>"):
        assert wrong_marks(ask, CHAT, 1, 2, [*messages[:2], message("user", text, "B")]), text
    tokenizer(lambda messages: [*messages, messages[-1]])
    assert wrong_marks(ask, CHAT, 3, 2, messages)
    status, text = ask(GENERATE, {"prompt": "a [img]", "images": [DATA["A"]], "stream": False})
    assert status == 400 and '2 time(s) for 1 image(s)' in text


def test_the_log_names_the_images_with_a_missing_or_a_repeated_mark(ask, caplog):  # noqa: F811
    caplog.set_level(logging.DEBUG)
    messages = [USER, message("tool", "T", "A"), message("user", "b", "B"), message("assistant", "c", "C")]
    for rearrange, places in (
            (lambda messages: messages[2:], "the final prompt: [0], images with more than one place: []"),
            (lambda messages: [*messages, messages[2], messages[2]], "the final prompt: [], images with more than one place: [1]"),
            (lambda messages: [*messages[2:], messages[2]], "the final prompt: [0], images with more than one place: [1]")):
        caplog.clear()
        ask.manager.tokenizer = lambda model_name, load: Rearranges(rearrange)
        assert ask(CHAT, {"messages": copy.deepcopy(messages), "stream": False})[0] == 400
        assert [record.getMessage() for record in caplog.records if record.levelname == "WARNING"] == [
            f"Images without a place in {places} (the first image is 0)"]
        assert not constants()["IMAGE_MARKS"].search(caplog.text)


def test_a_word_that_the_template_leaves_out_is_no_mark(ask):  # noqa: F811
    ask.manager.tokenizer = lambda model_name, load: CutsThinking()
    for path in (CHAT, V1):
        check(ask, path, {"messages": [USER, message("assistant", "<think><image></think>a"), message("user", "b", "A")]},
              '""<user>U<assistant>a<user>{A}b')


def test_only_a_mark_of_rkllama_becomes_an_image(ask):  # noqa: F811
    for path in (CHAT, V1):
        check(ask, path, {"messages": [message("user", "<rkllama-image>", "A")]}, "<user>{A}<rkllama-image>")
        check(ask, path, {"messages": [message("user", "[img-0] a [img]", "A")]}, "<user>[img-0] a {A}")
        check(ask, path, {"messages": [message("user", "[img-0] a", "A")]}, "<user>{A}[img-0] a")
        mark = constants()["IMAGE_MARK"] % 0
        assert ask.prompt(path, {"messages": [message("user", mark)]})[0] == "<user>" + mark


def test_the_mark_is_in_no_log_and_in_no_answer(ask, caplog):  # noqa: F811
    caplog.set_level(logging.DEBUG)
    body = {"messages": [message("user", "a", "A"), message("user", "b", "B")]}
    for error_of, status in ((lambda messages: None, 200), (lambda messages: TemplateError(messages[0]["content"]), 500),
                             (lambda messages: TemplateError(messages[0]["content"]) if len(messages) > 1 else None, 200)):
        use_template(ask, error_of)
        answer = ask(CHAT, {**copy.deepcopy(body), "stream": False})
        assert answer[0] == status and not constants()["IMAGE_MARKS"].search(answer[1] + caplog.text)
    assert "refused the messages (<image>a)" in caplog.text


def test_images_beside_the_messages_without_a_user_message_are_400_before_the_load(ask):  # noqa: F811
    for messages in ([message("assistant", "a", "A"), message("tool", "r <image> r")], [message("system", "S")],
                     [message("User", "a")]):
        assert ask(CHAT, {"messages": messages, "images": [DATA["B"]]}) == (
            400, json.dumps({"error": "images beside the messages need a message with the role user"}))
    assert ask.manager.events == []


def test_the_next_turn_finds_the_prompt_cache_file_of_a_chat_with_images(ask):  # noqa: F811
    for path, first in ((CHAT, message("user", "a", "AB")), (CHAT, message("user", "a [img] b", "AB")), (V1, message("user", [image("A"), *texts("a")])),
                        (V1, message("user", [*texts("a"), image("A"), image("B")]))):
        for start in ([first], [message("system", "S"), first]):
            name = ask.prompt(path, {"messages": start})[1]
            # A run saves its file under the message count + 2
            saved = f"{name[:-3]}{len(start) + 2:03d}"
            assert name.endswith(f"_{len(start):03d}")
            assert name != ask.prompt(path, {"messages": [*start[:-1], message("user", "a")]})[1]
            for question in (USER, message("user", "b", "C")):
                assert ask.prompt(path, {"messages": [*start, ANSWER, question]})[1] == saved, (path, start)


def test_the_prompt_cache_name_has_image_and_not_the_mark(ask, monkeypatch):  # noqa: F811
    for path, sent in ((CHAT, message("user", "a", "A")), (V1, message("user", [image("A"), *texts("a")]))):
        name = ask.prompt(path, {"messages": [sent]})[1]
        with monkeypatch.context() as patch:
            patch.setitem(constants(), "IMAGE_MARK", "<another-mark-%s>")
            patch.setitem(constants(), "IMAGE_MARKS", re.compile(r"<another-mark-(\d+)>"))
            assert ask.prompt(path, {"messages": [sent]})[1] == name
        plain = "<image>a" if path == CHAT else texts("<image>", "a")
        assert ask.prompt(path, {"messages": [message("user", plain)]})[1] == name


def test_a_model_without_a_vision_encoder_refuses_an_image_of_each_role_except_system(ask, tmp_path):  # noqa: F811
    (tmp_path / MODEL / "encoder.rknn").unlink()
    for path in (CHAT, V1):
        for role in ("user", "assistant", "tool", "system"):
            sent = message(role, "a", "A") if path == CHAT else message(role, [*texts("a"), image("A")])
            status, text = ask(path, {"messages": [sent, USER], "stream": False})
            assert (status, "it has no vision encoder" in text) == ((200, False) if role == "system" else (400, True)), (path, role)
