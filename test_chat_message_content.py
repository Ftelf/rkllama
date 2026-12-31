"""The content, role, images and system of a chat request to an .rkllm model, and the last two of a
generate request.

On /api, a missing or null field is an empty one, and any other wrong type is a 400 (Ollama
api/types.go, Message and GenerateRequest). On /v1, a message needs a content if it has no tool calls,
and the content can be a list of parts (openai/openai.go, FromChatRequest).
"""
import copy
import functools
import itertools
import json

import pytest

import test_answer_at_route
from test_empty_prompt import LOADED, MODEL, _client
from test_thinking_output import FakeTokenizer

CHAT, V1, GENERATE, COMPLETIONS = "/api/chat", "/v1/chat/completions", "/api/generate", "/v1/completions"
USER = {"role": "user", "content": "U"}
CALL = {"id": "a", "type": "function", "function": {"name": "f", "arguments": {}}}
IMAGE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}}
SHOWN_FIELDS = ("reasoning_content", "tool_calls", "tool_call_id")


def texts(*values):
    return [{"type": "text", "text": value} for value in values]


class ConcatenatingTokenizer(FakeTokenizer):
    """The chat template adds the role and the content to a text, like that of TinyLlama, and then the names
    of the SHOWN_FIELDS that the message has."""
    chat_template = "{{ messages }}"
    bos_token_id = None

    def apply_chat_template(self, messages, **kwargs):
        return "".join("<" + message["role"] + ">" + message["content"]
                       + "".join(f"[{field}]" for field in SHOWN_FIELDS if message.get(field)) for message in messages)

    def __call__(self, text, **kwargs):
        return {"input_ids": list(text.encode())}


@pytest.fixture
def ask(monkeypatch, tmp_path):
    """The real route, handler and prepare_prompt, for a model with a vision encoder. ``ask.prompt``
    returns what the worker gets."""
    monkeypatch.setattr(test_answer_at_route, "_server_utils",
                        functools.partial(test_answer_at_route._server_utils, patch_prepare_prompt=False))
    ask = _client(monkeypatch, tmp_path)
    (tmp_path / MODEL / "m.rkllm").touch()
    (tmp_path / MODEL / "encoder.rknn").touch()
    (tmp_path / MODEL / "Modelfile").write_text("IMAGE_WIDTH=8\nIMAGE_HEIGHT=8\nN_IMAGE_TOKENS=4\n")
    ask.manager.tokenizer = lambda model_name, load: ConcatenatingTokenizer()
    sent = []
    answer = ask.manager.inference

    def inference(model_name, prompt, prompt_cache_file, options, request_id=None):
        sent.append((bytes(prompt).decode(), prompt_cache_file, None))
        return answer(model_name, prompt, prompt_cache_file, options, request_id)

    def multimodal(model_name, prompt, images, prompt_cache_file, options, request_id=None):
        sent.append((prompt, prompt_cache_file, images))
        return answer(model_name, prompt, prompt_cache_file, options, request_id)

    ask.manager.inference, ask.manager.multimodal = inference, multimodal

    def prompt(path, body):
        sent.clear()
        status, text = ask(path, {"stream": False, **copy.deepcopy(body)})
        assert status == 200, (body, text)
        return sent[0]

    ask.prompt = prompt
    return ask


@pytest.mark.parametrize("path, extra", [(CHAT, {}), (CHAT, {"format": "json"}), (V1, {})], ids=["chat", "format", "v1"])
def test_a_missing_or_null_content_gives_the_prompt_of_an_empty_text(ask, path, extra):
    for role, calls in itertools.product(("system", "user", "assistant", "tool"),
                                         ({"tool_calls": []}, {"tool_calls": [CALL]}) if path == V1 else ({},)):
        def prompt(content):
            message = {"role": role, **content, **calls}
            return ask.prompt(path, {"messages": [message, {"role": "assistant", "content": "A"}], **extra})

        empty = prompt({"content": ""})
        assert empty[0].endswith("<assistant>A") and "None" not in empty[0]
        assert ("JSON" in empty[0]) is (role == "user" and "format" in extra)
        assert [prompt({"content": None}), prompt({})] == [empty, empty], (role, calls)
        if path == V1:
            assert [prompt({"content": 5}), prompt({"content": IMAGE})] == [empty, empty], (role, calls)


def test_a_null_role_or_null_images_are_like_a_missing_field(ask):
    for path in (CHAT, V1):
        for field, message in (("role", {"content": "a"}), ("images", USER)):
            sent = [ask.prompt(path, {"messages": [{**message, **extra}, USER]}) for extra in ({}, {field: None})]
            assert sent[0] == sent[1], (path, field)
    message = {"role": "user", "content": None, "images": ["QUJD"]}
    prompt, _, images = ask.prompt(CHAT, {"messages": [message], "images": None})
    assert (prompt, images) == ("<user><image>", ["QUJD"])


def _wrong_messages():
    yield "each message must be an object", ["hi"]
    yield "each message must be an object", [USER, None]
    yield "role must be a string", [USER, {"role": 5, "content": "a"}]
    yield "images must be a list of strings", [{**USER, "images": "abc"}]
    yield "images must be a list of strings", [{**USER, "images": ["QUJD", 5]}]


def _wrong_requests():
    for message, messages in _wrong_messages():
        yield CHAT, message, {"messages": messages}
        yield V1, message, {"messages": messages}
    for messages in ("hi", "", {"a": 1}, 0, False):
        yield CHAT, "messages must be a list", {"messages": messages}
    for content in (5, 0, False, {}, [], [{"type": "text", "text": "a"}]):
        yield CHAT, "content must be a string", {"messages": [USER, {"role": "assistant", "content": content}]}
    for path, body in ((CHAT, {"messages": [USER]}), (CHAT, {"keep_alive": 0}),
                       (GENERATE, {"prompt": "a"}), (GENERATE, {"keep_alive": 0})):
        for system in (5, 0, False, []):
            yield path, "system must be a string", {**body, "system": system}
        for images in ("abc", "", 0, {}, [None]):
            yield path, "images must be a list of strings", {**body, "images": images}
    for message in ({"role": "user"}, {"role": "user", "content": None},
                    {"role": "assistant", "content": None, "tool_calls": None}):
        yield V1, "invalid message content type: <nil>", {"messages": [USER, message]}
    for content, kind in ((5, "float64"), (0.5, "float64"), (False, "bool"), (IMAGE, "map[string]interface {}")):
        yield V1, f"invalid message content type: {kind}", {"messages": [{"role": "user", "content": content}]}
    wrong_parts = [("invalid message format", part) for part in (
        "a", None, {}, {"text": "a"}, {"type": "text"}, {"type": "text", "text": 5}, {"type": "file", "file": {}},
        {"type": "image_url"}, {"type": "image_url", "image_url": None}, {"type": "image_url", "image_url": {}},
        {"type": "image_url", "image_url": {"url": 5}})]
    wrong_parts += [
        ("rkllama does not support audio in a chat", {"type": "input_audio", "input_audio": {"data": "QUJD", "format": "wav"}}),
        ("invalid input_audio base64 data", {"type": "input_audio", "input_audio": {"data": "QU!D"}})]
    for message, part in wrong_parts:
        for role, content in (("user", [part]), ("user", [IMAGE, part]), ("system", texts("a") + [part])):
            yield V1, message, {"messages": [USER, {"role": role, "content": content}]}


def test_a_wrong_type_is_400_before_any_load_or_unload(ask):
    for path, message, body in _wrong_requests():
        error = {"error": message} if path != V1 else {"error": {
            "message": message, "type": "invalid_request_error", "param": "messages", "code": None}}
        status, text = ask(path, body)
        assert (status, json.loads(text)) == (400, error), (path, body)
    assert ask.manager.events == []
    ask.prompt(CHAT, {"messages": [USER]})
    assert ask.manager.events == LOADED


@pytest.mark.parametrize("messages, expected", [
    ([{"role": "user", "content": texts("a", "", "b")}], "<user>a<user><user>b"),
    ([{"role": "user", "content": texts("a")}], "<user>a"),
    ([{"role": "user", "content": texts("a", "b"), "images": ["QUJD"]}], "<user><image>ab"),
    ([{"role": "assistant", "content": texts("a", "b"), "tool_calls": [CALL], "reasoning": "R"}],
     "<assistant>a<assistant>b[reasoning_content][tool_calls]"),
    ([{"role": "assistant", "content": texts("a", "b"), "reasoning": "R"}], "<assistant>a<assistant>b"),
    ([{"role": "assistant", "content": texts("a"), "tool_calls": [], "reasoning": "R"}], "<assistant>a"),
    ([{"role": "assistant", "content": "a", "reasoning": "R"}], "<assistant>a[reasoning_content]"),
    ([{"role": "tool", "content": texts("a", "b"), "tool_call_id": "a"}], "<tool>ab[tool_call_id]"),
    ([{"role": "Tool", "content": texts("a", "b"), "tool_call_id": "a"}, {"role": "Tool", "content": [], "name": "f"}],
     "<Tool>ab[tool_call_id]<Tool>"),
    ([USER, {"role": "system", "content": texts("a", "", "b")}, {"role": "developer", "content": texts("c", "d")}],
     "<system>a\n\nb\n\nc\n\nd<user>U"),
    ([USER, {"role": "user", "content": [], "name": "n"}, {"role": "tool", "content": []}, {"role": "system", "content": []},
      {"role": "assistant", "content": [], "tool_calls": []}], "<user>U"),
    ([USER, {"role": "assistant", "content": [], "tool_calls": [CALL], "reasoning": "R"},
      {"role": "tool", "content": [], "tool_call_id": "a"}, {"role": "tool", "content": [], "name": "f"}],
     "<user>U<assistant>[reasoning_content][tool_calls]<tool>[tool_call_id]<tool>"),
], ids=["user", "one-part", "images-field", "assistant-calls", "assistant", "assistant-empty-calls", "text", "tool", "capital-tool",
        "system", "empty-list", "empty-list-kept"])
def test_the_template_gets_a_message_for_each_text_part(ask, messages, expected):
    assert ask.prompt(V1, {"messages": messages})[0] == expected


def test_the_prompt_cache_name_counts_the_messages_of_the_client(ask):
    def name(*messages):
        digest, count = ask.prompt(V1, {"messages": list(messages)})[1].rsplit("_", 1)
        return digest, int(count)

    parts = {"role": "user", "content": texts("a", "b")}
    turn = name(parts)
    assert turn[1] == 1
    assert name(parts, {"role": "assistant", "content": texts("c", "d")}, USER) == (turn[0], 3)
    for other in (texts("a", "c"), texts("c", "b"), "ab"):
        assert name({"role": "user", "content": other})[0] != turn[0], other
    assert name({"role": "user", "content": texts("a")}) == name({"role": "user", "content": "a"})
    assert name({"role": "system", "content": texts("a", "b")}, parts)[1] == 2


def test_an_image_part_is_an_object_or_a_string_and_leaves_the_texts_unchanged(ask, caplog):
    url = IMAGE["image_url"]["url"]
    for image in (IMAGE, {"type": "image_url", "image_url": url}):
        for messages, expected in (
                ([{"role": "user", "content": [image]}], "<user><image>"),
                ([{"role": "user", "content": [*texts("One\n"), image, *texts("two")]}], "<user><image>One\ntwo"),
                ([{"role": "user", "content": [image]}, {"role": "user", "content": texts("a", "b")}],
                 "<user><user><image>a<user>b")):
            prompt, _, images = ask.prompt(V1, {"messages": messages})
            assert (prompt, images) == (expected, [url])
        for images in ([image], image):
            prompt, _, images = ask.prompt(COMPLETIONS, {"prompt": "P", "images": images})
            assert (prompt, images) == ("<user><image>P", [url])
    assert "Dropped" not in caplog.text


@pytest.mark.parametrize("role", ["assistant", "tool", "User"])
def test_an_image_of_another_role_than_user_is_dropped_with_a_warning(ask, caplog, role):
    message = {"role": role, "content": [*texts("a"), IMAGE, *texts("b"), IMAGE]}
    assert ask.prompt(V1, {"messages": [message, USER]})[::2] == (f"<{role}>ab<user>U", None)
    assert "Dropped 2 image parts of a chat: only the images of user messages are read" in caplog.text


def test_a_v1_chat_that_has_no_message_after_the_conversion_only_loads_the_model(ask):
    for stream in (False, True):
        ask.manager.events.clear()
        status, text = ask(V1, {"messages": [{"role": "user", "content": []}], "stream": stream})
        assert (status, ask.manager.events) == (200, LOADED)
        chunks = [json.loads(line.removeprefix("data: ")) for line in text.splitlines() if line and "[DONE]" not in line]
        assert chunks[-1]["choices"][0]["finish_reason"] == "load", text
