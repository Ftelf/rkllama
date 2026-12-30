"""The content, role, images and system of a chat request to an .rkllm model, and the last two of a
generate request.

On /api, a missing or null field is an empty one, and any other wrong type is a 400 (Ollama
api/types.go, Message and GenerateRequest). On /v1, a message needs a content if it has no tool calls
(openai/openai.go, FromChatRequest).
"""
import copy
import functools
import itertools
import json

import pytest

import test_answer_at_route
from test_empty_prompt import LOADED, MODEL, _client
from test_modelfile_system_default import _handler_kwargs, server  # noqa: F401
from test_thinking_output import FakeTokenizer

CHAT, V1, GENERATE = "/api/chat", "/v1/chat/completions", "/api/generate"
USER = {"role": "user", "content": "U"}
CALL = {"id": "a", "type": "function", "function": {"name": "f", "arguments": {}}}


class ConcatenatingTokenizer(FakeTokenizer):
    """The chat template adds the role and the content to a text, like that of TinyLlama."""
    chat_template = "{{ messages }}"
    bos_token_id = None

    def apply_chat_template(self, messages, **kwargs):
        return "".join("<" + message["role"] + ">" + message["content"] for message in messages)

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
            assert prompt({"content": 5}) == empty, (role, calls)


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
    for content, kind in ((5, "float64"), (0.5, "float64"), (False, "bool")):
        yield V1, f"invalid message content type: {kind}", {"messages": [{"role": "user", "content": content}]}


def test_a_wrong_type_is_400_before_any_load_or_unload(ask):
    for path, message, body in _wrong_requests():
        error = {"error": message} if path != V1 else {"error": {
            "message": message, "type": "invalid_request_error", "param": "messages", "code": None}}
        status, text = ask(path, body)
        assert (status, json.loads(text)) == (400, error), (path, body)
    assert ask.manager.events == []
    ask.prompt(CHAT, {"messages": [USER]})
    assert ask.manager.events == LOADED


def test_a_v1_content_that_is_a_list_reaches_the_handler_unchanged(server, monkeypatch):
    for content in ([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}], []):
        for calls in ({}, {"tool_calls": [CALL]}):
            message = {"role": "assistant", "content": content, **calls}
            handler = _handler_kwargs(server, monkeypatch, V1, {"messages": [USER, copy.deepcopy(message)]})
            assert handler["messages"] == [USER, message]


def test_a_v1_content_that_is_one_image_part_still_gives_the_image(ask):
    content = {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}}
    prompt, _, images = ask.prompt(V1, {"messages": [{"role": "user", "content": content}]})
    assert (prompt, images) == ("<user><image>", ["data:image/png;base64,QUJD"])
