"""More than one system message in a chat request.

Ollama keeps each system message at its place (server/routes.go, chatMessagesForRequest). rkllama joins
them in front of the conversation on purpose, because the chat template of Qwen3.5 raises "System
message must be at the beginning." for a later one.
"""
import pytest

from test_modelfile_system_default import CHAT_PATHS, DEFAULT, _handler_kwargs, _modelfile, server  # noqa: F401

U1 = {"role": "user", "content": "U1"}
A1 = {"role": "assistant", "content": "A1"}
U2 = {"role": "user", "content": "U2"}
PARTS = [{"type": "text", "text": "P1"}, {"type": "text", "text": "P2"}]
EMPTY_PARTS = [{"type": "text", "text": ""}]
IMAGE = {"type": "image_url", "image_url": {"url": "x"}}
paths = pytest.mark.parametrize("path", CHAT_PATHS)
V1 = "/v1/chat/completions"         # only this route accepts a list of parts


def system(content):
    return {"role": "system", "content": content}


def chat(server, monkeypatch, path, messages, **body):
    handler = _handler_kwargs(server, monkeypatch, path, {"messages": messages, **body})
    return handler["system"], handler["messages"]


@paths
@pytest.mark.parametrize("contents, expected", [
    (["A", "B"], "A\n\nB"),
    (["A", "A"], "A\n\nA"),
    (["A", ""], "A"),
    (["", "B"], "B"),
    (["", ""], ""),
], ids=["two", "equal", "later-empty", "first-empty", "both-empty"])
def test_system_messages_are_joined_in_front(server, monkeypatch, tmp_path, path, contents, expected):
    _assert_joined(server, monkeypatch, tmp_path, path, contents, expected)


@pytest.mark.parametrize("contents, expected", [
    (["A", EMPTY_PARTS], "A"),
    ([PARTS, "B"], "P1\n\nP2\n\nB"),
    (["A", PARTS], "A\n\nP1\n\nP2"),
    ([PARTS, ""], "P1\n\nP2"),
], ids=["later-empty-parts", "parts-first", "parts-later", "parts-and-empty"])
def test_v1_system_messages_with_parts_are_joined_in_front(server, monkeypatch, tmp_path, contents, expected):
    _assert_joined(server, monkeypatch, tmp_path, V1, contents, expected)


def _assert_joined(server, monkeypatch, tmp_path, path, contents, expected):
    _modelfile(server, tmp_path, "default")
    first, later = contents
    assert chat(server, monkeypatch, path, [system(first), U1, A1, system(later), U2]) == (expected, [U1, A1, U2])


@pytest.mark.parametrize("path, content, expected", [(path, text, text) for path in CHAT_PATHS for text in ("A", "")]
                         + [(V1, PARTS, "P1\n\nP2"), (V1, EMPTY_PARTS, "")])
def test_one_system_message_replaces_the_default(server, monkeypatch, tmp_path, path, content, expected):
    _modelfile(server, tmp_path, "default")
    assert chat(server, monkeypatch, path, [system(content), U1]) == (expected, [U1])


@pytest.mark.parametrize("path, content, expected", [
    *((path, *case) for path in CHAT_PATHS for case in (("B", f"{DEFAULT}\n\nB"), ("", DEFAULT))),
    (V1, PARTS, f"{DEFAULT}\n\nP1\n\nP2"),
])
def test_the_default_comes_before_a_system_message_that_is_not_the_first(server, monkeypatch, tmp_path, path, content, expected):
    _modelfile(server, tmp_path, "default")
    assert chat(server, monkeypatch, path, [U1, A1, system(content), U2]) == (expected, [U1, A1, U2])


@paths
def test_without_a_default_a_later_system_message_is_the_system_prompt(server, monkeypatch, tmp_path, path):
    _modelfile(server, tmp_path, "empty")
    assert chat(server, monkeypatch, path, [U1, A1, system("B"), U2]) == ("B", [U1, A1, U2])


@pytest.mark.parametrize("messages, expected", [([U1], "F"), ([system("A"), U1], "A"), ([U1, A1, system("B"), U2], "B"),
                                                ([U1, A1, system(""), U2], "")],
                         ids=["no-message", "first", "later", "later-empty"])
def test_a_system_message_replaces_the_system_field_of_api_chat(server, monkeypatch, tmp_path, messages, expected):
    _modelfile(server, tmp_path, "default")
    got, rest = chat(server, monkeypatch, "/api/chat", messages, system="F")
    assert (got, rest) == (expected, [m for m in messages if m["role"] != "system"])


def test_a_v1_developer_message_is_joined_like_a_system_message(server, monkeypatch, tmp_path):
    _modelfile(server, tmp_path, "default")
    messages = [system("A"), U1, A1, {"role": "developer", "content": "D"}, U2]
    assert chat(server, monkeypatch, "/v1/chat/completions", messages) == ("A\n\nD", [U1, A1, U2])


@pytest.mark.parametrize("contents, expected", [
    (["A", [IMAGE]], "A"),
    (["A", "B", [IMAGE]], "A\n\nB"),
    (["A", [{"type": "text", "text": "B"}, IMAGE]], "A\n\nB"),
    ([[IMAGE]], ""),
], ids=["one-text", "two-texts", "text-and-image", "only-image"])
def test_an_image_in_a_system_message_is_dropped_with_a_warning(server, monkeypatch, tmp_path, caplog, contents, expected):
    _modelfile(server, tmp_path, "empty")
    assert chat(server, monkeypatch, V1, [*map(system, contents), U1]) == (expected, [U1])
    assert "Dropped 1 image parts of a chat: only the images of user messages are read" in caplog.text
