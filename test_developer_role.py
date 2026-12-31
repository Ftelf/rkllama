"""A `developer` message on /v1/chat/completions is a system message.

OpenAI openapi.yaml, ChatCompletionRequestDeveloperMessage: it replaces the system message for o1 and
newer models. The roles in Ollama docs/openapi.yaml (ChatMessage) do not include it, so /api/chat
leaves the message as it is.
"""
import pytest

from test_api_errors import _model_route_spied
from test_gguf_proxy_busy import FakeManager, _load_server

TEXT_PARTS = [{"type": "text", "text": "D1"}, {"type": "text", "text": "D2"}]


@pytest.fixture
def server(monkeypatch, tmp_path):
    return _load_server(monkeypatch, tmp_path, FakeManager())


def _chat(server, monkeypatch, path, messages):
    calls = _model_route_spied(server, monkeypatch, "chat_ollama", "ChatEndpointHandler", path,
                               {"model": "m", "messages": messages})
    server.chat_ollama()
    assert len(calls["handler"]) == 1
    return calls["handler"][0]


def test_v1_developer_message_is_the_system_prompt(server, monkeypatch):
    handler = _chat(server, monkeypatch, "/v1/chat/completions",
                    [{"role": "developer", "content": "D"}, {"role": "user", "content": "U"}])
    assert handler["system"] == "D"
    assert handler["messages"] == [{"role": "user", "content": "U"}]


@pytest.mark.parametrize("content, expected", [("D", "D"), (TEXT_PARTS, "D1\n\nD2")], ids=["string", "text-parts"])
def test_v1_developer_message_is_handled_like_a_system_message(server, monkeypatch, content, expected):
    as_developer = _chat(server, monkeypatch, "/v1/chat/completions",
                         [{"role": "developer", "content": content}, {"role": "user", "content": "U"}])
    as_system = _chat(server, monkeypatch, "/v1/chat/completions",
                      [{"role": "system", "content": content}, {"role": "user", "content": "U"}])
    assert as_developer["system"] == expected
    assert {k: v for k, v in as_developer.items() if k != "convert"} == \
           {k: v for k, v in as_system.items() if k != "convert"}


def test_api_chat_keeps_a_developer_message_as_it_is(server, monkeypatch):
    handler = _chat(server, monkeypatch, "/api/chat",
                    [{"role": "developer", "content": "D"}, {"role": "user", "content": "U"}])
    assert handler["system"] == ""
    assert handler["messages"] == [{"role": "developer", "content": "D"}, {"role": "user", "content": "U"}]
