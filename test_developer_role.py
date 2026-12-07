"""
Off-device tests for issue #169: a `developer` message on /v1/chat/completions is a system message.

OpenAI docs/specs openai openapi.yaml ``ChatCompletionRequestDeveloperMessage``: "With o1 models
and newer, `developer` messages replace the previous `system` messages"; its content is a string
or a list of text parts. The chat route of server.py takes only `role == 'system'` out of the
messages as the system prompt, so the /v1 converter (format_utils.openai_to_ollama_chat_request)
renames `developer` to `system`. The Ollama docs define no `developer` role: /api/chat is unchanged.

The route runs on the stubbed-import harness of test_api_errors.py with the REAL /v1 converters
and a spy endpoint handler.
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


@pytest.mark.parametrize("content", ["D", TEXT_PARTS], ids=["string", "text-parts"])
def test_v1_developer_message_is_handled_like_a_system_message(server, monkeypatch, content):
    """Whatever the route does with a system message's content (string or list of text parts),
    it does the same with a developer message's."""
    as_developer = _chat(server, monkeypatch, "/v1/chat/completions",
                         [{"role": "developer", "content": content}, {"role": "user", "content": "U"}])
    as_system = _chat(server, monkeypatch, "/v1/chat/completions",
                      [{"role": "system", "content": content}, {"role": "user", "content": "U"}])
    assert as_developer["system"] == content
    assert {k: v for k, v in as_developer.items() if k != "convert"} == \
           {k: v for k, v in as_system.items() if k != "convert"}


def test_api_chat_keeps_a_developer_message_as_it_is(server, monkeypatch):
    """Control: /api/chat does not rename the role; the message reaches the handler unchanged."""
    handler = _chat(server, monkeypatch, "/api/chat",
                    [{"role": "developer", "content": "D"}, {"role": "user", "content": "U"}])
    assert handler["system"] == ""
    assert handler["messages"] == [{"role": "developer", "content": "D"}, {"role": "user", "content": "U"}]
