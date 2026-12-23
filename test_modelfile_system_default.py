"""The SYSTEM line of the Modelfile is the default system prompt. An empty `system` of /api/generate
does not replace it. On the chat routes, a system message at the start replaces it, also an empty one
(Ollama server/routes.go, GenerateHandler and chatMessagesForRequest). The `system` field of /api/chat
is an extension of rkllama."""
import json

import pytest

from test_api_errors import _model_route_spied
from test_gguf_proxy_busy import FakeManager, FakeRequest, _load_server

MODEL = "m"
DEFAULT = "Answer only in French."
GENERATE_PATHS = ["/api/generate", "/v1/completions"]
CHAT_PATHS = ["/api/chat", "/v1/chat/completions"]
USER = {"role": "user", "content": "U"}


@pytest.fixture
def server(monkeypatch, tmp_path):
    return _load_server(monkeypatch, tmp_path, FakeManager())


def _write_modelfile(server, tmp_path, system_line):
    server.create_modelfile("org/m", "m.rkllm", MODEL)
    modelfile = tmp_path / MODEL / "Modelfile"
    text = modelfile.read_text()
    assert 'SYSTEM=""' in text
    modelfile.write_text(text.replace('SYSTEM=""', system_line))


def _modelfile(server, tmp_path, kind):
    if kind == "none":
        (tmp_path / MODEL).mkdir()
        return
    _write_modelfile(server, tmp_path, {"default": f'SYSTEM="{DEFAULT}"', "empty": 'SYSTEM=""', "no-line": ""}[kind])


def _modelfile_replace(server, tmp_path, kind):
    (tmp_path / MODEL).rmdir()
    _modelfile(server, tmp_path, kind)


def _handler_kwargs(server, monkeypatch, path, body):
    route, handler_name = (("generate_ollama", "GenerateEndpointHandler") if path in GENERATE_PATHS
                           else ("chat_ollama", "ChatEndpointHandler"))
    calls = _model_route_spied(server, monkeypatch, route, handler_name, path, {"model": MODEL, **body})
    getattr(server, route)()
    assert len(calls["handler"]) == 1
    # convert is a new lambda for each request, so it cannot be compared
    return {k: v for k, v in calls["handler"][0].items() if k != "convert"}


@pytest.mark.parametrize("path", GENERATE_PATHS)
def test_generate_without_system_uses_the_modelfile_system(server, monkeypatch, tmp_path, path):
    _modelfile(server, tmp_path, "default")
    handler = _handler_kwargs(server, monkeypatch, path, {"prompt": "P"})
    assert handler["system"] == DEFAULT


@pytest.mark.parametrize("system", ["", None], ids=["empty", "null"])
def test_api_generate_with_an_empty_system_uses_the_modelfile_system(server, monkeypatch, tmp_path, system):
    _modelfile(server, tmp_path, "default")
    handler = _handler_kwargs(server, monkeypatch, "/api/generate", {"prompt": "P", "system": system})
    assert handler["system"] == DEFAULT


def test_api_generate_request_system_overrides_the_modelfile(server, monkeypatch, tmp_path):
    _modelfile(server, tmp_path, "default")
    handler = _handler_kwargs(server, monkeypatch, "/api/generate", {"prompt": "P", "system": "Y"})
    assert handler["system"] == "Y"


def test_generate_reads_the_modelfile_of_the_name_without_namespace(server, monkeypatch, tmp_path):
    _modelfile(server, tmp_path, "default")
    calls = _model_route_spied(server, monkeypatch, "generate_ollama", "GenerateEndpointHandler",
                               "/api/generate", {"model": f"ns/{MODEL}", "prompt": "P"})
    server.generate_ollama()
    assert calls["handler"][0]["system"] == DEFAULT


@pytest.mark.parametrize("kind", ["empty", "no-line"])
@pytest.mark.parametrize("body", [{"prompt": "P"}, {"prompt": "P", "system": None}, {"prompt": "P", "system": "Y"}],
                         ids=["no-system", "null-system", "system"])
@pytest.mark.parametrize("path", GENERATE_PATHS)
def test_generate_without_a_modelfile_system_is_unchanged(server, monkeypatch, tmp_path, path, body, kind):
    """The converter of /v1/completions drops the `system` of the request."""
    _modelfile(server, tmp_path, "none")
    without_modelfile = _handler_kwargs(server, monkeypatch, path, body)
    assert without_modelfile["system"] == (body.get("system", "") if path == "/api/generate" else "")
    _modelfile_replace(server, tmp_path, kind)
    assert _handler_kwargs(server, monkeypatch, path, body) == without_modelfile


@pytest.mark.parametrize("path", CHAT_PATHS)
def test_chat_without_a_system_message_uses_the_modelfile_system(server, monkeypatch, tmp_path, path):
    _modelfile(server, tmp_path, "default")
    handler = _handler_kwargs(server, monkeypatch, path, {"messages": [USER]})
    assert handler["system"] == DEFAULT
    assert handler["messages"] == [USER]


@pytest.mark.parametrize("content", ["Z", ""], ids=["system", "empty-system"])
@pytest.mark.parametrize("path", CHAT_PATHS)
def test_chat_leading_system_message_suppresses_the_modelfile_system(server, monkeypatch, tmp_path, path, content):
    _modelfile(server, tmp_path, "default")
    handler = _handler_kwargs(server, monkeypatch, path,
                              {"messages": [{"role": "system", "content": content}, USER]})
    assert handler["system"] == content
    assert handler["messages"] == [USER]


def test_v1_chat_leading_developer_message_suppresses_the_modelfile_system(server, monkeypatch, tmp_path):
    _modelfile(server, tmp_path, "default")
    handler = _handler_kwargs(server, monkeypatch, "/v1/chat/completions",
                              {"messages": [{"role": "developer", "content": "D"}, USER]})
    assert handler["system"] == "D"
    assert handler["messages"] == [USER]


@pytest.mark.parametrize("field", ["", None], ids=["empty", "null"])
def test_an_empty_system_field_of_api_chat_keeps_the_modelfile_system(server, monkeypatch, tmp_path, field):
    _modelfile(server, tmp_path, "default")
    handler = _handler_kwargs(server, monkeypatch, "/api/chat", {"messages": [USER], "system": field})
    assert handler["system"] == DEFAULT


def test_api_chat_system_field_overrides_the_modelfile_system(server, monkeypatch, tmp_path):
    _modelfile(server, tmp_path, "default")
    handler = _handler_kwargs(server, monkeypatch, "/api/chat", {"messages": [USER], "system": "Y"})
    assert handler["system"] == "Y"
    assert handler["messages"] == [USER]


@pytest.mark.parametrize("kind", ["empty", "no-line"])
@pytest.mark.parametrize("field", [{}, {"system": None}], ids=["no-field", "null-field"])
@pytest.mark.parametrize("leading", [None, "Z", ""], ids=["no-system", "system", "empty-system"])
@pytest.mark.parametrize("path", CHAT_PATHS)
def test_chat_without_a_modelfile_system_is_unchanged(server, monkeypatch, tmp_path, path, leading, field, kind):
    """The converter of /v1/chat/completions drops the `system` field of the request."""
    messages = [USER] if leading is None else [{"role": "system", "content": leading}, USER]
    body = {"messages": messages, **field}
    _modelfile(server, tmp_path, "none")
    without_modelfile = _handler_kwargs(server, monkeypatch, path, body)
    if leading is not None:
        expected_system = leading
    else:
        expected_system = field.get("system", "") if path == "/api/chat" else ""
    assert without_modelfile["system"] == expected_system
    assert without_modelfile["messages"] == [USER]
    _modelfile_replace(server, tmp_path, kind)
    assert _handler_kwargs(server, monkeypatch, path, body) == without_modelfile


@pytest.mark.parametrize("line, expected", [
    ('SYSTEM="  padded  "', "padded"),
    ('SYSTEM="line 1\nline 2"', "line 1\nline 2"),
    ('SYSTEM="line 1 \\"a\\"\nTOP_K=1\nline 3"', 'line 1 "a"\nTOP_K=1\nline 3'),
    ('SYSTEM="say \\"hi\\" first"', 'say "hi" first'),
    ('SYSTEM="say "hi" first"', 'say "hi" first'),
    ("SYSTEM='text'", "text"),
    ("SYSTEM = text", "text"),
    ('#SYSTEM="old"\nSYSTEM="new"', "new"),
    ('SYSTEM="old"\nSYSTEM="new"', "new"),
    ('#SYSTEM="old"', ""),
], ids=["padded", "multi-line", "multi-line-with-quotes", "escaped-quotes", "quotes", "single-quoted", "plain",
        "comment-before", "last-line-wins", "only-a-comment"])
def test_routes_use_the_system_value_api_show_reports(server, monkeypatch, tmp_path, line, expected):
    _write_modelfile(server, tmp_path, line)
    (tmp_path / MODEL / "m.rkllm").write_bytes(b"\0" * 16)
    monkeypatch.setattr(server, "find_rkllm_model_name", lambda model_dir: None)
    monkeypatch.setattr(server, "extract_model_details", lambda model_file: {})
    monkeypatch.setattr(server, "get_huggingface_model_info", lambda repo: None)
    monkeypatch.setattr(server, "modelfile_context_length", lambda model_name, models_dir: 2048)
    monkeypatch.setattr(server, "request", FakeRequest("/api/show", {"model": MODEL}))
    response, status = server.show_model_info()
    assert status == 200
    shown = json.loads(response.response)
    assert shown["system"] == expected
    assert (f'SYSTEM """{expected}"""\n' in shown["modelfile"]) == bool(expected)

    assert _handler_kwargs(server, monkeypatch, "/api/generate", {"prompt": "P"})["system"] == expected
    assert _handler_kwargs(server, monkeypatch, "/api/chat", {"messages": [USER]})["system"] == expected
