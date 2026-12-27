"""The `suffix` of a request (Ollama server/routes.go, GenerateHandler; server/images.go, CheckCapabilities)."""
import json

import pytest

from test_empty_prompt import LOADED, MODEL, UNLOADED, _client
from test_gguf_generate_embed import LlamaServerAnswer, _completion

ROUTES = ["/api/generate", "/v1/completions"]
INSERT = f"{MODEL} does not support insert"


@pytest.fixture
def ask(monkeypatch, tmp_path):
    client = _client(monkeypatch, tmp_path)
    (tmp_path / MODEL / "chat.rkllm").write_bytes(b"")
    return client


def _error(path, message, param):
    return {"error": message if path.startswith("/api/") else
            {"message": message, "type": "invalid_request_error", "param": param, "code": None}}


@pytest.mark.parametrize("path", ROUTES)
def test_a_suffix_is_refused_before_the_load(ask, path):
    for body in ({"prompt": "P"}, {"prompt": "P", "stream": True}, {"prompt": "P", "raw": True}, {},
                 {"prompt": "P", "model": f"library/{MODEL}"}, {"prompt": "P", "options": {"num_ctx": "x"}}):
        status, text = ask(path, {"suffix": " ", **body})
        assert (body, status, json.loads(text)) == (body, 400, _error(path, INSERT, "suffix"))
    for suffix in (5, False, ["S"], {}):
        status, text = ask(path, {"prompt": "P", "suffix": suffix})
        assert (suffix, status, json.loads(text)) == (suffix, 400, _error(path, "suffix must be a string", "suffix"))
    assert ask.manager.events == []


@pytest.mark.parametrize("path", ROUTES)
def test_an_empty_suffix_has_no_effect(ask, path):
    for suffix in ("", None):
        ask.manager.events.clear()
        assert (suffix, ask(path, {"suffix": suffix})[0], ask.manager.events) == (suffix, 200, LOADED)


def test_the_checks_that_ollama_makes_first_win_over_the_suffix(ask, tmp_path):
    def answer(body):
        status, text = ask("/api/generate", {"prompt": "P", "suffix": "S", **body})
        return status, json.loads(text).get("error")

    assert answer({"prompt": "", "keep_alive": 0}) == (200, None)
    assert ask.manager.events == UNLOADED
    assert answer({"raw": True, "system": "S"}) == (400, "raw mode does not support template, system, or context")

    (tmp_path / MODEL / "tokenizer").mkdir()
    (tmp_path / MODEL / "tokenizer" / "chat_template.jinja").write_text("{{ messages }}")
    assert answer({"think": True}) == (400, f'"{MODEL}" does not support thinking')

    (tmp_path / MODEL / "chat.rkllm").rename(tmp_path / MODEL / "voice.rknn")
    assert answer({}) == (400, f'"{MODEL}" does not support generate')
    assert ask.manager.events == UNLOADED


def test_a_missing_model_folder_goes_to_the_load(ask):
    for path in ROUTES:
        ask.manager.events.clear()
        ask(path, {"model": "missing", "suffix": "S"})
        assert (path, ask.manager.events) == (path, [("load", "missing"), ("end", "missing")])


@pytest.mark.parametrize("path", ROUTES)
def test_a_gguf_request_is_not_refused_for_its_suffix(monkeypatch, tmp_path, path):
    ask = _client(monkeypatch, tmp_path, gguf=True)
    (tmp_path / MODEL / "chat.rkllm").write_bytes(b"")
    sent = []

    def post(url, json, **kwargs):
        sent.append(json.get("suffix"))
        return LlamaServerAnswer(_completion(content="A"))

    monkeypatch.setattr(ask.server.requests, "post", post)
    for suffix in ("S", 5):
        for body in ({}, {"prompt": "P", "stream": False}):
            ask.manager.events.clear()
            assert (suffix, body, ask(path, {"suffix": suffix, **body})[0], ask.manager.events) == (suffix, body, 200, LOADED)
    # Only the requests with a prompt reach llama-server, and /api/generate leaves the field out
    assert sent == ([None, None] if path == "/api/generate" else ["S", 5])
