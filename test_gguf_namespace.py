"""A namespace in front of the name of a .gguf model, through the real routes, the real proxy and the real
file lookups of model_utils.py."""
import importlib.util
import json

import pytest

from test_gguf_generate_embed import BASE_URL, LlamaServerAnswer, _chunk, _completion, _embeddings, proxy
from test_gguf_proxy_busy import PORT, FakeRequest
from test_model_path_containment_reads import MODEL_ROUTES
from test_worker_pipe_guard import SRC

ROUTE_OF = {path: route for route, path, _ in MODEL_ROUTES}
UPSTREAM = {"/v1/completions": "/v1/completions", "/api/embed": "/v1/embeddings",
            "/api/embeddings": "/v1/embeddings", "/v1/embeddings": "/v1/embeddings"}


@pytest.fixture
def ask(proxy, monkeypatch, tmp_path):
    (tmp_path / "m").mkdir()
    (tmp_path / "m" / "weights.gguf").write_bytes(b"")
    spec = importlib.util.spec_from_file_location("_test_gguf_namespace_model_utils",
                                                  str(SRC / "rkllama" / "api" / "model_utils.py"))
    model_utils = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model_utils)
    for name in ("is_gguf_model", "get_gguf_model_path"):
        monkeypatch.setattr(proxy.server, name, getattr(model_utils, name))
    proxy.manager.workers.clear()
    proxy.manager.add_loaded_worker("m", PORT)

    def call(path, body):
        def fake_post(url, json=None, **kwargs):
            proxy.sent.append((url, json))
            return LlamaServerAnswer(_embeddings([1.0]) if url.endswith("/embeddings") else _completion(content="hi"),
                                     chunks=[_chunk(content="hi"), _chunk("stop")])

        monkeypatch.setattr(proxy.server.requests, "post", fake_post)
        monkeypatch.setattr(proxy.server, "request", FakeRequest(path, {"model": "library/m", "stream": False, **body}))
        answer = getattr(proxy.server, ROUTE_OF[path])()
        if body.get("stream"):
            return [json.loads(line) for line in answer.response]
        content, status = answer
        assert status == 200
        return content

    return call


@pytest.mark.parametrize("path, body", [r[1:] for r in MODEL_ROUTES], ids=[r[1] for r in MODEL_ROUTES])
def test_a_namespaced_gguf_model_is_proxied_as_the_model(ask, proxy, path, body):
    content = ask(path, body)

    sent = [(url, sent_body["model"]) for url, sent_body in proxy.sent]
    assert sent == [(BASE_URL + UPSTREAM.get(path, "/v1/chat/completions"), "m")]
    assert (proxy.manager.begin_calls, proxy.manager.busy) == (1, {"m": 0})
    if path in ("/api/generate", "/api/chat", "/api/embed"):
        assert content["model"] == "m"


@pytest.mark.parametrize("path, body", [("/api/generate", {"prompt": "Hi"}), ("/api/chat", {"messages": [{"role": "user", "content": "Hi"}]})])
def test_each_line_of_a_stream_has_the_name_without_the_namespace(ask, path, body):
    lines = ask(path, {**body, "stream": True})

    assert lines[-1]["done"] is True
    assert {line["model"] for line in lines} == {"m"}


@pytest.mark.parametrize("path", ["/api/generate", "/api/chat", "/api/embed", "/api/embeddings"])
def test_a_load_request_with_a_namespace_loads_the_model(ask, proxy, path):
    content = ask(path, {})

    assert proxy.sent == []
    assert (proxy.manager.begin_calls, proxy.manager.busy) == (1, {"m": 0})
    if path != "/api/embeddings":
        assert content["model"] == "m"


@pytest.mark.parametrize("path", ["/api/generate", "/api/chat"])
def test_a_zero_keep_alive_with_a_namespace_unloads_the_model(ask, proxy, path):
    unloads = []
    proxy.manager.unload_when_idle = lambda model_name, reason: unloads.append(model_name)

    content = ask(path, {"keep_alive": 0})

    assert unloads == ["m"]
    assert json.loads(content.response)["model"] == "m"
    assert (proxy.sent, proxy.manager.begin_calls) == ([], 0)
