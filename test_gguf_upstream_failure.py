"""A llama-server that sends nothing for too long during a request of the .gguf proxy."""
import json
import socket
import sys
import threading
import types

import pytest
import requests

from test_gguf_generate_embed import proxy  # noqa: F401
from test_gguf_proxy_busy import MODEL, FakeRequest
from test_tool_calls import _server_utils

HEADERS = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n"
CHUNK = {"model": "m", "created": 1, "choices": [{"index": 0, "delta": {"content": "Hel"}, "finish_reason": None}]}
EVENT = f"data: {json.dumps(CHUNK)}\n\n".encode()
STARTED_ANSWER = HEADERS + b"%x\r\n%s\r\n" % (len(EVENT), EVENT)


@pytest.fixture
def gguf(monkeypatch, request):
    """``gguf.ask(path, stream)`` returns the answer of the proxy, or the (response, status) of its
    ApiError. ``gguf.upstream(data)`` starts a llama-server that sends ``data`` for a request and then
    nothing more. ``gguf.settings`` has the time limit."""
    server_utils = _server_utils(monkeypatch, [])
    proxy = request.getfixturevalue("proxy")
    server = proxy.server
    monkeypatch.setattr(server_utils, "ApiError", server.ApiError)
    monkeypatch.setattr(sys.modules["rkllama.api.server_utils"], "worker_timeout_error",
                        server_utils.worker_timeout_error, raising=False)
    settings = {"max_seconds_waiting_worker_response": 1}
    real_get = server.rkllama.config.get
    monkeypatch.setattr(server.rkllama.config, "get",
                        lambda section, key, *args: settings[key] if key in settings else real_get(section, key, *args))
    sockets, threads = [], []

    def upstream(data):
        listener = socket.create_server(("127.0.0.1", 0))
        sockets.append(listener)

        def answer():
            client, _ = listener.accept()
            sockets.append(client)
            received = b""
            while not received.endswith(b"}"):   # the end of the JSON body
                received += client.recv(65536)
            client.sendall(data)

        threads.append(threading.Thread(target=answer, daemon=True))
        threads[-1].start()
        proxy.manager.add_loaded_worker(MODEL, listener.getsockname()[1])

    def ask(path, stream, content="Why?"):
        body = {"model": MODEL, "stream": stream, "messages": [{"role": "user", "content": content}]}
        monkeypatch.setattr(server, "request", FakeRequest(path, body))
        try:
            return server.forward_request_to_llama_cpp_worker(server.request)
        except server.ApiError as error:
            return server.handle_api_error(error)

    yield types.SimpleNamespace(ask=ask, upstream=upstream, settings=settings, manager=proxy.manager, server=server)
    for thread in threads:
        thread.join(5)
    for sock in sockets:
        sock.close()


def _timeout_text(seconds):
    return f"The worker of model '{MODEL}' did not answer within {seconds} seconds"


def _assert_504(answer, path, seconds):
    response, status = answer
    error = json.loads(response.response)["error"]
    if path.startswith("/v1/"):
        assert (error["type"], error["param"], error["code"]) == ("api_error", None, "timeout")
        error = error["message"]
    assert (status, response.headers) == (504, {"x-should-retry": "false"})
    assert error.startswith(_timeout_text(seconds))


def test_a_llama_server_that_does_not_read_the_request_is_504(gguf):
    """The body is larger than the socket buffers, so the timeout comes while requests sends it."""
    gguf.settings["max_seconds_waiting_worker_response"] = 1
    with socket.create_server(("127.0.0.1", 0)) as listener:
        gguf.manager.add_loaded_worker(MODEL, listener.getsockname()[1])
        _assert_504(gguf.ask("/api/chat", stream=False, content="x" * 20_000_000), "/api/chat", 1)
    assert gguf.manager.busy == {MODEL: 0}


@pytest.mark.parametrize("path", ["/api/chat", "/v1/chat/completions"])
@pytest.mark.parametrize("stream", [False, True], ids=["non-stream", "stream"])
def test_the_limit_is_the_setting_and_a_timeout_is_504(gguf, monkeypatch, path, stream):
    gguf.settings["max_seconds_waiting_worker_response"] = "7"
    gguf.manager.add_loaded_worker(MODEL, 1)
    limits = []

    def time_out(url, timeout=None, **kwargs):
        limits.append(timeout)
        raise requests.ReadTimeout("secret")

    monkeypatch.setattr(gguf.server.requests, "post", time_out)
    _assert_504(gguf.ask(path, stream), path, 7)
    assert limits == [7]
    assert gguf.manager.busy == {MODEL: 0}


@pytest.mark.parametrize("data", [b"", STARTED_ANSWER], ids=["before-the-headers", "after-the-headers"])
def test_a_silent_llama_server_is_504(gguf, data):
    """requests raises another exception for each of the two cases."""
    gguf.upstream(data)
    _assert_504(gguf.ask("/v1/chat/completions", stream=False), "/v1/chat/completions", 1)
    assert gguf.manager.busy == {MODEL: 0}


def test_a_timeout_in_a_running_stream_ends_it_with_an_error_line(gguf):
    gguf.upstream(STARTED_ANSWER)
    first, last = [json.loads(line) for line in gguf.ask("/api/chat", stream=True).response]
    assert first["message"]["content"] == "Hel"
    assert list(last) == ["error"] and last["error"].startswith(_timeout_text(1))
    assert gguf.manager.busy == {MODEL: 0}
