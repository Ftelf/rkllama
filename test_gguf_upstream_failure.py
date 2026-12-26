"""A llama-server that sends nothing for too long, or that breaks the connection, during a request of the
.gguf proxy."""
import json
import socket
import subprocess
import sys
import threading
import types

import pytest
import requests

from test_dead_worker import env
from test_gguf_generate_embed import proxy
from test_gguf_proxy_busy import INTERNAL_ERROR, MODEL, FakeRequest
from test_tool_calls import _server_utils

HEADERS = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n"
CHUNK = {"model": "m", "created": 1, "choices": [{"index": 0, "delta": {"content": "Hel"}, "finish_reason": None}]}
EVENT = f"data: {json.dumps(CHUNK)}\n\n".encode()
STARTED_ANSWER = HEADERS + b"%x\r\n%s\r\n" % (len(EVENT), EVENT)


@pytest.fixture
def gguf(monkeypatch, request):
    """``gguf.ask(path, stream, content)`` returns the answer of the proxy, or the (response, status) of its
    ApiError. ``gguf.upstream(data, close)`` starts a llama-server that sends ``data`` for a request.
    Then it sends nothing more for some seconds, or closes the connection. With None as ``data``, it does
    not read the request. It returns the Worker object.
    ``gguf.settings`` has the time limit."""
    server_utils = _server_utils(monkeypatch, [])
    proxy = request.getfixturevalue("proxy")
    server = proxy.server
    monkeypatch.setattr(server_utils, "ApiError", server.ApiError)
    monkeypatch.setattr(sys.modules["rkllama.api.server_utils"], "worker_timeout_error",
                        server_utils.worker_timeout_error, raising=False)
    settings = {"max_seconds_waiting_worker_response": 10}
    real_get = server.rkllama.config.get
    monkeypatch.setattr(server.rkllama.config, "get",
                        lambda section, key, *args: settings[key] if key in settings else real_get(section, key, *args))
    threads = []
    stop = threading.Event()

    def add_worker(port):
        proxy.manager.add_loaded_worker(MODEL, port)
        proxy.manager.workers[MODEL].pipe_closed_without_result = False
        return proxy.manager.workers[MODEL]

    def upstream(data, close=False):
        listener = socket.create_server(("127.0.0.1", 0))
        listener.settimeout(5)

        def answer():
            with listener:
                client, _ = listener.accept()
            with client:
                client.settimeout(5)
                if data is not None:
                    received = b""
                    while not received.endswith(b"}"):   # the end of the JSON body
                        part = client.recv(65536)
                        if not part:
                            return
                        received += part
                    client.sendall(data)
                if not close:
                    stop.wait(5)

        threads.append(threading.Thread(target=answer, daemon=True))
        threads[-1].start()
        return add_worker(listener.getsockname()[1])

    def ask(path, stream, content="Why?"):
        body = {"model": MODEL, "stream": stream, "messages": [{"role": "user", "content": content}]}
        monkeypatch.setattr(server, "request", FakeRequest(path, body))
        try:
            return server.forward_request_to_llama_cpp_worker(server.request)
        except server.ApiError as error:
            return server.handle_api_error(error)

    yield types.SimpleNamespace(ask=ask, add_worker=add_worker, upstream=upstream, settings=settings, manager=proxy.manager, server=server)
    stop.set()
    for thread in threads:
        thread.join(10)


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
    worker = gguf.upstream(None)
    _assert_504(gguf.ask("/api/chat", stream=False, content="x" * 20_000_000), "/api/chat", 1)
    assert gguf.manager.busy == {MODEL: 0}
    assert worker.pipe_closed_without_result is False


@pytest.mark.parametrize("path", ["/api/chat", "/v1/chat/completions"])
@pytest.mark.parametrize("stream, error", [(False, requests.ReadTimeout), (True, requests.ConnectTimeout)],
                         ids=["non-stream", "stream"])
def test_the_limit_is_the_setting_and_a_timeout_is_504(gguf, monkeypatch, path, stream, error):
    gguf.settings["max_seconds_waiting_worker_response"] = "7"
    worker = gguf.add_worker(1)
    limits = []

    def time_out(url, timeout=None, **kwargs):
        limits.append(timeout)
        raise error("secret")

    monkeypatch.setattr(gguf.server.requests, "post", time_out)
    _assert_504(gguf.ask(path, stream), path, 7)
    assert limits == [7]
    assert gguf.manager.busy == {MODEL: 0}
    assert worker.pipe_closed_without_result is False


@pytest.mark.parametrize("data", [b"", STARTED_ANSWER], ids=["before-the-headers", "after-the-headers"])
def test_a_silent_llama_server_is_504(gguf, data):
    """requests raises another exception for each of the two cases."""
    gguf.settings["max_seconds_waiting_worker_response"] = 1
    worker = gguf.upstream(data)
    _assert_504(gguf.ask("/v1/chat/completions", stream=False), "/v1/chat/completions", 1)
    assert gguf.manager.busy == {MODEL: 0}
    assert worker.pipe_closed_without_result is False


def test_a_timeout_in_a_running_stream_ends_it_with_an_error_line(gguf, monkeypatch):
    """The start of the stream has the full limit of 10 s. Only the wait after it is short."""
    post = requests.post

    def post_then_shorten(*args, **kwargs):
        response = post(*args, **kwargs)
        response.raw.connection.sock.settimeout(1)
        return response

    monkeypatch.setattr(gguf.server.requests, "post", post_then_shorten)
    worker = gguf.upstream(STARTED_ANSWER)
    first, last = [json.loads(line) for line in gguf.ask("/api/chat", stream=True).response]
    assert first["message"]["content"] == "Hel"
    assert list(last) == ["error"] and last["error"].startswith(_timeout_text(10))
    assert gguf.manager.busy == {MODEL: 0}
    assert worker.pipe_closed_without_result is False


def _assert_500(answer):
    response, status = answer
    assert (json.loads(response.response), status) == ({"error": INTERNAL_ERROR}, 500)


def test_a_refused_connection_flags_the_worker(gguf):
    with socket.create_server(("127.0.0.1", 0)) as closed:
        port = closed.getsockname()[1]
    worker = gguf.add_worker(port)
    _assert_500(gguf.ask("/api/chat", stream=False))
    assert worker.pipe_closed_without_result is True
    assert gguf.manager.busy == {MODEL: 0}


@pytest.mark.parametrize("data", [b"", STARTED_ANSWER], ids=["before-the-headers", "after-the-headers"])
def test_a_broken_connection_flags_the_worker(gguf, data):
    worker = gguf.upstream(data, close=True)
    _assert_500(gguf.ask("/api/chat", stream=False))
    assert worker.pipe_closed_without_result is True


def test_a_broken_stream_flags_the_worker_of_the_request_and_not_a_new_one(gguf):
    worker = gguf.upstream(STARTED_ANSWER, close=True)
    lines = gguf.ask("/api/chat", stream=True).response
    assert json.loads(next(lines))["message"]["content"] == "Hel"
    replacement = gguf.add_worker(1)

    # The flag is set before the client can react to the error line
    assert json.loads(next(lines)) == {"error": INTERNAL_ERROR}
    assert (worker.pipe_closed_without_result, replacement.pipe_closed_without_result) == (True, False)
    assert list(lines) == []


def test_an_answer_that_is_not_json_does_not_flag_the_worker(gguf):
    worker = gguf.upstream(b"HTTP/1.1 200 OK\r\nContent-Length: 1\r\n\r\nx")
    _assert_500(gguf.ask("/api/chat", stream=False))
    assert worker.pipe_closed_without_result is False


def test_the_request_after_a_broken_connection_loads_the_model_once(env, gguf, monkeypatch):
    """With the real WorkerManager. The old process ends only when the manager waits for it, so it still
    runs when the second request comes."""
    worker_mod, manager = env.worker_mod, env.manager
    monkeypatch.setattr(worker_mod, "get_model_size", lambda name: 0)
    monkeypatch.setattr(worker_mod, "is_gguf_model", lambda name: True)
    monkeypatch.setattr(gguf.server.variables, "worker_manager_rkllm", manager)
    process = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE)
    real_wait = worker_mod._wait_for_exit

    def end_and_wait(is_alive, timeout):
        assert is_alive()
        process.stdin.close()
        return real_wait(is_alive, 10)

    monkeypatch.setattr(worker_mod, "_wait_for_exit", end_and_wait)

    def register(answer, close, process):
        port = gguf.upstream(answer, close).worker_model_info.llama_cpp_port
        worker = manager.workers[MODEL] = worker_mod.Worker(MODEL, 1)
        worker.worker_model_info.llama_cpp_port = port
        worker.process = process

    returncodes = []

    def loader(model_name, options):
        returncodes.append(process.returncode)
        register(b'HTTP/1.1 200 OK\r\nContent-Length: 15\r\n\r\n{"choices": []}', False, None)

    manager.set_model_loader(loader)
    try:
        register(b"", True, process)
        response, status = gguf.ask("/v1/chat/completions", stream=False)
        assert (status, returncodes) == (500, [])
        assert gguf.ask("/v1/chat/completions", stream=False) == ({"choices": []}, 200)
        assert returncodes == [0], "the model was not loaded once, after the exit of the old process"
        assert not manager.is_busy(MODEL)
    finally:
        process.kill()
        process.wait()
