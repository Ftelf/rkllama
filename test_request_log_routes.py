"""The start and the end line of the requests that go to llama-server and to the audio and image handlers."""
import json
import logging
import threading

import pytest
import requests
from urllib3.exceptions import ReadTimeoutError

from test_dead_worker import env  # noqa: F401 (fixture)
from test_gguf_generate_embed import LlamaServerAnswer, _completion, _chunk, _embeddings, proxy  # noqa: F401 (fixture)
from test_gguf_proxy_busy import MODEL, FakeLlamaServerResponse, FakeRequest
from test_gguf_upstream_failure import gguf  # noqa: F401 (fixture)
from test_image_generation import generate  # noqa: F401 (fixture)
from test_model_path_containment import manager, server, tree  # noqa: F401 (fixtures)
from test_model_path_containment_reads import RKNN_ROUTES, _call, _rknn_request, rknn_handlers  # noqa: F401 (fixture)
from test_request_log import one_start_and_one_end, request_lines
from test_tool_calls import _server_utils

SECRET = "secret"
CHAT = {"messages": [{"role": "user", "content": SECRET}]}
CHAT_PATHS = ["/api/chat", "/v1/chat/completions"]
DONE = b"data: [DONE]"
USAGE = {"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 2}}


def _lines(*chunks):
    return [f"data: {json.dumps(chunk)}".encode() for chunk in chunks]


STARTED = _lines(_chunk(content=SECRET))
COMPLETE = STARTED + _lines(_chunk("stop"), USAGE)


@pytest.fixture
def ask(gguf, monkeypatch, caplog):  # noqa: F811
    """Sends a request through the .gguf proxy. ``answer`` is what requests.post returns or raises."""
    caplog.set_level(logging.INFO, logger="rkllama.request")

    def call(path, body, answer):
        def post(url, **kwargs):
            if isinstance(answer, Exception):
                raise answer
            return answer

        monkeypatch.setattr(gguf.server.requests, "post", post)
        return gguf.server.forward_request_to_llama_cpp_worker(FakeRequest(path, {"model": MODEL, **body}))

    gguf.add_worker(1)
    call.server, call.manager = gguf.server, gguf.manager
    return call


def _ends(caplog):
    return [line for line in request_lines(caplog) if " end " in line]


@pytest.mark.parametrize("path, body, answer, endpoint, tokens", [
    ("/api/chat", CHAT, _completion(content=SECRET), "chat", "2"),
    ("/api/generate", {"prompt": SECRET}, _completion(content=SECRET), "generate", "2"),
    ("/api/embed", {"input": SECRET}, _embeddings([1.0]), "embed", "5"),
    ("/api/embeddings", {"prompt": SECRET}, _embeddings([1.0]), "embed", "5"),
    ("/v1/chat/completions", CHAT, _completion(content=SECRET), "chat", "2"),
    ("/v1/completions", {"prompt": SECRET}, _completion(content=SECRET), "generate", "2"),
    ("/v1/embeddings", {"input": SECRET}, _embeddings([1.0]), "embed", "5"),
    ("/api/chat", CHAT, {"choices": []}, "chat", "-"),
], ids=lambda value: value if isinstance(value, str) else "")
def test_a_non_stream_gguf_answer_is_one_finished_pair(ask, caplog, path, body, answer, endpoint, tokens):
    ask(path, {**body, "stream": False}, LlamaServerAnswer(answer))
    start, end = one_start_and_one_end(caplog)
    assert (start["endpoint"], start["model"]) == (endpoint, MODEL)
    assert start["api"] == ("openai" if path.startswith("/v1/") else "ollama")
    assert (end["outcome"], end["tokens"]) == ("finished", tokens)


@pytest.mark.parametrize("path", CHAT_PATHS)
@pytest.mark.parametrize("last", [[DONE], []], ids=["done", "without-done"])
def test_a_gguf_stream_is_one_finished_pair_that_ends_with_the_stream(ask, caplog, path, last):
    stream = ask(path, {**CHAT, "stream": True}, FakeLlamaServerResponse(COMPLETE + last)).response
    next(stream)
    assert _ends(caplog) == []
    list(stream)
    start, end = one_start_and_one_end(caplog)
    assert (start["endpoint"], end["outcome"], end["tokens"]) == ("chat", "finished", "2")


@pytest.mark.parametrize("path, last_line", [("/api/chat", '"done": true'), ("/v1/chat/completions", "data: [DONE]")],
                         ids=CHAT_PATHS)
def test_a_client_that_closes_a_gguf_stream_at_its_last_line_got_the_whole_answer(ask, caplog, path, last_line):
    stream = ask(path, {**CHAT, "stream": True}, FakeLlamaServerResponse([*COMPLETE, DONE])).response
    while last_line not in next(stream):
        pass
    stream.close()
    assert one_start_and_one_end(caplog)[1]["outcome"] == "finished"


@pytest.mark.parametrize("path", CHAT_PATHS)
def test_a_client_that_leaves_a_gguf_stream_is_client_gone(ask, caplog, path):
    chunk = _lines(_chunk(content='{"done": true} data: [DONE]'))
    stream = ask(path, {**CHAT, "stream": True}, FakeLlamaServerResponse([*chunk, *COMPLETE, DONE])).response
    next(stream)
    stream.close()
    assert one_start_and_one_end(caplog)[1]["outcome"] == "client gone"
    assert ask.manager.busy == {MODEL: 0}


def test_a_tool_call_with_a_done_argument_is_not_the_last_line(ask, caplog):
    call = {"index": 0, "id": "1", "function": {"name": "set", "arguments": '{"done": true}'}}
    lines = [*_lines({"choices": [{"delta": {"tool_calls": [call]}, "finish_reason": None}]}), *_lines(_chunk("tool_calls")), DONE]
    stream = ask("/api/chat", {**CHAT, "stream": True}, FakeLlamaServerResponse(lines)).response
    line = next(stream)
    assert '"arguments": {"done": true}' in line and json.loads(line)["done"] is False
    stream.close()
    assert one_start_and_one_end(caplog)[1]["outcome"] == "client gone"


SILENT = requests.ConnectionError(ReadTimeoutError(None, None, SECRET))
BROKEN = requests.exceptions.ChunkedEncodingError(SECRET)
ERROR_EVENT = _lines({"error": {"message": SECRET}})
ERROR_BODY = {"error": {"message": SECRET}}


@pytest.mark.parametrize("path", CHAT_PATHS)
@pytest.mark.parametrize("stream, answer, outcome", [
    (False, LlamaServerAnswer(ERROR_BODY, status=400), "error"),
    (True, LlamaServerAnswer(ERROR_BODY, status=500), "error"),
    (True, FakeLlamaServerResponse(STARTED + ERROR_EVENT), "error"),
    (True, FakeLlamaServerResponse([*STARTED, ValueError(SECRET)]), "error"),
    (False, requests.ReadTimeout(SECRET), "timed out"),
    (True, requests.ReadTimeout(SECRET), "timed out"),
    (True, FakeLlamaServerResponse([*STARTED, SILENT]), "timed out"),
    (False, requests.ConnectionError(SECRET), "worker dead"),
    (True, requests.ConnectionError(SECRET), "worker dead"),
    (True, FakeLlamaServerResponse([*STARTED, BROKEN]), "worker dead"),
    (True, FakeLlamaServerResponse([*COMPLETE, DONE, BROKEN]), "worker dead"),
    (True, FakeLlamaServerResponse([*COMPLETE, DONE, ValueError(SECRET)]), "error"),
    (True, FakeLlamaServerResponse([*COMPLETE, DONE, SILENT]), "timed out"),
    (True, FakeLlamaServerResponse([*COMPLETE, DONE, *ERROR_EVENT]), "error"),
], ids=["http-error", "http-error-stream", "error-event", "bad-stream", "timeout", "timeout-stream", "timeout-in-the-stream",
        "refused", "refused-stream", "broken-stream", "broken-after-the-last-line", "bad-after-the-last-line", "timeout-after-the-last-line",
        "error-event-after-the-last-line"])
def test_a_failed_gguf_request_is_one_pair_with_its_outcome(ask, caplog, path, stream, answer, outcome):
    if isinstance(answer, FakeLlamaServerResponse) and answer.status_code == 200:
        list(ask(path, {**CHAT, "stream": stream}, answer).response)
    else:
        with pytest.raises(ask.server.ApiError):
            ask(path, {**CHAT, "stream": stream}, answer)
    assert one_start_and_one_end(caplog)[1]["outcome"] == outcome
    assert SECRET not in "".join(request_lines(caplog))


@pytest.mark.parametrize("line", [
    b'data: {"usage": ', b'data: {"usage": null}', b'data: {"usage": [2]}', b'data: ["usage"]',
    b'data: {"usage": {"completion_tokens": "secret"}}', b'data: {"usage": ' + b"[" * 100_000,
], ids=["cut", "null", "list", "no-object", "text", "deep"])
def test_a_faulty_usage_chunk_changes_neither_the_stream_nor_the_tokens(ask, caplog, line):
    lines = [*COMPLETE, line, DONE]
    stream = ask("/v1/chat/completions", {**CHAT, "stream": True}, FakeLlamaServerResponse(lines)).response
    assert list(stream) == [f"{sent.decode()}\n" for sent in lines]
    end = one_start_and_one_end(caplog)[1]
    assert (end["outcome"], end["tokens"]) == ("finished", "2")


@pytest.mark.parametrize("error", [None, "no memory"], ids=["loaded", "failed"])
def test_the_start_line_of_a_gguf_request_comes_before_the_load(ask, caplog, monkeypatch, error):
    at_load = []

    def load(model_name, options=None, request_id=None):
        at_load.append((request_id, request_lines(caplog)))
        return error

    monkeypatch.setattr(ask.manager, "load_and_begin_request", load)
    try:
        ask("/api/chat", {**CHAT, "stream": False}, LlamaServerAnswer(_completion(content="hi")))
    except ask.server.ApiError:
        assert error
    start, end = one_start_and_one_end(caplog)
    assert at_load == [(start["id"], [start.string])]
    assert end["outcome"] == ("error" if error else "finished")


@pytest.mark.parametrize("path", ["/api/chat", "/api/generate", "/api/embed", "/api/embeddings"])
def test_a_gguf_request_that_only_loads_the_model_has_no_tokens(ask, caplog, path):
    ask(path, {}, None)
    end = one_start_and_one_end(caplog)[1]
    assert (end["outcome"], end["tokens"]) == ("finished", "0")


def test_a_gguf_request_that_unloads_the_model_writes_no_line(ask, caplog, monkeypatch):
    unloaded = []
    monkeypatch.setattr(ask.server, "unload_model", unloaded.append)
    ask("/api/chat", {"keep_alive": 0}, None)
    assert (unloaded, request_lines(caplog)) == ([MODEL], [])


@pytest.mark.parametrize("fault", ["body", "file"])
def test_a_gguf_request_that_is_refused_before_the_load_writes_no_line(ask, caplog, monkeypatch, fault):
    if fault == "file":
        monkeypatch.setattr(ask.server, "get_gguf_model_path", lambda name: None)
    with pytest.raises(ask.server.ApiError):
        ask("/api/chat", {**CHAT, "system": 1} if fault == "body" else CHAT, None)
    assert (ask.manager.begin_calls, request_lines(caplog)) == (0, [])


LABELS = {"/v1/images/generations": "image", "/v1/audio/speech": "speech", "/v1/audio/transcriptions": "transcription",
          "/v1/audio/translations": "translation"}
RKNN_IDS = [path for _, path in RKNN_ROUTES]


@pytest.fixture
def rknn(monkeypatch, request, caplog):
    """``rknn.ask(route, path, run)`` sends a request whose task is ``run``. rknn_task_result is the real one."""
    caplog.set_level(logging.INFO, logger="rkllama.request")
    real = _server_utils(monkeypatch, [])
    server = request.getfixturevalue("server")
    handlers = request.getfixturevalue("rknn_handlers")
    for name in ("ApiError", "WorkerDeadError"):
        monkeypatch.setattr(real, name, getattr(server, name))
    monkeypatch.setattr(server, "_speech_fields", lambda data, model_name: {})

    class Rknn:
        server_utils = real

        def ask(self, route, path, run, name="audio"):
            for handler in handlers.values():
                monkeypatch.setattr(handler, "handle_request",
                                    classmethod(lambda cls, **kwargs: real.rknn_task_result(kwargs["model_name"], run)))
            return _call(server, monkeypatch, route, _rknn_request(path, name))

    return Rknn()


@pytest.mark.parametrize("route, path", RKNN_ROUTES, ids=RKNN_IDS)
def test_an_rknn_answer_is_one_finished_pair(rknn, caplog, route, path):
    def run():
        assert _ends(caplog) == []
        return SECRET

    assert rknn.ask(route, path, run) == SECRET
    start, end = one_start_and_one_end(caplog)
    assert (start["endpoint"], start["api"], start["model"]) == (LABELS[path], "openai", "audio")
    assert (end["outcome"], end["tokens"]) == ("finished", "-")


@pytest.mark.parametrize("error, outcome", [("TimeoutError", "timed out"), ("WorkerDeadError", "worker dead"),
                                            ("RuntimeError", "error"), ("ValueError", "error")])
@pytest.mark.parametrize("route, path", RKNN_ROUTES, ids=RKNN_IDS)
def test_a_failed_rknn_request_is_one_pair_with_its_outcome(rknn, server, caplog, route, path, error, outcome):  # noqa: F811
    exception = {"TimeoutError": TimeoutError, "WorkerDeadError": server.WorkerDeadError, "RuntimeError": RuntimeError,
                 "ValueError": ValueError}[error]

    def run():
        raise exception(SECRET)

    with pytest.raises(server.ApiError):
        rknn.ask(route, path, run)
    assert one_start_and_one_end(caplog)[1]["outcome"] == outcome


def test_an_image_client_that_leaves_before_its_turn_is_client_gone(rknn, server, monkeypatch, caplog):  # noqa: F811
    monkeypatch.setattr(rknn.server_utils, "_client_socket", lambda: object())
    monkeypatch.setattr(rknn.server_utils, "_peer_closed", lambda sock: True)
    with pytest.raises(server.ApiError) as info:
        rknn.ask(*RKNN_ROUTES[0], lambda: rknn.server_utils.wait_for_image_lock(threading.Lock(), "audio"))
    assert info.value.status == 499
    assert one_start_and_one_end(caplog)[1]["outcome"] == "client gone"


def test_an_image_process_without_an_image_is_a_dead_worker(generate, env):  # noqa: F811
    def fail(*args):
        raise RuntimeError("no outputs")

    generate(fail, timeout=20)
    with pytest.raises(env.worker_mod.WorkerDeadError):
        env.worker_mod.run_rknn_process("m", env.worker_mod.WORKER_TASK_GENERATE_IMAGE, ("dir", "a cat", "512x512", 1, 4, 7.5))


@pytest.mark.parametrize("error", [None, "no memory"], ids=["loaded", "failed"])
@pytest.mark.parametrize("route, path", RKNN_ROUTES[1:], ids=RKNN_IDS[1:])
def test_the_start_line_of_an_audio_request_comes_before_the_load(rknn, server, manager, monkeypatch, caplog,  # noqa: F811
                                                                  route, path, error):
    at_load = []

    def load(model_name, options=None, request_id=None):
        at_load.append((request_id, request_lines(caplog)))
        return error

    monkeypatch.setattr(manager, "load_and_begin_request", load)
    try:
        rknn.ask(route, path, lambda: "handled")
    except server.ApiError:
        assert error
    start, end = one_start_and_one_end(caplog)
    assert at_load == [(start["id"], [start.string])]
    assert end["outcome"] == ("error" if error else "finished")
    assert manager.end_calls == (0 if error else 1)


@pytest.mark.parametrize("route, path", RKNN_ROUTES, ids=RKNN_IDS)
def test_an_rknn_request_that_is_refused_before_the_load_writes_no_line(rknn, server, caplog, route, path):  # noqa: F811
    name = "missing" if path == "/v1/images/generations" else "good"   # "good" is an .rkllm model
    with pytest.raises(server.ApiError):
        rknn.ask(route, path, lambda: "handled", name=name)
    assert request_lines(caplog) == []
