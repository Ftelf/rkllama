"""
Off-device tests for the .gguf proxy: /api/generate, /api/embed and /api/embeddings (issue #72),
and the errors of llama-server on every route (issues #73 and #105).

Before #72: the proxy ran the chat converter for every /api path. It keeps only `messages`, so the
prompt and the embedding input were lost, and every answer had the /api/chat shape.
Before #73 and #105: an HTTP error of llama-server became an empty 200 stream, or an empty finished
answer on /api, and an error in a running stream had the shape of neither protocol.

The tests go through forward_request_to_llama_cpp_worker (server.py on the harness of
test_gguf_proxy_busy.py) with the REAL format_utils.py. requests.post is a fake that records
the URL and the JSON body and answers as llama-server does. No threads, no network. The answer
shapes are those of docs/specs/ollama-v0.40.21/api/types.go (GenerateResponse, EmbedResponse,
EmbeddingResponse).
"""
import json
import logging
import sys
import types

import pytest
import requests

from test_gguf_proxy_busy import MODEL, PORT, FakeLlamaServerResponse, FakeManager, FakeRequest, _load_server
from test_tool_calls import _load_format_utils

BASE_URL = f"http://localhost:{PORT}"
GGUF_FILE = f"{MODEL}.gguf"
CREATED_AT = "1970-01-01T00:00:01.000000Z"   # of "created": 1


class LlamaServerAnswer(FakeLlamaServerResponse):
    """A llama-server answer with this JSON body and status, or with these SSE chunks."""
    def __init__(self, body=None, status=200, chunks=()):
        super().__init__([f"data: {json.dumps(chunk)}".encode() for chunk in chunks] + [b"data: [DONE]"])
        self.content = json.dumps(body).encode()
        self.status_code = status


@pytest.fixture
def proxy(monkeypatch, tmp_path):
    """The proxy in front of a loaded model. ``proxy.ask(path, body, answer)`` returns what the
    client gets for ``answer``; ``proxy.sent`` holds the (url, json) pairs sent to llama-server."""
    fu = _load_format_utils(monkeypatch, "_test_gguf_generate_embed_format_utils")
    manager = FakeManager()
    manager.add_loaded_worker(MODEL, PORT)
    server = _load_server(monkeypatch, tmp_path, manager)
    # server.py imported from the format_utils stub of _load_server: put the real functions there,
    # and into the stub for the names that server.py imports inside a function
    stub = sys.modules["rkllama.api.format_utils"]
    for name in [name for name in vars(stub) if not name.startswith("__")]:
        monkeypatch.setattr(stub, name, getattr(fu, name))
        if hasattr(server, name):
            monkeypatch.setattr(server, name, getattr(fu, name))
    sent, streamed = [], []

    def ask(path, body, answer):
        def fake_post(url, json=None, stream=None, **kwargs):
            sent.append((url, json))
            streamed.append(stream)
            return answer

        monkeypatch.setattr(server.requests, "post", fake_post)
        return server.forward_request_to_llama_cpp_worker(FakeRequest(path, {"model": MODEL, **body}))

    def ask_error(path, body, answer):
        """The (JSON body, status) of a request that fails, through the server's error handler."""
        with pytest.raises(server.ApiError) as info:
            ask(path, body, answer)
        monkeypatch.setattr(server, "request", FakeRequest(path, {}))
        response, status = server.handle_api_error(info.value)
        return json.loads(response.response), status

    return types.SimpleNamespace(ask=ask, ask_error=ask_error, sent=sent, streamed=streamed, manager=manager, ApiError=server.ApiError)


def _completion(**message):
    return {"model": GGUF_FILE, "created": 1,
            "choices": [{"index": 0, "message": {"role": "assistant", **message}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 2}}


def _chunk(finish_reason=None, **delta):
    return {"model": GGUF_FILE, "created": 1,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]}


STREAM = [_chunk(reasoning_content="hm"), _chunk(content="Hel"), _chunk(content="lo"), _chunk("stop")]


def _embeddings(*vectors):
    """The OpenAI answer for these vectors, listed in reversed index order."""
    data = [{"object": "embedding", "index": i, "embedding": vector} for i, vector in enumerate(vectors)]
    return {"object": "list", "model": GGUF_FILE, "data": data[::-1],
            "usage": {"prompt_tokens": 5, "total_tokens": 5}}


# --- /api/generate ---------------------------------------------------------------------

def test_generate_sends_the_prompt_as_a_chat_and_answers_in_the_generate_shape(proxy):
    """The prompt, system, option and image reach llama-server; the answer has response and
    thinking, not message. messages and tools are no fields of a generate request."""
    content, status = proxy.ask("/api/generate", {
        "prompt": "Why?", "system": "Be brief.", "images": ["QUJD"], "options": {"temperature": 0.5},
        "messages": [{"role": "user", "content": "ignored"}], "tools": [{"type": "function"}],
    }, LlamaServerAnswer(_completion(content="Because.", reasoning_content="hm")))

    assert proxy.sent == [(f"{BASE_URL}/v1/chat/completions", {
        "model": GGUF_FILE,
        "temperature": 0.5,
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": [
                {"type": "text", "text": "Why?"},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,QUJD"}}]},
        ],
    })]
    assert status == 200
    assert content == {"model": GGUF_FILE, "created_at": CREATED_AT, "response": "Because.", "thinking": "hm",
                       "done": True, "done_reason": "stop", "prompt_eval_count": 7, "eval_count": 2}


def test_generate_answer_without_thinking_has_no_thinking_key(proxy):
    """Ollama omits an empty thinking (omitempty)."""
    content, _ = proxy.ask("/api/generate", {"prompt": "Why?"},
                           LlamaServerAnswer(_completion(content="Because.", reasoning_content="")))
    assert content["response"] == "Because."
    assert "thinking" not in content


def test_generate_stream_has_the_generate_shape_on_every_line_and_releases_once(proxy):
    """Every stream line is reshaped, also the thinking and the last one. The model stays busy
    until the client has read the stream."""
    response = proxy.ask("/api/generate", {"prompt": "Why?", "stream": True}, LlamaServerAnswer(chunks=STREAM))
    assert proxy.manager.end_calls == 0
    lines = [json.loads(line) for line in response.response]

    [(url, body)] = proxy.sent
    assert url == f"{BASE_URL}/v1/chat/completions"
    assert (body["stream"], body["messages"]) == (True, [{"role": "user", "content": "Why?"}])
    assert all("response" in line and "message" not in line for line in lines)
    assert "".join(line["response"] for line in lines) == "Hello"
    assert [line["thinking"] for line in lines if "thinking" in line] == ["hm"]
    assert [line["done"] for line in lines] == [False, False, False, True]
    assert lines[-1]["done_reason"] == "stop"
    assert (proxy.manager.begin_calls, proxy.manager.end_calls) == (1, 1)


# --- /api/embed and /api/embeddings ----------------------------------------------------

def test_embed_sends_the_input_list_and_answers_the_vectors_in_input_order(proxy):
    """Vector n belongs to input n, whatever the order of the upstream list. stream is no field
    of an embed request: the answer is one JSON object. The model is the one the client named."""
    content, status = proxy.ask("/api/embed", {"input": ["a", "b"], "prompt": "ignored", "stream": True},
                                LlamaServerAnswer(_embeddings([1.0, 0.0], [0.0, 1.0])))

    assert proxy.sent == [(f"{BASE_URL}/v1/embeddings", {"model": GGUF_FILE, "input": ["a", "b"]})]
    assert status == 200
    assert content == {"model": MODEL, "embeddings": [[1.0, 0.0], [0.0, 1.0]], "prompt_eval_count": 5}
    assert (proxy.manager.begin_calls, proxy.manager.end_calls) == (1, 1)


def test_legacy_embeddings_sends_the_prompt_and_answers_one_vector(proxy):
    """/api/embeddings reads prompt, not input, and answers only {"embedding": [...]}."""
    content, status = proxy.ask("/api/embeddings", {"prompt": "a", "input": "ignored"},
                                LlamaServerAnswer(_embeddings([1.0, 0.0])))

    assert proxy.sent == [(f"{BASE_URL}/v1/embeddings", {"model": GGUF_FILE, "input": "a"})]
    assert (content, status) == ({"embedding": [1.0, 0.0]}, 200)


@pytest.mark.parametrize("path, body, empty", [
    ("/api/embed", {"prompt": "a"}, {"model": MODEL, "embeddings": []}),
    ("/api/embed", {"input": ""}, {"model": MODEL, "embeddings": []}),
    ("/api/embed", {"input": []}, {"model": MODEL, "embeddings": []}),
    ("/api/embeddings", {"input": "a"}, {"embedding": []}),
    ("/api/embeddings", {"prompt": None}, {"embedding": []}),
], ids=["embed-only-prompt", "embed-empty", "embed-empty-list", "legacy-only-input", "legacy-null"])
def test_embed_without_its_own_text_loads_the_model_and_answers_no_vector(proxy, path, body, empty):
    """As Ollama (server/routes.go, EmbedHandler and EmbeddingsHandler): each route reads only its
    own field, and a request without text loads the model and answers 200 with an empty list."""
    assert proxy.ask(path, body, LlamaServerAnswer(_embeddings([1.0]))) == (empty, 200)
    assert proxy.sent == []
    assert (proxy.manager.begin_calls, proxy.manager.end_calls) == (1, 1)


@pytest.mark.parametrize("path, body, message", [
    ("/api/embeddings", {"prompt": ["a", "b"]}, "prompt must be a string"),
    ("/api/embed", {"input": 5}, "invalid input type"),
    ("/api/embed", {"input": ["a", 5]}, "invalid input type"),
], ids=["legacy-list", "embed-number", "embed-mixed-list"])
def test_embed_text_of_a_wrong_type_answers_400_before_the_load(proxy, path, body, message):
    """A list on /api/embeddings must not lose all vectors but the first one."""
    with pytest.raises(proxy.ApiError) as info:
        proxy.ask(path, body, LlamaServerAnswer(_embeddings([1.0], [2.0])))
    assert (info.value.status, info.value.message) == (400, message)
    assert (proxy.sent, proxy.manager.begin_calls) == ([], 0)


@pytest.mark.parametrize("path", ["/api/embed", "/api/embeddings"])
def test_embed_error_of_llama_server_keeps_its_status_and_message(proxy, path):
    """A model started without --embeddings: the client sees why, not an empty vector list."""
    message = "This server does not support embeddings. Start it with `--embeddings`"
    error = {"error": {"code": 501, "message": message, "type": "not_supported_error"}}
    assert proxy.ask_error(path, {"input": "a", "prompt": "a"},
                           LlamaServerAnswer(error, status=501)) == ({"error": message}, 501)


def test_legacy_embeddings_ignores_stream(proxy):
    """As /api/embed: stream is no field of the request, the answer is one JSON object."""
    assert proxy.ask("/api/embeddings", {"prompt": "a", "stream": True},
                     LlamaServerAnswer(_embeddings([1.0]))) == ({"embedding": [1.0]}, 200)
    assert proxy.sent == [(f"{BASE_URL}/v1/embeddings", {"model": GGUF_FILE, "input": "a"})]


# --- streams: /v1 pass-through and state per stream ------------------------------------

@pytest.mark.parametrize("path, body", [
    ("/v1/chat/completions", {"messages": [{"role": "user", "content": "Why?"}], "top_k": 3}),
    ("/v1/completions", {"prompt": "Why?"}),
    ("/v1/completions", {"prompt": [1212, 318]}),
    ("/v1/completions", {"prompt": []}),
    ("/v1/chat/completions", {"messages": [{"role": "user", "content": "Why?"}], "stream_options": {"include_usage": 1}}),
    ("/v1/completions", {"prompt": "Why?", "stream_options": {"include_usage": 1}}),
    ("/v1/embeddings", {"input": ""}),
], ids=["chat", "completions", "completions-token-ids", "completions-empty-list", "chat-stream-options",
        "completions-stream-options", "embeddings-empty-input"])
def test_v1_stream_body_and_lines_pass_through(proxy, monkeypatch, path, body):
    """Only the model name changes, also for an empty embedding input, a list as the prompt or
    stream_options that rkllama refuses for a .rkllm model. A
    /v1/completions request without prompt loads the model (test_empty_prompt.py). The client gets every line, with the blank ones that end an SSE event, and
    every line keeps the model from expiring."""
    kept = []
    monkeypatch.setattr(proxy.manager, "update_expiration_date_for_model", kept.append)
    answer = LlamaServerAnswer()
    answer._lines = [b'data: {"id": 1}', b"", b"data: [DONE]", b""]

    response = proxy.ask(path, {**body, "stream": True}, answer)

    stream = iter(response.response)
    first = next(stream)
    assert kept == [MODEL]   # line by line: the proxy does not read ahead
    assert [first, *stream] == ['data: {"id": 1}\n', "\n", "data: [DONE]\n", "\n"]
    assert proxy.sent == [(BASE_URL + path, {"model": GGUF_FILE, **body, "stream": True})]
    assert kept == [MODEL] * 4


@pytest.mark.parametrize("path, body, text", [
    ("/api/chat", {"messages": [{"role": "user", "content": "Why?"}]}, lambda line: line["message"]["content"]),
    ("/api/generate", {"prompt": "Why?"}, lambda line: line["response"]),
], ids=["chat", "generate"])
def test_two_open_streams_do_not_share_state(proxy, monkeypatch, path, body, text):
    """Two clients read in turns, and each one gets its own done line. The upstream sends no
    finish_reason: [DONE] then makes the done line, and only once per converter, so a converter
    shared by both streams would leave the second client without one."""
    kept = []
    monkeypatch.setattr(proxy.manager, "update_expiration_date_for_model", kept.append)
    streams, lines = [], []
    for content in ("one", "two"):
        answer = LlamaServerAnswer(chunks=[_chunk(content=content)])
        streams.append(proxy.ask(path, {**body, "stream": True}, answer).response)
        lines.append([json.loads(next(streams[-1]))])   # both streams are open after this loop
    assert kept == [MODEL] * 2   # line by line: the converter does not read ahead
    for stream, received in zip(streams, lines):
        received.extend(json.loads(line) for line in stream)

    assert [[(text(line), line["done"]) for line in received] for received in lines] == [
        [("one", False), ("", True)], [("two", False), ("", True)]]


# --- errors of llama-server (issues #73 and #105) --------------------------------------

STREAM_ROUTES = {
    "/api/chat": {"messages": [{"role": "user", "content": "Why?"}]},
    "/api/generate": {"prompt": "Why?"},
    "/v1/chat/completions": {"messages": [{"role": "user", "content": "Why?"}]},
    "/v1/completions": {"prompt": "Why?"},
}
ROUTES = {**STREAM_ROUTES, "/api/embed": {"input": "a"}, "/api/embeddings": {"prompt": "a"},
          "/v1/embeddings": {"input": "a"}}


def _error_body(path, message, type):
    """The error body of the protocol: api.StatusError on /api, openai.NewError on /v1."""
    if path.startswith("/v1/"):
        return {"error": {"message": message, "type": type, "param": None, "code": None}}
    return {"error": message}


def _stream_error(path, message):
    """The end of a failed stream: an error line on /api, writeMidStreamError on /v1."""
    body = json.dumps(_error_body(path, message, "api_error"))
    return f"data: {body}\n\ndata: [DONE]\n\n" if path.startswith("/v1/") else f"{body}\n"


def _events(*chunks):
    return [line for chunk in chunks for line in (f"data: {json.dumps(chunk)}".encode(), b"")]


def _error_log(caplog):
    return [r for r in caplog.records if r.name == "rkllama.server" and r.levelno == logging.ERROR]


@pytest.mark.parametrize("path", STREAM_ROUTES)
def test_the_mimetype_of_a_stream_is_that_of_the_protocol(proxy, path):
    """And requests.post does not wait for the whole answer: stream=True."""
    response = proxy.ask(path, {**STREAM_ROUTES[path], "stream": True}, LlamaServerAnswer(chunks=STREAM))
    assert response.mimetype == ("text/event-stream" if path.startswith("/v1/") else "application/x-ndjson")
    assert proxy.streamed == [True]


@pytest.mark.parametrize("path", ROUTES)
@pytest.mark.parametrize("stream", [False, True], ids=["non-stream", "stream"])
def test_http_error_of_llama_server_answers_its_status_and_message(proxy, caplog, path, stream):
    """Not an empty 200 stream and not an empty finished answer. The client gets the error body of
    Ollama; the other fields of llama-server stay in the log."""
    message = "request (5000 tokens) exceeds the available context size (4096 tokens)"
    error = {"error": {"code": 400, "message": message, "type": "exceed_context_size_error",
                       "n_prompt_tokens": 5000, "n_ctx": 4096}}
    answer = LlamaServerAnswer(error, status=400)

    assert proxy.ask_error(path, {**ROUTES[path], "stream": stream}, answer) == (
        _error_body(path, message, "invalid_request_error"), 400)

    assert (answer.closed, proxy.manager.begin_calls, proxy.manager.end_calls) == (1, 1, 1)
    [record] = _error_log(caplog)
    assert json.dumps(error) in record.getMessage()
    assert "400" in record.getMessage() and MODEL in record.getMessage()


@pytest.mark.parametrize("status, raw, message, type", [
    (404, b'{"error": {"message": "File Not Found"}}', "File Not Found", "not_found_error"),
    (503, b'{"error": {"message": "Loading model"}}', "Loading model", "api_error"),
    (400, b'{"error": "bad"}', "bad", "invalid_request_error"),
    (500, b"Internal Server Error", "Internal Server Error", "api_error"),
    (500, b"\xff", "\ufffd", "api_error"),
    (500, b'["error"]', '["error"]', "api_error"),
    (500, b'{"error": {"code": 500}}', '{"error": {"code": 500}}', "api_error"),
    (502, b"", "llama-server answered HTTP 502 without a message", "api_error"),
], ids=["404", "503", "string", "no-json", "no-utf8", "no-object", "no-message", "empty"])
@pytest.mark.parametrize("path", ["/api/chat", "/v1/chat/completions"])
@pytest.mark.parametrize("stream", [False, True], ids=["non-stream", "stream"])
def test_http_error_message_and_type(proxy, path, stream, status, raw, message, type):
    """The type follows the status (openai.NewError). A body that is no JSON error is the message."""
    answer = LlamaServerAnswer(status=status)
    answer.content = raw
    assert proxy.ask_error(path, {**ROUTES[path], "stream": stream}, answer) == (
        _error_body(path, message, type), status)


@pytest.mark.parametrize("error, message", [
    ({"error": {"code": 500, "message": "Compute error.", "type": "server_error"}}, "Compute error."),
    ({"error": {"code": 500}}, '{"error": {"code": 500}}'),
], ids=["message", "no-message"])
@pytest.mark.parametrize("more", [False, True], ids=["last", "more-lines"])
@pytest.mark.parametrize("path", STREAM_ROUTES)
def test_error_event_of_llama_server_ends_the_stream(proxy, caplog, path, more, error, message):
    """llama-server sends {"error": {...}} as a data event into a running stream. The client gets it
    in the shape of its protocol, and nothing after it: no done line on /api, one [DONE] on /v1.
    llama-server ends its stream after the event ("last"); more lines would not be read."""
    answers = [LlamaServerAnswer(), LlamaServerAnswer()]
    answers[0]._lines = _events(_chunk(content="Hel"))
    answers[1]._lines = _events(_chunk(content="Hel"), error)
    if more:
        answers[1]._lines += _events(_chunk(content="lo")) + [b"data: [DONE]", b""]

    good, failed = (list(proxy.ask(path, {**STREAM_ROUTES[path], "stream": True}, answer).response)
                    for answer in answers)

    assert good and "".join(failed) == "".join(good) + _stream_error(path, message)
    assert answers[1].closed == 1
    assert (proxy.manager.begin_calls, proxy.manager.end_calls) == (2, 2)
    [record] = _error_log(caplog)
    assert json.dumps(error) in record.getMessage() and MODEL in record.getMessage()


@pytest.mark.parametrize("path", STREAM_ROUTES)
def test_unexpected_exception_ends_the_stream_without_its_text(proxy, caplog, path):
    """The connection to llama-server breaks after the first text: the client keeps the text and gets
    the fixed message, the traceback goes to the log."""
    good, answer = LlamaServerAnswer(), LlamaServerAnswer()
    good._lines = _events(_chunk(content="Hel"))
    answer._lines = good._lines + [requests.ConnectionError(f"secret {BASE_URL}")]

    text, failed = ("".join(proxy.ask(path, {**STREAM_ROUTES[path], "stream": True}, a).response) for a in (good, answer))

    assert text and failed == text + _stream_error(path, "unexpected stream error, see the log")
    assert (answer.closed, proxy.manager.begin_calls, proxy.manager.end_calls) == (1, 2, 2)
    [record] = _error_log(caplog)
    assert record.exc_info[0] is requests.ConnectionError


@pytest.mark.parametrize("path", STREAM_ROUTES)
def test_the_word_error_in_a_stream_is_no_error(proxy, caplog, path):
    """Only a top-level "error" with a value ends the stream, not a text or a nested key of that name."""
    texts = ["error", '{"error": "x"}']
    chunks = [_chunk(content=text) for text in texts] + [{**_chunk(content="end"), "timings": {"error": 1}, "error": None}, _chunk("stop")]
    answer = LlamaServerAnswer(chunks=chunks)

    received = list(proxy.ask(path, {**STREAM_ROUTES[path], "stream": True}, answer).response)

    if path.startswith("/v1/"):
        assert received == [line.decode() + "\n" for line in answer._lines]
    else:
        received = [json.loads(line) for line in received]
        assert [line["message"]["content"] if path == "/api/chat" else line["response"] for line in received] == [
            *texts, "end", ""]
        assert received[-1]["done"] is True
    assert _error_log(caplog) == []


# --- unchanged: /api/chat and /v1 ------------------------------------------------------

def test_chat_request_and_answer_are_unchanged(proxy):
    """Control: the generate and embed paths do not leak into /api/chat, stream or not."""
    messages = [{"role": "user", "content": "Why?"}]
    tools = [{"type": "function", "function": {"name": "f"}}]
    body = {"messages": messages, "tools": tools, "prompt": "ignored", "options": {"num_predict": 9}}
    sent = {"model": GGUF_FILE, "tools": tools, "max_tokens": 9, "messages": messages}
    base = {"model": GGUF_FILE, "created_at": CREATED_AT}

    answer = proxy.ask("/api/chat", body, LlamaServerAnswer(_completion(content="Because.", reasoning_content="hm")))
    stream = proxy.ask("/api/chat", {**body, "stream": True}, LlamaServerAnswer(chunks=STREAM))

    assert json.dumps(answer) == json.dumps([
        {**base, "done": True, "message": {"role": "assistant", "content": "Because.", "thinking": "hm"},
         "done_reason": "stop", "prompt_eval_count": 7, "eval_count": 2}, 200])
    assert list(stream.response) == [json.dumps({**base, **line}) + "\n" for line in (
        {"message": {"role": "assistant", "thinking": "hm"}, "done": False},
        {"message": {"role": "assistant", "content": "Hel"}, "done": False},
        {"message": {"role": "assistant", "content": "lo"}, "done": False},
        {"message": {"role": "assistant", "content": ""}, "done": True, "done_reason": "stop"})]
    assert proxy.sent == [(f"{BASE_URL}/v1/chat/completions", sent),
                          (f"{BASE_URL}/v1/chat/completions", {**sent, "stream": True})]


@pytest.mark.parametrize("path, body, answer", [
    ("/v1/completions", {"prompt": "Why?", "suffix": "."}, {"choices": [{"text": "Because."}]}),
    ("/v1/embeddings", {"input": "a", "encoding_format": "float"}, _embeddings([1.0], [2.0])),
], ids=["completions", "embeddings"])
def test_v1_request_and_answer_pass_through_unchanged(proxy, path, body, answer):
    """Control: only the model name changes on /v1, to the file name llama-server runs."""
    assert proxy.ask(path, body, LlamaServerAnswer(answer)) == (answer, 200)
    assert proxy.sent == [(BASE_URL + path, {"model": GGUF_FILE, **body})]
