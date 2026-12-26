"""The .gguf proxy of server.py with the real format_utils.py. The request fields and the answer shapes
of /api are in Ollama api/types.go: GenerateRequest and GenerateResponse, EmbedRequest and
EmbedResponse, EmbeddingRequest and EmbeddingResponse. Some requests have a field of another request
type, which the route must ignore."""
import copy
import json
import logging
import sys
import types

import pytest
import requests

from test_gguf_proxy_busy import (INTERNAL_ERROR, MODEL, PORT, FakeLlamaServerResponse, FakeManager, FakeRequest,
                                  _load_server)
from test_tool_calls import _load_format_utils

BASE_URL = f"http://localhost:{PORT}"
REPORTED_NAME = f"/models/{MODEL}/{MODEL}.gguf"   # not MODEL, so a test sees a name that comes from llama-server
CREATED_AT = "1970-01-01T00:00:01.000000Z"   # of "created": 1


class LlamaServerAnswer(FakeLlamaServerResponse):
    def __init__(self, body=None, status=200, chunks=()):
        super().__init__([f"data: {json.dumps(chunk)}".encode() for chunk in chunks] + [b"data: [DONE]"])
        self.content = json.dumps(body).encode()
        self.status_code = status


@pytest.fixture
def proxy(monkeypatch, tmp_path):
    """``proxy.ask(path, body, answer)`` returns what the client gets if llama-server sends ``answer``.
    ``proxy.sent`` has the (url, json) of each call to llama-server."""
    fu = _load_format_utils(monkeypatch, "_test_gguf_generate_embed_format_utils")
    manager = FakeManager()
    manager.add_loaded_worker(MODEL, PORT)
    server = _load_server(monkeypatch, tmp_path, manager)
    # _load_server gives server.py a stub of format_utils. The real functions go into server.py and
    # into the stub, because server.py also imports some names inside a function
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
        with pytest.raises(server.ApiError) as info:
            ask(path, body, answer)
        monkeypatch.setattr(server, "request", FakeRequest(path, {}))
        response, status = server.handle_api_error(info.value)
        return json.loads(response.response), status

    return types.SimpleNamespace(ask=ask, ask_error=ask_error, sent=sent, streamed=streamed, manager=manager, server=server,
                                 ApiError=server.ApiError)


def _completion(**message):
    return {"model": REPORTED_NAME, "created": 1,
            "choices": [{"index": 0, "message": {"role": "assistant", **message}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 2}}


def _chunk(finish_reason=None, **delta):
    return {"model": REPORTED_NAME, "created": 1,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]}


STREAM = [_chunk(reasoning_content="hm"), _chunk(content="Hel"), _chunk(content="lo"), _chunk("stop")]


def _embeddings(*vectors):
    # In reversed order, because the index and not the position gives the input of a vector
    data = [{"object": "embedding", "index": i, "embedding": vector} for i, vector in enumerate(vectors)]
    return {"object": "list", "model": REPORTED_NAME, "data": data[::-1],
            "usage": {"prompt_tokens": 5, "total_tokens": 5}}


def test_generate_sends_the_prompt_as_a_chat_and_answers_in_the_generate_shape(proxy):
    content, status = proxy.ask("/api/generate", {
        "prompt": "Why?", "system": "Be brief.", "images": ["QUJD"], "options": {"temperature": 0.5},
        "messages": [{"role": "user", "content": "ignored"}], "tools": [{"type": "function"}],
        "stream": False,
    }, LlamaServerAnswer(_completion(content="Because.", reasoning_content="hm")))

    assert proxy.sent == [(f"{BASE_URL}/v1/chat/completions", {
        "model": MODEL,
        "stream": False,
        "temperature": 0.5,
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": [
                {"type": "text", "text": "Why?"},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,QUJD"}}]},
        ],
    })]
    assert status == 200
    assert content == {"model": MODEL, "created_at": CREATED_AT, "response": "Because.", "thinking": "hm",
                       "done": True, "done_reason": "stop", "prompt_eval_count": 7, "eval_count": 2}


def test_generate_sends_the_json_format(proxy):
    proxy.ask("/api/generate", {"prompt": "Why?", "format": "json"}, LlamaServerAnswer(_completion(content="{}")))
    assert proxy.sent[0][1]["response_format"] == {"type": "json_object"}


def test_generate_with_images_but_no_prompt_only_loads_the_model(proxy):
    """Only the prompt decides (Ollama server/routes.go, GenerateHandler)."""
    content, status = proxy.ask("/api/generate", {"images": ["QUJD"]}, LlamaServerAnswer(_completion(content="hi")))
    assert (status, content["response"], content["done_reason"]) == (200, "", "load")
    assert proxy.sent == []


def test_generate_answer_without_thinking_has_no_thinking_key(proxy):
    content, _ = proxy.ask("/api/generate", {"prompt": "Why?", "stream": False},
                           LlamaServerAnswer(_completion(content="Because.", reasoning_content="")))
    assert content["response"] == "Because."
    assert "thinking" not in content


def test_generate_stream_has_the_generate_shape_on_every_line_and_releases_once(proxy):
    response = proxy.ask("/api/generate", {"prompt": "Why?", "stream": True}, LlamaServerAnswer(chunks=STREAM))
    assert proxy.manager.end_calls == 0
    lines = [json.loads(line) for line in response.response]

    [(url, body)] = proxy.sent
    assert url == f"{BASE_URL}/v1/chat/completions"
    assert (body["stream"], body["messages"]) == (True, [{"role": "user", "content": "Why?"}])
    assert all("response" in line and "message" not in line for line in lines)
    assert {line["model"] for line in lines} == {MODEL}
    assert "".join(line["response"] for line in lines) == "Hello"
    assert [line["thinking"] for line in lines if "thinking" in line] == ["hm"]
    assert [line["done"] for line in lines] == [False, False, False, True]
    assert lines[-1]["done_reason"] == "stop"
    assert (proxy.manager.begin_calls, proxy.manager.end_calls) == (1, 1)


def test_embed_sends_the_input_list_and_answers_the_vectors_in_input_order(proxy):
    content, status = proxy.ask("/api/embed", {"input": ["a", "b"], "prompt": "ignored", "stream": True},
                                LlamaServerAnswer(_embeddings([1.0, 0.0], [0.0, 1.0])))

    assert proxy.sent == [(f"{BASE_URL}/v1/embeddings", {"model": MODEL, "input": ["a", "b"]})]
    assert status == 200
    assert content == {"model": MODEL, "embeddings": [[1.0, 0.0], [0.0, 1.0]], "prompt_eval_count": 5}
    assert (proxy.manager.begin_calls, proxy.manager.end_calls) == (1, 1)


def test_legacy_embeddings_sends_the_prompt_and_answers_one_vector(proxy):
    content, status = proxy.ask("/api/embeddings", {"prompt": "a", "input": "ignored"},
                                LlamaServerAnswer(_embeddings([1.0, 0.0])))

    assert proxy.sent == [(f"{BASE_URL}/v1/embeddings", {"model": MODEL, "input": "a"})]
    assert (content, status) == ({"embedding": [1.0, 0.0]}, 200)


@pytest.mark.parametrize("path, body, empty", [
    ("/api/embed", {"prompt": "a"}, {"model": MODEL, "embeddings": []}),
    ("/api/embed", {"input": ""}, {"model": MODEL, "embeddings": []}),
    ("/api/embed", {"input": []}, {"model": MODEL, "embeddings": []}),
    ("/api/embeddings", {"input": "a"}, {"embedding": []}),
    ("/api/embeddings", {"prompt": None}, {"embedding": []}),
], ids=["embed-only-prompt", "embed-empty", "embed-empty-list", "legacy-only-input", "legacy-null"])
def test_embed_without_its_own_text_loads_the_model_and_answers_no_vector(proxy, monkeypatch, path, body, empty):
    """As in Ollama (server/routes.go, EmbedHandler and EmbeddingsHandler). A `keep_alive` of 0 does not
    unload the model instead, as it does on the generate and chat routes."""
    unloads = []
    monkeypatch.setattr(proxy.manager, "unload_when_idle", lambda *args, **kwargs: unloads.append(args), raising=False)
    assert proxy.ask(path, {**body, "keep_alive": 0}, LlamaServerAnswer(_embeddings([1.0]))) == (empty, 200)
    assert unloads == []
    assert proxy.sent == []
    assert (proxy.manager.begin_calls, proxy.manager.end_calls) == (1, 1)


@pytest.mark.parametrize("path, body, message", [
    ("/api/embeddings", {"prompt": ["a", "b"]}, "prompt must be a string"),
    ("/api/embed", {"input": 5}, "invalid input type"),
    ("/api/embed", {"input": ["a", 5]}, "invalid input type"),
], ids=["legacy-list", "embed-number", "embed-mixed-list"])
def test_embed_text_of_a_wrong_type_answers_400_before_the_load(proxy, path, body, message):
    """An answer of /api/embeddings has only one vector, so it cannot hold the vectors of a list."""
    with pytest.raises(proxy.ApiError) as info:
        proxy.ask(path, body, LlamaServerAnswer(_embeddings([1.0], [2.0])))
    assert (info.value.status, info.value.message) == (400, message)
    assert (proxy.sent, proxy.manager.begin_calls) == ([], 0)


def test_v1_chat_without_messages_goes_to_llama_server(proxy):
    proxy.ask("/v1/chat/completions", {"messages": []}, LlamaServerAnswer({}))
    assert proxy.sent == [(f"{BASE_URL}/v1/chat/completions", {"model": MODEL, "messages": []})]


@pytest.mark.parametrize("path", ["/api/embed", "/api/embeddings"])
def test_embed_error_of_llama_server_keeps_its_status_and_message(proxy, path):
    message = "This server does not support embeddings. Start it with `--embeddings`"
    error = {"error": {"code": 501, "message": message, "type": "not_supported_error"}}
    assert proxy.ask_error(path, {"input": "a", "prompt": "a"},
                           LlamaServerAnswer(error, status=501)) == ({"error": message}, 501)


def test_legacy_embeddings_ignores_stream(proxy):
    assert proxy.ask("/api/embeddings", {"prompt": "a", "stream": True},
                     LlamaServerAnswer(_embeddings([1.0]))) == ({"embedding": [1.0]}, 200)
    assert proxy.sent == [(f"{BASE_URL}/v1/embeddings", {"model": MODEL, "input": "a"})]


@pytest.mark.parametrize("path, body", [
    ("/v1/chat/completions", {"messages": [{"role": "user", "content": "Why?"}], "top_k": 3}),
    ("/v1/completions", {"prompt": "Why?"}),
    ("/v1/completions", {"prompt": [1212, 318]}),
    ("/v1/completions", {"prompt": []}),
    ("/v1/chat/completions", {"messages": [{"role": "user", "content": "Why?"}], "stream_options": {"include_usage": 1}}),
    ("/v1/completions", {"prompt": "Why?", "stream_options": {"include_usage": 1}}),
    ("/v1/chat/completions", {"messages": [{"role": "user", "content": "Why?"}], "response_format": "json"}),
    ("/v1/embeddings", {"input": ""}),
    ("/v1/chat/completions", {"messages": [{"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "f", "arguments": '{"a": 1}'}}]}]}),
    ("/v1/chat/completions", {"messages": [{"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "abc"}}]}]}),
], ids=["chat", "completions", "completions-token-ids", "completions-empty-list", "chat-stream-options",
        "completions-stream-options", "chat-response-format", "embeddings-empty-input", "chat-tool-call", "chat-bad-tool-call"])
def test_v1_stream_body_and_lines_pass_through(proxy, monkeypatch, path, body):
    """Also for bodies that rkllama refuses or changes for an .rkllm model: a list as the prompt, an
    include_usage that is no boolean, a response_format that is no object, an empty embedding input, a
    tool call. The blank lines end the SSE events."""
    kept = []
    monkeypatch.setattr(proxy.manager, "update_expiration_date_for_model", kept.append)
    answer = LlamaServerAnswer()
    answer._lines = [b'data: {"id": 1}', b"", b"data: [DONE]", b""]

    response = proxy.ask(path, copy.deepcopy({**body, "stream": True}), answer)

    stream = iter(response.response)
    first = next(stream)
    assert kept == [MODEL]   # line by line: the proxy does not read ahead
    assert [first, *stream] == ['data: {"id": 1}\n', "\n", "data: [DONE]\n", "\n"]
    assert proxy.sent == [(BASE_URL + path, {"model": MODEL, **body, "stream": True})]
    assert kept == [MODEL] * 4


@pytest.mark.parametrize("path, body, text", [
    ("/api/chat", {"messages": [{"role": "user", "content": "Why?"}]}, lambda line: line["message"]["content"]),
    ("/api/generate", {"prompt": "Why?"}, lambda line: line["response"]),
], ids=["chat", "generate"])
def test_two_open_streams_do_not_share_state(proxy, monkeypatch, path, body, text):
    """The upstream sends no finish_reason, so [DONE] makes the done line. A converter makes that line
    only once, so with a shared converter the second client would get none."""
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


STREAM_ROUTES = {
    "/api/chat": {"messages": [{"role": "user", "content": "Why?"}]},
    "/api/generate": {"prompt": "Why?"},
    "/v1/chat/completions": {"messages": [{"role": "user", "content": "Why?"}]},
    "/v1/completions": {"prompt": "Why?"},
}
ROUTES = {**STREAM_ROUTES, "/api/embed": {"input": "a"}, "/api/embeddings": {"prompt": "a"},
          "/v1/embeddings": {"input": "a"}}


def _error_body(path, message, type):
    """Ollama api/types.go, StatusError, and openai/openai.go, NewError."""
    if path.startswith("/v1/"):
        return {"error": {"message": message, "type": type, "param": None, "code": None}}
    return {"error": message}


def _stream_error(path, message):
    """Ollama docs/api/errors.mdx, "Errors that occur while streaming", and middleware/openai.go,
    writeMidStreamError."""
    body = json.dumps(_error_body(path, message, "api_error"))
    return f"data: {body}\n\ndata: [DONE]\n\n" if path.startswith("/v1/") else f"{body}\n"


def _events(*chunks):
    return [line for chunk in chunks for line in (f"data: {json.dumps(chunk)}".encode(), b"")]


def _error_log(caplog):
    return [r for r in caplog.records if r.name == "rkllama.server" and r.levelno == logging.ERROR]


@pytest.mark.parametrize("path", STREAM_ROUTES)
def test_the_mimetype_of_a_stream_is_that_of_the_protocol(proxy, path):
    response = proxy.ask(path, {**STREAM_ROUTES[path], "stream": True}, LlamaServerAnswer(chunks=STREAM))
    assert response.mimetype == ("text/event-stream" if path.startswith("/v1/") else "application/x-ndjson")
    assert proxy.streamed == [True]   # requests.post does not wait for the end of the answer


@pytest.mark.parametrize("path", ROUTES)
@pytest.mark.parametrize("stream", [False, True], ids=["non-stream", "stream"])
def test_http_error_of_llama_server_answers_its_status_and_message(proxy, caplog, path, stream):
    """The other fields of the llama-server error, such as n_ctx, go only to the log."""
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
    """The type depends only on the status (Ollama openai/openai.go, NewError)."""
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
    """llama-server ends a failed stream with the event data: {"error": {...}}, as in the case "last".
    The case "more-lines" shows that the proxy sends none of the lines after the event."""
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
    good, answer = LlamaServerAnswer(), LlamaServerAnswer()
    good._lines = _events(_chunk(content="Hel"))
    answer._lines = good._lines + [requests.ConnectionError(f"secret {BASE_URL}")]

    text, failed = ("".join(proxy.ask(path, {**STREAM_ROUTES[path], "stream": True}, a).response) for a in (good, answer))

    assert text and failed == text + _stream_error(path, INTERNAL_ERROR)
    assert (answer.closed, proxy.manager.begin_calls, proxy.manager.end_calls) == (1, 2, 2)
    [record] = _error_log(caplog)
    assert record.exc_info[0] is requests.ConnectionError


@pytest.mark.parametrize("path", STREAM_ROUTES)
def test_the_word_error_in_a_stream_is_no_error(proxy, caplog, path):
    """An "error" that is null, nested or part of a text does not end the stream."""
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


def test_chat_request_and_answer_are_unchanged(proxy):
    messages = [{"role": "user", "content": "Why?"}]
    tools = [{"type": "function", "function": {"name": "f"}}]
    body = {"messages": messages, "tools": tools, "prompt": "ignored", "options": {"num_predict": 9}}
    sent = {"model": MODEL, "tools": tools, "max_tokens": 9, "messages": messages}
    base = {"model": MODEL, "created_at": CREATED_AT}

    answer = proxy.ask("/api/chat", {**body, "stream": False},
                       LlamaServerAnswer(_completion(content="Because.", reasoning_content="hm")))
    stream = proxy.ask("/api/chat", {**body, "stream": True}, LlamaServerAnswer(chunks=STREAM))

    assert json.dumps(answer) == json.dumps([
        {**base, "done": True, "message": {"role": "assistant", "content": "Because.", "thinking": "hm"},
         "done_reason": "stop", "prompt_eval_count": 7, "eval_count": 2}, 200])
    assert list(stream.response) == [json.dumps({**base, **line}) + "\n" for line in (
        {"message": {"role": "assistant", "thinking": "hm"}, "done": False},
        {"message": {"role": "assistant", "content": "Hel"}, "done": False},
        {"message": {"role": "assistant", "content": "lo"}, "done": False},
        {"message": {"role": "assistant", "content": ""}, "done": True, "done_reason": "stop"})]
    assert proxy.sent == [(f"{BASE_URL}/v1/chat/completions", {**sent, "stream": False}),
                          (f"{BASE_URL}/v1/chat/completions", {**sent, "stream": True})]


@pytest.mark.parametrize("path, body, answer", [
    ("/v1/completions", {"prompt": "Why?", "suffix": "."}, {"choices": [{"text": "Because."}]}),
    ("/v1/embeddings", {"input": "a", "encoding_format": "float"}, _embeddings([1.0], [2.0])),
], ids=["completions", "embeddings"])
def test_v1_request_and_answer_pass_through_unchanged(proxy, path, body, answer):
    assert proxy.ask(path, body, LlamaServerAnswer(answer)) == (answer, 200)
    assert proxy.sent == [(BASE_URL + path, {"model": MODEL, **body})]
