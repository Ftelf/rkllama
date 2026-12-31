"""On /api/generate and /api/chat, a request without a prompt or messages loads the model, or unloads
it if keep_alive is 0. The answer is one JSON object, also with "stream": true (Ollama
server/routes.go, GenerateHandler and ChatHandler). /v1/completions has no keep_alive, so it only loads
(openai/openai.go, CompletionRequest)."""
import json
import logging
import re
import sys
import types

import pytest

from test_answer_at_route import _route
from test_api_errors import real_loader
from test_gguf_proxy_busy import PORT, FakeRequest
from test_request_log import ScriptedManager, one_start_and_one_end

MODEL = "m"
ROUTES = {"/api/generate": "generate_ollama", "/api/chat": "chat_ollama", "/v1/completions": "generate_ollama",
          "/v1/chat/completions": "chat_ollama"}
CREATED_AT = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{6}Z")


class LoadManager(ScriptedManager):
    """An unload while the request holds its own busy mark would wait for itself, so it fails here."""
    def __init__(self):
        super().__init__(["a", "b"], "finished")
        self.events = []
        self.busy = 0
        self.keep_alive = []
        self.workers = {MODEL: types.SimpleNamespace(worker_model_info=types.SimpleNamespace(llama_cpp_port=PORT))}

    def load_and_begin_request(self, model_name, options=None, request_id=None):
        self.load_options = options
        self.events.append(("load", model_name))
        if self.load_error is None:
            self.busy += 1
        return self.load_error

    def end_request(self, model_name):
        self.busy -= 1
        self.events.append(("end", model_name))

    def set_keep_alive(self, model_name, seconds):
        assert self.busy == 1
        self.keep_alive.append(seconds)

    def update_last_call_for_model(self, model_name):
        pass

    def unload_when_idle(self, model_name, reason="api", timeout=None):
        assert self.busy == 0, "the unload would wait for its own request"
        self.events.append(("unload", model_name))


LOADED = [("load", MODEL), ("end", MODEL)]
UNLOADED = [("unload", MODEL)]


@pytest.fixture(params=["rkllm", "gguf"])
def ask(request, monkeypatch, tmp_path):
    return _client(monkeypatch, tmp_path, gguf=request.param == "gguf")


def _client(monkeypatch, tmp_path, gguf=False):
    manager = LoadManager()
    server, _ = _route(monkeypatch, tmp_path, manager)
    server.variables.worker_manager_rkllm = manager
    monkeypatch.setattr(server, "is_gguf_model", lambda name: gguf)
    monkeypatch.setattr(server.requests, "post", lambda *args, **kwargs: pytest.fail("a call to llama-server"))
    (tmp_path / MODEL).mkdir()

    def ask(path, body):
        monkeypatch.setattr(server, "request", FakeRequest(path, {"model": MODEL, **body}))
        try:
            answer, status = getattr(server, ROUTES[path])(), 200
            if isinstance(answer, tuple):
                answer, status = answer
        except server.ApiError as e:
            answer, status = server.handle_api_error(e)
        if isinstance(answer, dict):        # Flask turns a dict into a JSON answer
            return status, json.dumps(answer)
        data = answer.response
        return status, data.decode() if isinstance(data, bytes) else "".join(data)

    ask.manager = manager
    ask.server = server
    return ask


def _without_created_at(text):
    body = json.loads(text)                 # one JSON object, no stream of lines
    assert CREATED_AT.fullmatch(body.pop("created_at"))
    return body


def _empty_answer(path, done_reason):
    text = {"message": {"role": "assistant", "content": ""}} if path == "/api/chat" else {"response": ""}
    return {"model": MODEL, **text, "done": True, "done_reason": done_reason}


EMPTY_REQUESTS = [("/api/generate", {}), ("/api/generate", {"prompt": None}), ("/api/generate", {"prompt": ""}),
                  ("/api/chat", {}), ("/api/chat", {"messages": None}), ("/api/chat", {"messages": []})]
EMPTY_IDS = ["generate-missing", "generate-null", "generate-empty", "chat-missing", "chat-null", "chat-empty"]


@pytest.mark.parametrize("stream", [{}, {"stream": True}, {"stream": False}], ids=["default", "stream", "no-stream"])
@pytest.mark.parametrize("path, body", EMPTY_REQUESTS, ids=EMPTY_IDS)
def test_a_request_without_text_loads_the_model(ask, path, body, stream):
    status, text = ask(path, {**body, **stream})
    assert (status, _without_created_at(text)) == (200, _empty_answer(path, "load"))
    assert (ask.manager.events, ask.manager.busy) == (LOADED, 0)


@pytest.mark.parametrize("stream", [{}, {"stream": True}], ids=["default", "stream"])
@pytest.mark.parametrize("path, body", EMPTY_REQUESTS, ids=EMPTY_IDS)
def test_a_request_without_text_and_with_keep_alive_0_unloads_the_model(ask, path, body, stream):
    status, text = ask(path, {**body, **stream, "keep_alive": 0})
    assert (status, _without_created_at(text)) == (200, _empty_answer(path, "unload"))
    assert (ask.manager.events, ask.manager.busy) == (UNLOADED, 0)


# Zero in whole nanoseconds (Ollama api/types.go, Duration.UnmarshalJSON, and time.ParseDuration of
# Go). A negative number means "keep loaded", but "-0.5ns" is 0. 10 ** 400 does not fit a float64
ZERO = [0, 0.0, -0.0, 1e-10, "0", "0s", "-0", "+0h", "0h0m0.0s", ".0s", "0.s", "0.5ns", "0.9ns0.9ns", "-0.5ns"]
NOT_ZERO = [None, 1, -1, 0.5, -1e-10, 1e-9, "5m", "-1s", "1h30m", "1.5h", "1ns", "0.001us", "0.000001ms",
            "0.000000001s", "1\u00b5s", "1\u03bcs", "0s1ms", "-1ns"]
INVALID = [True, False, 10 ** 400, "", "5", "00", "abc", "5 m", " 0", "0\n", "s", ".s", "-", "1d", "1.2.3s", "5M", "\u0665s",
           "9999999h", "9" * 5000 + "s", [], [0], {}]


@pytest.mark.parametrize("path", ["/api/generate", "/api/chat"])
@pytest.mark.parametrize("values, events", [(ZERO, UNLOADED), (NOT_ZERO, LOADED)], ids=["zero", "not-zero"])
def test_only_a_keep_alive_that_go_reads_as_zero_unloads(ask, path, values, events):
    for keep_alive in values:
        ask.manager.events.clear()
        status, _ = ask(path, {"keep_alive": keep_alive})
        assert (status, ask.manager.events) == (200, events), keep_alive


@pytest.mark.parametrize("path", ["/api/generate", "/api/chat"])
@pytest.mark.parametrize("with_text", [False, True], ids=["empty", "with-text"])
def test_an_invalid_keep_alive_is_400_before_any_load_or_unload(ask, path, with_text):
    text = {"prompt": "q", "messages": [{"role": "user", "content": "q"}]} if with_text else {}
    for keep_alive in INVALID:
        status, body = ask(path, {**text, "keep_alive": keep_alive})
        assert status == 400, keep_alive
        assert json.loads(body) == {"error": f"invalid keep_alive value: {json.dumps(keep_alive, ensure_ascii=False)} "
                                             '(must be a number of seconds, or a duration such as "5m", "1h30m" or "0")'}
    assert ask.manager.events == []


@pytest.mark.parametrize("path, body", [
    ("/api/generate", {"prompt": 5}),
    ("/api/generate", {"prompt": "q", "keep_alive": "abc"}),
    ("/api/chat", {"messages": [{"role": "user", "content": "q"}], "keep_alive": "abc"}),
], ids=["prompt", "generate-keep-alive", "chat-keep-alive"])
def test_a_wrong_field_for_a_gguf_model_is_400_also_without_llamacpp(monkeypatch, tmp_path, path, body):
    import rkllama.config
    ask = _client(monkeypatch, tmp_path, gguf=True)
    monkeypatch.setattr(rkllama.config, "get_path", lambda key: None if key == "llamacpp" else str(tmp_path))
    assert ask(path, body)[0] == 400
    assert ask.manager.events == []


@pytest.mark.parametrize("path, text", [("/api/generate", {"prompt": "q"}),
                                        ("/api/chat", {"messages": [{"role": "user", "content": "q"}]})])
@pytest.mark.parametrize("keep_alive", [0, "5m"])
def test_keep_alive_does_not_shorten_the_answer_of_a_request_with_text(monkeypatch, tmp_path, path, text, keep_alive):
    ask = _client(monkeypatch, tmp_path)
    status, body = ask(path, {**text, "stream": False, "keep_alive": keep_alive})
    assert (status, json.loads(body)["done_reason"]) == (200, "stop")
    assert (ask.manager.events, ask.manager.busy) == (LOADED, 0)


@pytest.mark.parametrize("path, text", [("/api/generate", {"prompt": "q"}),
                                        ("/api/chat", {"messages": [{"role": "user", "content": "q"}]})])
def test_a_gguf_request_with_text_and_keep_alive_0_goes_to_llama_server(monkeypatch, tmp_path, path, text):
    ask = _client(monkeypatch, tmp_path, gguf=True)
    sent = []

    def post(url, **kwargs):
        sent.append(url)
        raise ConnectionError("no llama-server here")

    monkeypatch.setattr(sys.modules["requests"], "post", post)
    ask(path, {**text, "keep_alive": 0})
    assert len(sent) == 1
    assert (ask.manager.events, ask.manager.busy) == (LOADED, 0)


@pytest.mark.parametrize("path", ["/api/generate", "/api/chat"])
def test_a_load_without_text_uses_the_options_of_the_request(monkeypatch, tmp_path, path):
    ask = _client(monkeypatch, tmp_path)
    assert ask(path, {"options": {"num_ctx": 1234}})[0] == 200
    assert ask.manager.load_options["num_ctx"] == 1234


@pytest.mark.parametrize("prompt", [[], [1212, 318], ["a"], 0, 5, False, {}, {"text": "a"}],
                         ids=["empty-list", "token-ids", "texts", "zero", "number", "bool", "empty-object", "object"])
@pytest.mark.parametrize("keep_alive", [{}, {"keep_alive": 0}], ids=["load", "unload"])
def test_a_generate_prompt_that_is_no_text_is_400_before_any_load_or_unload(ask, prompt, keep_alive):
    status, body = ask("/api/generate", {"prompt": prompt, **keep_alive})
    assert (status, json.loads(body)) == (400, {"error": "prompt must be a string"})
    assert ask.manager.events == []


def test_a_chat_with_only_a_system_message_still_generates(monkeypatch, tmp_path):
    """The route takes the system message out of the list. The handler then gets an empty list, which
    must not count as a request without messages."""
    ask = _client(monkeypatch, tmp_path)
    status, body = ask("/api/chat", {"messages": [{"role": "system", "content": "s"}], "stream": False,
                                     "keep_alive": 0})
    assert (status, json.loads(body)["message"]["content"]) == (200, "ab")
    assert ask.manager.events == LOADED


@pytest.mark.parametrize("path", ["/api/generate", "/api/chat", "/v1/completions"])
def test_a_failed_load_is_its_error_and_leaves_nothing_busy(ask, path):
    ask.manager.load_error = "no memory"
    status, body = ask(path, {})
    error = json.loads(body)["error"]
    assert (status, error["message"] if path == "/v1/completions" else error) == (
        500, "Failed to load model 'm': no memory")
    assert (ask.manager.events, ask.manager.busy) == ([("load", MODEL)], 0)


def test_a_gguf_model_unloaded_during_the_load_answer_is_500_and_released(monkeypatch, tmp_path):
    ask = _client(monkeypatch, tmp_path, gguf=True)
    ask.manager.workers.clear()
    status, _ = ask("/api/generate", {})
    assert (status, ask.manager.events, ask.manager.busy) == (500, LOADED, 0)


@pytest.mark.parametrize("path", ["/api/generate", "/api/chat"])
@pytest.mark.parametrize("keep_alive", [{}, {"keep_alive": 0}], ids=["load", "unload"])
def test_an_unknown_model_is_404_and_unloads_nothing(monkeypatch, tmp_path, path, keep_alive):
    """Also with keep_alive 0: Ollama looks the model up before the unload (server/routes.go,
    GenerateHandler and ChatHandler)."""
    ask = _client(monkeypatch, tmp_path)
    ask.manager.load_and_begin_request = real_loader(ask.server)
    status, body = ask(path, {"model": "x", **keep_alive})
    assert (status, json.loads(body)) == (404, {"error": "model 'x' not found"})
    assert ask.manager.events == []


@pytest.mark.parametrize("path, body", EMPTY_REQUESTS[::3] + [("/v1/completions", {})],
                         ids=["generate", "chat", "completions"])
def test_a_load_is_one_finished_request_in_the_log(monkeypatch, tmp_path, caplog, path, body):
    caplog.set_level(logging.INFO, logger="rkllama.request")
    assert _client(monkeypatch, tmp_path)(path, body)[0] == 200
    _, end = one_start_and_one_end(caplog)
    assert (end["outcome"], end["tokens"]) == ("finished", "0")


# Ollama middleware/openai.go, CompleteWriter: without stream, one Completion that always has a usage.
# With stream, one chunk with the finish_reason, then [DONE]
V1_CHOICES = [{"text": "", "index": 0, "logprobs": None, "finish_reason": "load"}]


@pytest.mark.parametrize("keep_alive", [{}, {"keep_alive": 0}, {"keep_alive": "bad"}], ids=["none", "zero", "invalid"])
@pytest.mark.parametrize("body", [{}, {"prompt": None}, {"prompt": ""}], ids=["missing", "null", "empty"])
def test_v1_completions_without_a_prompt_loads_and_never_unloads(ask, body, keep_alive):
    status, text = ask("/v1/completions", {**body, **keep_alive})
    answer = json.loads(text)
    assert (answer.pop("id")[:5], type(answer.pop("created"))) == ("cmpl-", int)
    assert (status, answer) == (200, {
        "object": "text_completion", "model": MODEL, "system_fingerprint": "fp_ollama", "choices": V1_CHOICES,
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}})
    assert (ask.manager.events, ask.manager.busy) == (LOADED, 0)


@pytest.mark.parametrize("body", [{}, {"prompt": None}, {"prompt": ""}], ids=["missing", "null", "empty"])
def test_v1_completions_stream_without_a_prompt_is_one_chunk_and_done(ask, body):
    status, text = ask("/v1/completions", {**body, "stream": True, "keep_alive": 0})
    chunk, done, end = text.split("\n\n")
    assert (status, done, end) == (200, "data: [DONE]", "")
    chunk = json.loads(chunk.removeprefix("data: "))
    assert (chunk.pop("id")[:5], type(chunk.pop("created"))) == ("cmpl-", int)
    assert chunk == {"object": "text_completion", "model": MODEL, "system_fingerprint": "fp_ollama",
                     "choices": V1_CHOICES}
    assert (ask.manager.events, ask.manager.busy) == (LOADED, 0)


def test_v1_completions_stream_without_a_prompt_sends_the_usage_on_request(ask):
    """As CompleteWriter: a usage of zeros in both chunks. No timings, because ToTimings (Ollama
    openai/openai.go) returns nil if all counts and durations are 0."""
    status, text = ask("/v1/completions", {"stream": True, "stream_options": {"include_usage": True}})
    *chunks, done, end = text.split("\n\n")
    assert (status, done, end) == (200, "data: [DONE]", "")
    zeros = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    chunks = [json.loads(chunk.removeprefix("data: ")) for chunk in chunks]
    assert [(chunk["choices"], chunk["usage"], "timings" in chunk) for chunk in chunks] == [
        (V1_CHOICES, zeros, False), ([], zeros, False)]


def test_v1_completions_without_a_prompt_refuses_bad_stream_options_before_the_load(ask):
    status, body = ask("/v1/completions", {"stream_options": []})
    assert (status, json.loads(body)["error"]["message"]) == (400, "stream_options must be an object")
    assert ask.manager.events == []


def test_v1_chat_without_messages_stays_400_also_with_keep_alive_0(monkeypatch, tmp_path):
    """Ollama refuses a request without messages (middleware/openai.go, ChatMiddleware)."""
    ask = _client(monkeypatch, tmp_path)
    status, body = ask("/v1/chat/completions", {"messages": [], "keep_alive": 0})
    assert (status, json.loads(body)["error"]["message"], ask.manager.events) == (400, "Missing messages", [])


@pytest.mark.parametrize("messages", [[], [{"role": "user", "content": "q"}]], ids=["empty", "text"])
def test_v1_chat_with_a_bad_keep_alive_is_400_before_the_load(ask, messages):
    status, body = ask("/v1/chat/completions", {"messages": messages, "keep_alive": "bad"})
    error = json.loads(body)["error"]
    assert (status, error["param"], ask.manager.events) == (400, "keep_alive", [])


@pytest.mark.parametrize("path", ["/api/generate", "/api/chat"])
def test_an_unload_uses_the_model_name_without_the_namespace(ask, path):
    status, _ = ask(path, {"model": f"library/{MODEL}", "keep_alive": 0})
    assert (status, ask.manager.events) == (200, UNLOADED)
