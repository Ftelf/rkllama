import json
import logging
import sys

import pytest

from test_request_log import (END, FINISHED, ScriptedManager as _ScriptedManager, ScriptedPipe, one_start_and_one_end,
                              request_lines)
from test_tool_calls import _server_utils, answer_of, route_answer


class ScriptedManager(_ScriptedManager):
    def __init__(self, *args, pipe_class=ScriptedPipe, **kwargs):
        super().__init__(*args, **kwargs)
        self.pipes = []
        self.pipe_class = pipe_class

    def inference(self, model_name, prompt, prompt_cache_file, options, request_id=None):
        self.request_ids.append(request_id)
        pipe = self.pipe_class(self.tokens, self.ending, self.final)
        self.pipes.append(pipe)
        return pipe


@pytest.fixture
def sm(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    module = _server_utils(monkeypatch, [])
    module.variables = sys.modules["rkllama.api.variables"]
    return module


def call(sm, name, manager, openai, stream=True):
    sm.variables.worker_manager_rkllm = manager
    api = "openai" if openai else "ollama"
    if name == "chat":
        return answer_of(sm, lambda: route_answer(sm.ChatEndpointHandler.handle_request(
            "qwen-test", [{"role": "user", "content": "q"}], stream=stream, api=api), openai, stream, is_chat=True), openai)
    return answer_of(sm, lambda: route_answer(sm.GenerateEndpointHandler.handle_request(
        "qwen-test", "q", stream=stream, api=api), openai, stream, is_chat=False), openai)


def read_stream(result, openai):
    lines = [line for line in result.response]
    if not openai:
        return [json.loads(line) for line in lines if line.strip()]
    out = []
    for line in lines:
        payload = line.strip()[len("data: "):]
        out.append(payload if payload == "[DONE]" else json.loads(payload))
    return out


def text_of(chunk, name, openai):
    if openai:
        choices = chunk.get("choices") or [{}]
        return (choices[0].get("delta") or {}).get("content", "") if name == "chat" else choices[0].get("text", "")
    return chunk["message"]["content"] if name == "chat" else chunk["response"]


def end_line(caplog):
    ends = [END.search(line) for line in request_lines(caplog) if END.search(line)]
    assert len(ends) == 1, request_lines(caplog)
    return ends[0]


ROUTES = [("chat", False), ("chat", True), ("generate", False), ("generate", True)]
ROUTE_IDS = ["api-chat", "v1-chat-completions", "api-generate", "v1-completions"]


@pytest.mark.parametrize("name, openai", ROUTES, ids=ROUTE_IDS)
def test_a_stream_that_times_out_before_its_first_token_answers_the_worker_timeout_error(sm, caplog, name, openai):
    manager = ScriptedManager([], "timeout")
    result = call(sm, name, manager, openai)

    assert isinstance(result, tuple), "the stream started although the worker never answered"
    response, code = result
    body = json.loads(response.get_data())
    assert code == 504
    assert response.headers.get("x-should-retry") == "false"
    assert list(body) == ["error"], body
    message = body["error"]["message"] if openai else body["error"]
    if openai:
        assert body["error"]["code"] == "timeout" and body["error"]["type"] == "api_error"
    assert "did not answer within" in message and "qwen-test" in message
    pipe = manager.pipes[0]
    assert pipe.aborts == 1 and pipe.closed
    assert end_line(caplog)["outcome"] == "timed out"


@pytest.mark.parametrize("ending, message, outcome", [
    ("error", "the model failed", "error"),
    ("dead", "The model worker closed the connection without a result. Check the rkllama server log.", "worker dead"),
], ids=["error", "dead-worker"])
@pytest.mark.parametrize("name, openai", ROUTES, ids=ROUTE_IDS)
def test_a_stream_whose_first_message_is_a_worker_error_answers_like_a_complete_answer(sm, caplog, name, openai,
                                                                                       ending, message, outcome):
    manager = ScriptedManager([], ending)
    result = call(sm, name, manager, openai)

    assert isinstance(result, tuple), "the stream started although the worker sent no token"
    response, code = result
    error = {"message": message, "type": "api_error", "param": None, "code": None} if openai else message
    assert (code, json.loads(response.get_data())) == (500, {"error": error})
    assert (manager.pipes[0].closed, manager.pipes[0].aborts, manager.ended) == (True, 0, 1)
    _, end = one_start_and_one_end(caplog)
    assert (end["outcome"], end["tokens"]) == (outcome, "-")

    complete, complete_code = call(sm, name, ScriptedManager([], ending), openai, stream=False)
    assert (complete_code, complete.get_data()) == (code, response.get_data())


@pytest.mark.parametrize("name, openai", ROUTES, ids=ROUTE_IDS)
def test_a_stream_that_times_out_after_two_tokens_keeps_them_and_ends_with_an_error(sm, caplog, name, openai):
    manager = ScriptedManager(["Hel", "lo"], "timeout")
    chunks = read_stream(call(sm, name, manager, openai), openai)

    assert [text_of(c, name, openai) for c in chunks[:2]] == ["Hel", "lo"]
    if openai:
        # [DONE] follows the error (Ollama middleware/openai.go, writeMidStreamError)
        assert len(chunks) == 4 and chunks[-1] == "[DONE]", chunks
        last = chunks[-2]
        assert last["error"]["type"] == "api_error" and last["error"]["param"] is None
        message = last["error"]["message"]
        assert all(c.get("choices", [{}])[0].get("finish_reason") in (None,) for c in chunks[:2])
    else:
        last = chunks[-1]
        assert len(chunks) == 3, chunks
        assert list(last) == ["error"], last
        message = last["error"]
        assert not any(c.get("done") for c in chunks), "a final success chunk was sent"
    assert "did not answer within" in message
    pipe = manager.pipes[0]
    assert pipe.aborts == 1 and pipe.closed
    end = end_line(caplog)
    assert end["outcome"] == "timed out" and end["tokens"] == "2"


@pytest.mark.parametrize("name, openai", ROUTES, ids=ROUTE_IDS)
def test_a_stream_that_finishes_in_time_is_unchanged(sm, name, openai):
    manager = ScriptedManager(["Hel", "lo"], "finished", (FINISHED, 7, 2, 10, 20))
    chunks = read_stream(call(sm, name, manager, openai), openai)

    assert "".join(text_of(c, name, openai) for c in chunks if isinstance(c, dict)) == "Hello"
    assert not any(isinstance(c, dict) and "error" in c for c in chunks)
    if openai:
        assert chunks[-1] == "[DONE]"
    else:
        assert chunks[-1]["done"] is True


class SlowFirstAnswerPipe(ScriptedPipe):
    """The first poll moves the fake clock of the test by FIRST_WAIT seconds, like a long prefill."""
    FIRST_WAIT = 30.0
    clock = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.polled = False

    def poll(self, timeout=None):
        if not self.polled:
            self.polled = True
            self.clock[0] += self.FIRST_WAIT
        return super().poll(timeout)


@pytest.mark.parametrize("name", ["chat", "generate"])
def test_the_total_duration_still_counts_the_wait_for_the_first_token(sm, monkeypatch, name):
    clock = [1_000_000.0]
    monkeypatch.setattr(sm.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(SlowFirstAnswerPipe, "clock", clock)
    manager = ScriptedManager(["Hel", "lo"], "finished", (FINISHED, 7, 2, 10, 20), pipe_class=SlowFirstAnswerPipe)
    chunks = read_stream(call(sm, name, manager, False), False)
    assert chunks[-1]["done"] is True
    assert chunks[-1]["total_duration"] >= SlowFirstAnswerPipe.FIRST_WAIT * 1e9, chunks[-1]


@pytest.mark.parametrize("name", ["chat", "generate"])
def test_a_worker_error_line_reaches_a_v1_stream_as_an_openai_error(sm, name):
    manager = ScriptedManager(["Hel"], "error")
    chunks = read_stream(call(sm, name, manager, True), True)
    assert chunks[-2:] == [{"error": {"message": "the model failed", "type": "api_error", "param": None, "code": None}},
                           "[DONE]"], chunks
    assert chunks.count("[DONE]") == 1
