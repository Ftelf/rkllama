"""
Off-device tests for issue #46: a non-stream /api/generate or /api/chat (and their /v1
routes) whose worker does not answer within max_seconds_waiting_worker_response.

Before the fix the timeout branch put the text "Aborted inference by Timeout (<n>
seconds). Try again." into the answer and the request answered HTTP 200, as if the model
had said it. Now it answers the worker timeout error of issue #43: status 504, Ollama's
{"error": ...} or OpenAI's ErrorResponse, and `x-should-retry: false`; tokens read
before the timeout are dropped (a non-stream answer is all or nothing).

The REAL server_utils.py runs on the scripted worker pipe of test_request_log.py.
"""
import json
import logging
import sys

import pytest

from test_request_log import END, ScriptedManager as _ScriptedManager, request_lines
from test_tool_calls import _server_utils, answer_of, route_answer

TIMEOUT_TEXT = "Aborted inference by Timeout"


class ScriptedManager(_ScriptedManager):
    """test_request_log's scripted manager, keeping the pipes it hands out."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pipes = []

    def inference(self, *args, **kwargs):
        pipe = super().inference(*args, **kwargs)
        self.pipes.append(pipe)
        return pipe


@pytest.fixture
def sm(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    module = _server_utils(monkeypatch, [])
    module.variables = sys.modules["rkllama.api.variables"]
    return module


def call(sm, name, manager, openai):
    sm.variables.worker_manager_rkllm = manager
    api = "openai" if openai else "ollama"
    if name == "chat":
        return answer_of(sm, lambda: route_answer(sm.ChatEndpointHandler.handle_request(
            "qwen-test", [{"role": "user", "content": "q"}], stream=False, api=api), openai, False, is_chat=True), openai)
    return answer_of(sm, lambda: route_answer(sm.GenerateEndpointHandler.handle_request(
        "qwen-test", "q", stream=False, api=api), openai, False, is_chat=False), openai)


ROUTES = [("chat", False), ("chat", True), ("generate", False), ("generate", True)]
ROUTE_IDS = ["api-chat", "v1-chat-completions", "api-generate", "v1-completions"]


@pytest.mark.parametrize("name, openai", ROUTES, ids=ROUTE_IDS)
@pytest.mark.parametrize("tokens_before", [[], ["Hel", "lo"]], ids=["no-token", "after-2-tokens"])
def test_a_timed_out_non_stream_request_answers_the_worker_timeout_error(sm, caplog, name, openai, tokens_before):
    manager = ScriptedManager(tokens_before, "timeout")
    response, code = call(sm, name, manager, openai)
    body = json.loads(response.get_data())

    assert code == 504
    assert response.headers.get("x-should-retry") == "false"
    assert list(body) == ["error"], body    # no response / message / choices next to the error
    if openai:
        error = body["error"]
        assert error["type"] == "server_error" and error["code"] == "timeout" and error["param"] is None
        message = error["message"]
    else:
        message = body["error"]
    assert "did not answer within" in message and "qwen-test" in message
    assert TIMEOUT_TEXT not in json.dumps(body)

    pipe = manager.pipes[0]
    assert pipe.aborts == 1 and pipe.closed
    end = [END.search(line) for line in request_lines(caplog) if END.search(line)]
    assert len(end) == 1 and end[0]["outcome"] == "timed out", request_lines(caplog)


@pytest.mark.parametrize("name, openai", ROUTES, ids=ROUTE_IDS)
def test_a_non_stream_answer_in_time_is_unchanged(sm, name, openai):
    manager = ScriptedManager(["Hel", "lo"], "finished")
    response, code = call(sm, name, manager, openai)
    body = json.loads(response.get_data())

    assert code == 200
    assert "x-should-retry" not in response.headers
    if openai:
        choice = body["choices"][0]
        text = choice["message"]["content"] if name == "chat" else choice["text"]
    else:
        text = body["message"]["content"] if name == "chat" else body["response"]
    assert text == "Hello"
