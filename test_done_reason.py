"""
Off-device tests for the end reason of an answer (issue #109).

As Ollama v0.40.21 (docs/specs/ollama-v0.40.21): done_reason is "length" for an answer that the token
limit cut and "stop" for any other one, also after a tool call (server/routes.go; docs/api.md, "Chat
request (with tools)"). /v1/chat/completions turns "stop" into "tool_calls" after a tool call, so
"length" wins (openai/openai.go, ToChatCompletion and FinishChunk).
Before: a cut answer said "stop", and a tool call on /api/chat said "tool_calls".

The REAL handlers and converters run with a scripted worker (test_request_log.py). The worker reports
5 tokens: the runtime counts one less than the limit at a cut, so a limit of 6 is a cut.
"""
import json

import pytest

from test_request_log import ScriptedManager, chat, drain, generate, one_start_and_one_end, sm  # noqa: F401
from test_tool_calls import JSON_CALL, PARIS_CALL, WEATHER_TOOLS, XML_CALL, _load_format_utils

CUT = {"max_new_tokens": "6"}
NOT_CUT = [None, {"max_new_tokens": "7"}, {"max_new_tokens": "0"}, {"max_new_tokens": "-1"}]
STREAM = pytest.mark.parametrize("stream", [False, True], ids=["complete", "stream"])
API = pytest.mark.parametrize("openai", [False, True], ids=["api", "v1"])


def answer(sm, handler, stream, openai, options, tokens=("a", "b"), **kwargs):
    """(end reasons of all chunks, tool calls) of one answer. A non-stream answer is one chunk."""
    result = drain(handler(sm, ScriptedManager(list(tokens), "finished"), stream, options=options, openai=openai,
                           **kwargs), stream)
    if stream:
        text = "".join(result)
        lines = [line.removeprefix("data: ") for line in text.splitlines() if line and "[DONE]" not in line]
    else:
        response, status = result
        assert status == 200
        lines = [response.get_data()]
    chunks = [json.loads(line) for line in lines]
    if openai:
        chunks = [chunk["choices"][0] for chunk in chunks]
    messages = [chunk.get("message") or chunk.get("delta") or {} for chunk in chunks]
    calls = [call for message in messages for call in message.get("tool_calls") or []]
    return [chunk.get("finish_reason" if openai else "done_reason") for chunk in chunks], calls


def assert_only_the_last(reasons, expected):
    assert reasons == [None] * (len(reasons) - 1) + [expected]


@STREAM
@API
@pytest.mark.parametrize("handler", [chat, generate])
@pytest.mark.parametrize("options, reason", [(CUT, "length")] + [(options, "stop") for options in NOT_CUT],
                         ids=["cut", "no-limit", "below", "zero", "negative"])
def test_the_reason_is_length_only_at_the_token_limit(sm, caplog, handler, openai, stream, options, reason):
    reasons, _ = answer(sm, handler, stream, openai, options)
    assert_only_the_last(reasons, reason)
    _, end = one_start_and_one_end(caplog)
    assert end["outcome"] == ("token limit" if reason == "length" else "finished"), "the log and the answer disagree"


@STREAM
@pytest.mark.parametrize("handler", [chat, generate])
def test_a_run_that_the_worker_reports_as_aborted_is_no_token_limit(sm, handler, stream):
    result = drain(handler(sm, ScriptedManager([], "aborted"), stream, options=CUT), stream)
    last = result[-1] if stream else result[0].get_data()
    assert json.loads(last)["done_reason"] == "stop"


@STREAM
@pytest.mark.parametrize("call", [JSON_CALL, XML_CALL], ids=["json", "xml"])
@pytest.mark.parametrize("openai, options, reason", [
    (False, None, "stop"), (True, None, "tool_calls"), (False, CUT, "length"), (True, CUT, "length"),
], ids=["api", "v1", "api-cut", "v1-cut"])
def test_the_reason_after_a_tool_call(sm, stream, call, openai, options, reason):
    reasons, calls = answer(sm, chat, stream, openai, options, tokens=[call], tools=WEATHER_TOOLS)
    assert_only_the_last(reasons, reason)
    assert [c["function"]["name"] for c in calls] == [PARIS_CALL[0]["function"]["name"]]


def test_a_tool_call_does_not_change_the_reason_of_the_next_stream(sm):
    assert answer(sm, chat, True, True, None, tokens=[JSON_CALL], tools=WEATHER_TOOLS)[0][-1] == "tool_calls"
    assert answer(sm, chat, True, True, None)[0][-1] == "stop"


# --- .gguf models: the answer of llama-server on /api/chat -----------------------------------

CALL = {"index": 0, "id": "c", "type": "function", "function": {"name": "f", "arguments": '{"a": 1}'}}


@pytest.fixture
def fu(monkeypatch):
    return _load_format_utils(monkeypatch, "_test_done_reason_format_utils")


@pytest.mark.parametrize("finish_reason, reason", [("tool_calls", "stop"), ("stop", "stop"), ("length", "length")])
def test_a_gguf_answer_has_no_reason_tool_calls(fu, finish_reason, reason):
    message = {"role": "assistant", "content": None, "tool_calls": [CALL]}
    out = fu.openai_to_ollama_response({"model": "m", "choices": [{"message": message, "finish_reason": finish_reason}]})
    assert (out["done"], out["done_reason"]) == (True, reason)
    assert out["message"]["tool_calls"] == [{"function": {"name": "f", "arguments": {"a": 1}}}]


@pytest.mark.parametrize("delta, finish_reason, reason", [
    ({"tool_calls": [CALL]}, "tool_calls", "stop"), ({"content": "x"}, "stop", "stop"), ({"content": "x"}, "length", "length"),
])
def test_a_gguf_stream_has_one_done_line_with_a_reason(fu, delta, finish_reason, reason):
    """Before, the done line after a tool call had no done_reason."""
    converter = fu.OpenAIToOllamaStreamConverter()
    lines = [json.dumps({"model": "m", "choices": [choice]}) for choice in (
        {"delta": delta, "finish_reason": None}, {"delta": {}, "finish_reason": finish_reason})]
    chunks = [chunk for line in lines + ["[DONE]"] for chunk in converter.process_line(f"data: {line}")]
    assert_only_the_last([chunk.get("done_reason") for chunk in chunks], reason)
    assert [chunk["done"] for chunk in chunks] == [False] * (len(chunks) - 1) + [True]


def test_a_gguf_stream_that_ends_without_a_finish_reason_claims_none(fu):
    converter = fu.OpenAIToOllamaStreamConverter()
    line = json.dumps({"model": "m", "choices": [{"delta": {"content": "x"}, "finish_reason": None}]})
    *_, done = [chunk for text in (line, "[DONE]") for chunk in converter.process_line(f"data: {text}")]
    assert done["done"] is True and "done_reason" not in done
