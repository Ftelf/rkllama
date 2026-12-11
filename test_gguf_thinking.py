"""
Off-device tests for issue #231: a non-stream .gguf /api/chat answer keeps the model's
thinking.

llama-server answers in OpenAI format; openai_to_ollama_response (format_utils.py)
converts the non-stream answer for /api clients. Ollama v0.40.21 puts the thinking in
message.thinking and omits it when empty (docs/specs/ollama-v0.40.21/api/types.go,
Message.Thinking, omitempty). The stream converter (OpenAIToOllamaStreamConverter) already
maps reasoning_content, then reasoning, then thinking; the non-stream side uses the same
keys in the same order.

The REAL format_utils.py is loaded with the harness of test_tool_calls.py.
"""
import json

import pytest

from test_tool_calls import _load_format_utils


@pytest.fixture
def fu(monkeypatch):
    return _load_format_utils(monkeypatch, "_test_gguf_thinking_format_utils")


def _answer(**message_fields):
    message = {"role": "assistant", "content": "4", **message_fields}
    return {
        "created": 0,
        "model": "m",
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 1},
    }


@pytest.mark.parametrize("key", ["reasoning_content", "reasoning", "thinking"])
def test_each_reasoning_key_becomes_message_thinking(fu, key):
    out = fu.openai_to_ollama_response(_answer(**{key: "2+2"}))
    assert out["message"] == {"role": "assistant", "content": "4", "thinking": "2+2"}


def test_reasoning_key_precedence_matches_stream_converter(fu):
    fields = {"reasoning_content": "rc", "reasoning": "r", "thinking": "t"}
    out = fu.openai_to_ollama_response(_answer(**fields))
    assert out["message"]["thinking"] == "rc"

    out = fu.openai_to_ollama_response(_answer(reasoning_content="", reasoning="r", thinking="t"))
    assert out["message"]["thinking"] == "r"

    # The stream converter picks the same value for the same fields.
    line = "data: " + json.dumps({"model": "m", "choices": [{"index": 0, "delta": fields}]})
    chunks = fu.OpenAIToOllamaStreamConverter().process_line(line)
    thinking = [c["message"]["thinking"] for c in chunks if "thinking" in c.get("message", {})]
    assert thinking == ["rc"]


@pytest.mark.parametrize("fields", [{}, {"reasoning_content": None}, {"reasoning_content": ""}, {"thinking": ""}])
def test_no_thinking_key_when_reasoning_absent_or_empty(fu, fields):
    out = fu.openai_to_ollama_response(_answer(**fields))
    assert "thinking" not in out["message"]
    assert out["message"]["content"] == "4"


def test_thinking_kept_next_to_tool_calls(fu):
    tool_calls = [{"id": "c1", "type": "function",
                   "function": {"name": "f", "arguments": "{\"a\": 1}"}}]
    out = fu.openai_to_ollama_response(_answer(content=None, reasoning_content="plan", tool_calls=tool_calls))
    assert out["message"] == {
        "role": "assistant",
        "content": "",
        "thinking": "plan",
        "tool_calls": [{"function": {"name": "f", "arguments": {"a": 1}}}],
    }
