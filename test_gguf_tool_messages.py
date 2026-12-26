"""The tool calls and the tool results of /api requests to a .gguf model. The shapes are in Ollama
api/types.go (Message, ToolCall) and llm/llama_server.go (accumulatedToolCalls, llamaServerChatMessage)."""
import json
import logging

import pytest

from test_gguf_generate_embed import STREAM_ROUTES, LlamaServerAnswer, _chunk, _error_log, _completion, proxy
from test_gguf_proxy_busy import MODEL
from test_tool_calls import fu

STREAM = pytest.mark.parametrize("stream", [False, True], ids=["non-stream", "stream"])


def _llama_server_answer(stream, finish_reason, *calls, content=""):
    """``calls`` are (id, name, arguments). As in llama-server, only a stream has an index, and only the
    first piece of a streamed call has the id and the name."""
    if not stream:
        answer = _completion(content=content, tool_calls=[
            {"type": "function", "function": {"name": name, "arguments": arguments}, **({"id": call_id} if call_id else {})}
            for call_id, name, arguments in calls])
        answer["choices"][0]["finish_reason"] = finish_reason
        return LlamaServerAnswer(answer)
    chunks = [_chunk(content=content)]
    for index, (call_id, name, arguments) in enumerate(calls):
        half = len(arguments) // 2
        chunks += [_chunk(tool_calls=[piece]) for piece in (
            {"index": index, **({"id": call_id} if call_id else {}), "type": "function", "function": {"name": name}},
            {"index": index, "function": {"arguments": arguments[:half]}},
            {"index": index, "function": {"arguments": arguments[half:]}})]
    return LlamaServerAnswer(chunks=chunks + [_chunk(finish_reason)])


@STREAM
@pytest.mark.parametrize("finish_reason, done_reason", [("tool_calls", "stop"), ("stop", "stop"), ("length", "length")])
def test_each_complete_call_reaches_the_client_in_the_form_of_ollama(proxy, stream, finish_reason, done_reason):
    answer = proxy.ask("/api/chat", {**STREAM_ROUTES["/api/chat"], "stream": stream}, _llama_server_answer(
        stream, finish_reason, ("c1", "weather", '{"city": "Paris"}'), ("c2", "now", ""), (None, "now", " ")))

    lines = [json.loads(line) for line in answer.response] if stream else [answer[0]]
    assert [call for line in lines for call in line["message"].get("tool_calls", [])] == [
        {"id": "c1", "function": {"index": 0, "name": "weather", "arguments": {"city": "Paris"}}},
        {"id": "c2", "function": {"index": 1, "name": "now", "arguments": {}}},
        {"function": {"index": 2, "name": "now", "arguments": {}}}]
    assert [(line["done"], line.get("done_reason")) for line in lines] == [(False, None)] * stream + [(True, done_reason)]


@STREAM
@pytest.mark.parametrize("path", ["/api/chat", "/api/generate"])
def test_a_cut_call_fails_the_request_and_only_its_name_is_shown(proxy, caplog, path, stream):
    """The complete call before the cut one is lost too, as in Ollama."""
    caplog.set_level(logging.INFO)
    message = 'llama-server returned invalid tool call arguments for "weather"'
    answer = _llama_server_answer(stream, "length", ("c1", "now", "{}"), ("c2", "weather", '{"city": "secret'), content="Hi")
    body = {**STREAM_ROUTES[path], "stream": stream}

    if stream:
        text, error = [json.loads(line) for line in proxy.ask(path, body, answer).response]
        assert (text["message"]["content"] if path == "/api/chat" else text["response"]) == "Hi"
        assert error == {"error": message}
    else:
        assert proxy.ask_error(path, body, answer) == ({"error": message}, 500)

    [record] = _error_log(caplog)
    assert MODEL in record.getMessage() and message in record.getMessage()
    assert "secret" not in caplog.text
    assert not hasattr(proxy.manager.workers[MODEL], "pipe_closed_without_result")
    assert (proxy.manager.begin_calls, proxy.manager.end_calls) == (1, 1)


@pytest.mark.parametrize("arguments", ["abc", "null", "[1]", '"{}"', '{"a": NaN}'])
def test_arguments_that_are_no_json_object_are_an_error(fu, arguments):
    with pytest.raises(fu.ToolCallArgumentsError):
        fu._ollama_tool_calls([{"id": "c1", "function": {"name": "f", "arguments": arguments}}])


def _messages(fu, *messages):
    return fu.ollama_to_openai_chat({"model": "m", "messages": list(messages)})["messages"]


def _calls(*ids):
    return {"role": "assistant", "content": "", "tool_calls": [
        {**({"id": call_id} if call_id else {}), "function": {"name": "f", "arguments": {}}} for call_id in ids]}


def test_the_ids_of_calls_and_results_stay(fu):
    """A result without an id gets the first open call that no result directly after it names."""
    sent = [(None, "1"), ("a", "2"), ("old", "3"), ("d", "4"), (None, "5")]
    calls, *results = _messages(fu, _calls("a", "b", "c", "d"), *(
        {"role": "tool", "content": text, **({"tool_call_id": call_id} if call_id else {})} for call_id, text in sent))
    assert [call["id"] for call in calls["tool_calls"]] == ["a", "b", "c", "d"]
    assert [(result["role"], result["tool_call_id"], result["content"]) for result in results] == [
        ("tool", "b", "1"), ("tool", "a", "2"), ("tool", "old", "3"), ("tool", "d", "4"), ("tool", "c", "5")]

    no_id, named = {"role": "tool", "content": "1"}, {"role": "tool", "tool_call_id": "a", "content": "2"}
    assert [message["role"] for message in _messages(fu, _calls("a"), no_id, named)] == ["assistant", "user", "tool"]
    next_turn_has_the_same_id = _messages(fu, _calls("a"), no_id, _calls("a"), named)
    assert [message.get("tool_call_id") for message in next_turn_has_the_same_id] == [None, "a", None, "a"]


def test_two_calls_with_the_same_id_get_one_result_each(fu):
    _, *results = _messages(fu, _calls("a", "a"), {"role": "tool", "content": "1"},
                            {"role": "tool", "tool_call_id": "a", "content": "2"})
    assert [(result["role"], result.get("tool_call_id")) for result in results] == [("tool", "a"), ("tool", "a")]


def test_without_ids_the_order_decides(fu):
    calls, *results = _messages(fu, _calls(None, None), {"role": "tool", "tool_call_id": "", "content": "1"},
                                *[{"role": "tool", "content": text} for text in "23"])
    ids = [call["id"] for call in calls["tool_calls"]]
    assert len(set(ids)) == 2
    assert results == [*({"role": "tool", "tool_call_id": call_id, "content": text} for call_id, text in zip(ids, "12")),
                       {"role": "user", "content": "Tool result:\n\n3"}]
