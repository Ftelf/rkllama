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


def test_calls_and_results_keep_what_the_client_sent_and_get_nothing_new(fu):
    calls, *results = _messages(
        fu, _calls("a", None), {"role": "tool", "tool_name": "", "content": "1"}, {"role": "tool", "tool_call_id": "", "tool_name": "f", "content": "2"},
        {"role": "tool", "tool_call_id": "a", "content": "3"}, {"role": "tool", "tool_call_id": "old", "content": "4"})
    assert [call.get("id", "missing") for call in calls["tool_calls"]] == ["a", "missing"]
    assert results == [
        {"role": "tool", "content": "1"}, {"role": "tool", "name": "f", "content": "2"},
        {"role": "tool", "tool_call_id": "a", "content": "3"}, {"role": "tool", "tool_call_id": "old", "content": "4"}]


IMAGE_PART = {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,QUJD"}}


def test_the_images_of_calls_and_results_reach_llama_server(fu):
    result = {"role": "tool", "content": "chart", "images": ["QUJD"]}
    png = "data:image/png;base64,QUJD"
    calls, answered, without_id = _messages(fu, {**_calls("a"), "content": "look", "images": [png]},
                                           {**result, "tool_call_id": "a"}, result)
    assert [call["id"] for call in calls["tool_calls"]] == ["a"]
    assert calls["content"] == [{"type": "text", "text": "look"}, {"type": "image_url", "image_url": {"url": png}}]
    assert answered == {"role": "tool", "tool_call_id": "a", "content": [{"type": "text", "text": "chart"}, IMAGE_PART]}
    assert without_id == {"role": "tool", "content": answered["content"]}

    [only_images] = _messages(fu, {"role": "tool", "tool_call_id": "a", "content": None, "images": ["QUJD", png]})
    assert only_images["content"] == [IMAGE_PART, {"type": "image_url", "image_url": {"url": png}}]


def test_null_options_and_a_null_content_are_empty(proxy, fu):
    for path in ("/api/chat", "/api/generate"):
        for body in ({}, {"options": None}):
            proxy.ask(path, {**STREAM_ROUTES[path], "stream": False, **body}, LlamaServerAnswer(_completion(content="Hi")))
        assert proxy.sent[-1] == proxy.sent[-2]

    assert _messages(fu, {"role": "tool", "content": None}) == [{"role": "tool", "content": ""}]
    calls, user = _messages(fu, {**_calls("a"), "content": "look"}, {"role": "user", "content": None})
    assert (calls["content"], user["content"]) == ("look", "")
