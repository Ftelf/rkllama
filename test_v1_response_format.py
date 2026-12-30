"""The response_format of /v1/chat/completions for an .rkllm model does the same as the format of /api/chat
(Ollama openai/openai.go, FromChatRequest)."""
import json

from test_chat_message_content import CHAT, USER, V1, ConcatenatingTokenizer, ask  # noqa: F401
from test_empty_prompt import LOADED

SCHEMA = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}
WITH_SCHEMA = {"type": "json_schema", "json_schema": {"name": "x", "strict": True, "schema": SCHEMA}}
MESSAGES = [{"role": "system", "content": "S"}, USER, {"role": "assistant", "content": "A"},
            {"role": "user", "content": "V"}]


class PartsTokenizer(ConcatenatingTokenizer):
    """The chat template joins the texts of a list of parts without a separator, like that of Qwen3.5."""
    def apply_chat_template(self, messages, **kwargs):
        return super().apply_chat_template([
            {**message, "content": "".join(part["text"] for part in message["content"])}
            if isinstance(message["content"], list) else message for message in messages])


def _content(path, text, stream):
    if not stream:
        body = json.loads(text)
        return (body if path == CHAT else body["choices"][0])["message"]["content"]
    if path == CHAT:
        return "".join(json.loads(line)["message"]["content"] for line in text.splitlines())
    events = [line.removeprefix("data: ") for line in text.splitlines() if line]
    assert events.pop() == "[DONE]"
    return "".join(json.loads(event)["choices"][0]["delta"].get("content", "") for event in events)


def _result(ask, path, **fields):
    """What the worker gets, and the content for the client without and with a stream."""
    body = {"messages": MESSAGES, **fields}
    contents = []
    for stream in (False, True):
        status, text = ask(path, json.loads(json.dumps({**body, "stream": stream})))
        assert status == 200, text
        contents.append(_content(path, text, stream))
    return ask.prompt(path, body), contents


def test_response_format_does_the_same_as_format_on_api_chat(ask):
    for answer, found in (('Sure: {"a": 1}', '{"a": 1}'), ("no JSON", "no JSON")):
        ask.manager.tokens = [answer[:4], answer[4:]]
        plain, as_json, as_schema = (_result(ask, CHAT, **fields) for fields in ({}, {"format": "json"}, {"format": SCHEMA}))
        assert plain[1] == [answer, answer]
        for (prompt, _, _), contents in (as_json, as_schema):
            assert prompt.startswith(plain[0][0]) and "JSON" in prompt
            assert contents == [found, answer]
        assert as_json[0] != as_schema[0]

        for response_format in ({"type": "json_object"}, {"type": " JSON_Object\n", "json_schema": {"schema": SCHEMA}}):
            assert _result(ask, V1, response_format=response_format) == as_json, response_format
        for response_format in (WITH_SCHEMA, {**WITH_SCHEMA, "type": "JSON_SCHEMA "}):
            assert _result(ask, V1, response_format=response_format) == as_schema, response_format

        assert _result(ask, V1) == _result(ask, V1, format="json") == plain
        for response_format in (None, {}, {"type": None}, {"type": ""}, {"type": "text"}, {"type": "json"},
                                {**WITH_SCHEMA, "type": "text"}, {"json_schema": {"schema": SCHEMA}},
                                {"type": "json_schema"}, {"type": "json_schema", "json_schema": None},
                                {"type": "json_schema", "json_schema": {"name": "x"}},
                                {"type": "json_schema", "json_schema": {"schema": None}}):
            assert _result(ask, V1, response_format=response_format) == plain, response_format


def test_a_wrong_type_in_response_format_is_400_before_the_load(ask):
    wrong = [("response_format must be an object", value) for value in ("json", "", 5, 0, False, [])]
    wrong += [("type must be a string", {"type": value}) for value in (5, 0, False, [], {})]
    wrong += [("json_schema must be an object", {"type": format_type, "json_schema": value})
              for format_type in ("json_schema", "text", None) for value in ("x", "", 0, False, [])]
    for message, response_format in wrong:
        status, text = ask(V1, {"messages": [USER], "response_format": response_format})
        assert (status, json.loads(text)) == (400, {"error": {
            "message": message, "type": "invalid_request_error", "param": "response_format", "code": None}}), response_format
    assert ask.manager.events == []
    ask.prompt(V1, {"messages": [USER], "response_format": WITH_SCHEMA})
    assert ask.manager.events == LOADED


def test_a_content_of_parts_gets_the_instruction_of_a_text(ask):
    ask.manager.tokenizer = lambda model_name, load: PartsTokenizer()

    def prompt(content):
        text, _, images = ask.prompt(V1, {"messages": [{"role": "user", "content": content}],
                                          "response_format": {"type": "json_object"}})
        return text, images

    instruction = prompt("")[0].removeprefix("<user>")
    assert "JSON" in instruction
    parts = [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]
    assert prompt(parts) == ("<user>ab" + instruction, None)
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}}
    assert prompt([parts[0], image]) == ("<user><image>a" + instruction, ["data:image/png;base64,QUJD"])
