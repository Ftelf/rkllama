"""A chat template can refuse messages with raise_exception.

If it refuses the system role, the system prompt goes in front of the next message (llama.cpp b12973,
common/chat.cpp, system_message_not_supported). After any other refusal, the template gets the messages
once more with the neighbours of one role as one message. If it refuses them too, the answer is a 500 with
the text of the template (Ollama server/routes.go, ChatHandler).
"""
import json
import logging

import pytest

from test_chat_message_content import CALL, CHAT, GENERATE, USER, V1, ConcatenatingTokenizer, ask, texts  # noqa: F401
from test_empty_prompt import MODEL
from test_tool_calls import WEATHER_TOOLS

V1_GENERATE = "/v1/completions"
SYSTEM = {"role": "system", "content": "S"}
EMPTY = {"role": "system", "content": ""}
ANSWER = {"role": "assistant", "content": "A"}
FIXED_TEXT = "Internal server error; details are in the rkllama server log"

# transformers raises this class for raise_exception. A fake, because the off-device tests run without jinja2
TemplateError = type("TemplateError", (Exception,), {"__module__": "jinja2.exceptions"})
UndefinedError = type("UndefinedError", (TemplateError,), {"__module__": "jinja2.exceptions"})


def refuses_system(text):
    def error(messages):
        if messages[0]["role"] == "system":
            return TemplateError(text)
    return error


def needs_user(messages):
    if all(message["role"] != "user" for message in messages):
        return TemplateError("No user query found in messages.")


def one_call_only(messages):
    if any(len(message.get("tool_calls", [])) > 1 for message in messages):
        return TemplateError("This model only supports single tool-calls at once!")


def use_template(ask, error_of):  # noqa: F811
    """Returns a list that gets the messages and the arguments of each render."""
    renders = []

    class Tokenizer(ConcatenatingTokenizer):
        def apply_chat_template(self, messages, **kwargs):
            renders.append((messages, kwargs))
            error = error_of(messages)
            if error:
                raise error
            return super().apply_chat_template(messages, **kwargs)

    ask.manager.tokenizer = lambda model_name, load: Tokenizer()
    return renders


@pytest.mark.parametrize("text", ["System role not supported", "Conversation roles must alternate"])
def test_a_refused_system_prompt_goes_in_front_of_the_next_message(ask, tmp_path, text):  # noqa: F811
    renders = use_template(ask, refuses_system(text))
    parts = texts("P", "Q")
    for path in (CHAT, V1):
        for messages, prompt in (
            ([SYSTEM, USER, ANSWER, USER], "<user>S\nU<assistant>A<user>U"),
            ([SYSTEM, ANSWER, USER], "<assistant>S\nA<user>U"),
            ([SYSTEM], "<user>S"),
            ([EMPTY, USER], "<user>U"),
            ([EMPTY], "<user>"),
        ):
            assert ask.prompt(path, {"messages": messages})[0] == prompt, (path, messages)
    assert ask.prompt(V1, {"messages": [{**SYSTEM, "content": parts}, USER]})[0] == "<user>P\n\nQ\nU"
    assert ask.prompt(V1, {"messages": [{**SYSTEM, "content": parts}]})[0] == "<user>P\n\nQ"
    assert ask.prompt(V1, {"messages": [{**SYSTEM, "content": [{"type": "text", "text": ""}]}, USER]})[0] == "<user>U"
    assert ask.prompt(V1, {"messages": [SYSTEM, {**USER, "content": parts}]})[0] == "<user>S\nP<user>Q"
    assert ask.prompt(CHAT, {"messages": [SYSTEM, {**USER, "images": ["QUJD"]}]})[0] == "<user>S\n<image>U"
    assert ask.prompt(GENERATE, {"prompt": "U", "system": "S"})[0] == "<user>S\nU"
    for think in (True, False):
        renders.clear()
        ask.prompt(CHAT, {"messages": [SYSTEM, USER], "tools": WEATHER_TOOLS, "think": think})
        assert [(kwargs["tools"], kwargs["enable_thinking"]) for _, kwargs in renders] == [(WEATHER_TOOLS, think)] * 2
    (tmp_path / MODEL / "Modelfile").write_text('SYSTEM="D"\n')
    assert ask.prompt(V1_GENERATE, {"prompt": "U"})[0] == "<user>D\nU"
    assert ask.prompt(CHAT, {"messages": [USER]})[0] == "<user>D\nU"


def test_chats_with_different_system_prompts_have_different_cache_names(ask):  # noqa: F811
    use_template(ask, refuses_system("System role not supported"))
    for rest in ([USER], [ANSWER, USER]):
        for stream in (False, True):
            names = {ask.prompt(CHAT, {"messages": [{**SYSTEM, "content": text}] + rest, "stream": stream})[1]
                     for text in ("S", "T")}
            assert len(names) == 2, (rest, stream)


@pytest.mark.parametrize("error_of, text, messages", [
    (needs_user, "No user query found in messages.", [SYSTEM]),
    (needs_user, "No user query found in messages.", [EMPTY]),
    (one_call_only, "This model only supports single tool-calls at once!",
     [USER, {**ANSWER, "tool_calls": [CALL, CALL]}, {"role": "tool", "content": "1"}, {"role": "tool", "content": "2"}]),
], ids=["only-system", "only-empty-system", "two-calls"])
def test_any_other_refusal_is_a_500_with_the_text_of_the_template(ask, monkeypatch, caplog, error_of, text, messages):  # noqa: F811
    use_template(ask, error_of)
    monkeypatch.setattr(ask.manager, "inference", lambda *args, **kwargs: pytest.fail("a task for the worker"))
    message = f"The chat template of model '{MODEL}' refused the request: {text}"
    for path, error in ((CHAT, message), (V1, {"message": message, "type": "api_error", "param": None, "code": None})):
        for stream in (False, True):
            caplog.clear()
            status, answer = ask(path, json.loads(json.dumps({"messages": messages, "stream": stream})))
            assert (status, json.loads(answer)) == (500, {"error": error}), (path, stream)
            assert [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR] == [message]


def test_a_refused_thinking_level_is_a_500_with_the_text_of_the_template(ask):  # noqa: F811
    def refuses_medium(messages):
        if renders[-1][1].get("reasoning_effort") == "medium":
            return TemplateError("Unknown effort")

    renders = use_template(ask, refuses_medium)
    message = f"The chat template of model '{MODEL}' refused the request: Unknown effort"
    for messages in ([USER], [SYSTEM, USER]):
        status, answer = ask(CHAT, {"messages": messages, "stream": False, "think": "medium"})
        assert (status, json.loads(answer)) == (500, {"error": message}), messages
        ask.prompt(CHAT, {"messages": messages, "think": "low"})


def test_any_other_exception_of_the_template_is_the_fixed_500(ask):  # noqa: F811
    for error in (UndefinedError("'x' is undefined"), TypeError("a text of Python")):
        use_template(ask, lambda messages: error)
        for path, body in ((CHAT, {"messages": [SYSTEM, USER]}), (GENERATE, {"prompt": "U"})):
            status, answer = ask(path, body)
            assert (status, json.loads(answer)) == (500, {"error": FIXED_TEXT}), (path, error)


def test_a_template_that_accepts_the_system_role_gets_the_system_message(ask):  # noqa: F811
    for path in (CHAT, V1):
        assert ask.prompt(path, {"messages": [SYSTEM, USER]})[0] == "<system>S<user>U"
        assert ask.prompt(path, {"messages": [EMPTY]})[0] == "<system>"
        assert ask.prompt(path, {"messages": [EMPTY, EMPTY]})[0] == "<system>"
        assert ask.prompt(path, {"messages": [EMPTY, USER]}) == ask.prompt(path, {"messages": [USER]})


def in_turn(messages):
    """Like the chat template of Gemma 3, but it lets a tool message pass."""
    turns = [message["role"] == "user" for message in messages if message["role"] not in ("system", "tool")]
    if turns != [index % 2 == 0 for index in range(len(turns))]:
        return TemplateError("Conversation roles must alternate")


def in_turn_without_calls(messages):
    """Like the chat template of Mistral 0.3, which does not count the messages with tool calls."""
    return in_turn([message for message in messages if not message.get("tool_calls")])


def _called(content, **fields):
    return {"role": "assistant", "content": content, "tool_calls": [CALL], **fields}


@pytest.mark.parametrize("path, messages, expected", [
    (V1, [{**USER, "content": texts("a", "b")}], "<user>a\n\nb"),
    (V1, [SYSTEM, {**USER, "content": texts("a", "b")}, {**ANSWER, "content": texts("c", "d")}, USER],
     "<system>S<user>a\n\nb<assistant>c\n\nd<user>U"),
    (V1, [{**USER, "content": "a"}, USER, USER], "<user>a\n\nU\n\nU"),
    (CHAT, [{**USER, "content": "a"}, USER, {**USER, "content": ""}], "<user>a\n\nU\n\n"),
    (CHAT, [{**USER, "images": ["QUJD"]}, {**USER, "images": ["QUJD"]}], "<user>U\n\n<image><image>U"),
    (CHAT, [USER, USER, _called("a"), {"role": "tool", "content": "1"}, {"role": "tool", "content": "2"}],
     "<user>U\n\nU<assistant>a[tool_calls]<tool>1<tool>2"),
    (CHAT, [USER, ANSWER, _called("b", thinking="T")], "<user>U<assistant>A\n\nb[reasoning_content][tool_calls]"),
    (CHAT, [USER, {**ANSWER, "thinking": "T"}, ANSWER], "<user>U<assistant>A\n\nA[reasoning_content]"),
    (CHAT, [USER, {**ANSWER, "tool_calls": []}, _called("b")], "<user>U<assistant>A\n\nb[tool_calls]"),
], ids=["parts", "all-parts", "v1", "chat", "images", "tool-messages", "later-fields", "earlier-fields", "empty-calls"])
def test_a_refusing_template_gets_the_neighbours_of_one_role_as_one_message(ask, path, messages, expected):  # noqa: F811
    use_template(ask, in_turn)
    assert ask.prompt(path, {"messages": messages})[0] == expected


def test_a_template_that_refuses_the_system_role_and_neighbours_gets_one_message(ask):  # noqa: F811
    use_template(ask, lambda messages: refuses_system("System role not supported")(messages) or in_turn(messages))
    messages = [SYSTEM, {**USER, "content": texts("a", "b")}]
    assert ask.prompt(V1, {"messages": messages})[0] == "<user>S\na\n\nb"


def test_no_tool_call_gets_lost_in_a_join(ask):  # noqa: F811
    use_template(ask, in_turn_without_calls)
    result = {"role": "tool", "content": "R"}
    for messages, expected in (
            ([USER, _called(texts("a", "b")), result, ANSWER, USER],
             "<user>U<assistant>a\n\nb[tool_calls]<tool>R<assistant>A<user>U"),
            ([USER, USER, _called("a"), _called("b"), result, result],
             "<user>U\n\nU<assistant>a[tool_calls]<assistant>b[tool_calls]<tool>R<tool>R")):
        assert ask.prompt(V1, {"messages": messages})[0] == expected


def test_a_template_that_accepts_the_messages_gets_them_apart_and_once(ask):  # noqa: F811
    renders = use_template(ask, lambda messages: None)
    for path, messages in ((V1, [{**USER, "content": texts("U", "U")}]), (CHAT, [USER, USER])):
        renders.clear()
        assert ask.prompt(path, {"messages": messages})[0] == "<user>U<user>U"
        assert len(renders) == 1


def test_only_a_refusal_with_neighbours_gets_a_second_render(ask):  # noqa: F811
    refused = f"The chat template of model '{MODEL}' refused the request: No"
    for error, text, renders_of_neighbours in ((TemplateError("No"), refused, 2), (UndefinedError("x"), FIXED_TEXT, 1),
                                               (TypeError("x"), FIXED_TEXT, 1)):
        renders = use_template(ask, lambda messages: error)
        for messages, count in (([USER], 1), ([USER, ANSWER, USER], 1), ([USER, USER], renders_of_neighbours)):
            renders.clear()
            status, answer = ask(CHAT, {"messages": messages})
            assert (status, json.loads(answer), len(renders)) == (500, {"error": text}, count), (error, messages)


def test_the_join_does_not_change_the_prompt_cache_name(ask):  # noqa: F811
    body = {"messages": [{**USER, "content": texts("a", "b")}, {**ANSWER, "content": texts("c", "d")}, USER]}
    prompt, name, _ = ask.prompt(V1, body)
    use_template(ask, in_turn)
    joined, joined_name, _ = ask.prompt(V1, body)
    assert joined != prompt and joined_name == name
