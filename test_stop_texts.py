"""The ``stop`` option of the .rkllm models. The rules are those of llama.cpp b13665,
tools/server/server-context.cpp, process_token, because Ollama v0.40.26 streams each answer from it."""
import json
import random
import re
import sys

import pytest

from test_api_errors import assert_api_error, manager, server  # noqa: F401
from test_gguf_proxy_busy import _real_model_utils
from test_option_values import API_ROUTES, V1_TEXT_ROUTES, _options, _rejected
from test_request_log import FINISHED, LOOPS, LOOP_IDS, ScriptedManager, chat, drain, generate, one_start_and_one_end, sm  # noqa: F401
from test_tool_calls import JSON_CALL, PARIS_CALL, THINK_PROMPT, WEATHER_TOOLS, XML_CALL, without_id_and_index


class Manager(ScriptedManager):
    """Keeps the pipe of the one request."""

    def inference(self, *args, **kwargs):
        self.pipe = super().inference(*args, **kwargs)
        return self.pipe

    def multimodal(self, model_name, prompt, images, prompt_cache_file, options, request_id=None):
        return self.inference(model_name, prompt, prompt_cache_file, options, request_id=request_id)


def ask(sm, name, stream, tokens, options, ending="finished", final=(FINISHED, 1, 2, 10, 20), openai=False, **kwargs):
    """Returns (the pipe of the request, the JSON objects of the answer)."""
    scripted = Manager(tokens, ending, final)
    result = (chat if name == "chat" else generate)(sm, scripted, stream, options=options, openai=openai, **kwargs)
    if not stream:
        return scripted.pipe, [json.loads(result[0].get_data())]
    lines = [line.removeprefix("data: ").strip() for line in drain(result, stream)]
    return scripted.pipe, [json.loads(line) for line in lines if line and line != "[DONE]"]


def texts(chunks, name, openai):
    """The text of each chunk, "" if it has none."""
    if not openai:
        return [chunk.get("message", chunk).get("content" if name == "chat" else "response", "") for chunk in chunks]
    choices = [chunk["choices"][0] for chunk in chunks if "choices" in chunk]
    if name == "generate":
        return [choice["text"] for choice in choices]
    return [(choice.get("delta") or choice.get("message") or {}).get("content") or "" for choice in choices]


@pytest.mark.parametrize("limit, stops, text", [
    (1, ["oZZZ"], ""), (2, ["sZZZ"], "Hello"), (4, ["gZZZ"], "Hello is a"), (3, [" a gree"], "Hello is"),
    (4, [" a gree"], "Hello is"), (4, ["greet", "a g"], "Hello is ")])
def test_the_text_is_that_of_a_real_stream_of_llama_server(sm, limit, stops, text):
    """The expected texts come from llama-server b12973 with Granite 4.0 350M and ``n_predict`` = ``limit``."""
    tokens = ["Hello", " is", " a", " greeting"][:limit]
    _, chunks = ask(sm, "chat", True, tokens, {"stop": stops, "max_new_tokens": str(limit + 1)}, final=(FINISHED, 1, limit, 10, 20))
    assert "".join(texts(chunks, "chat", False)) == text


def test_the_text_ends_by_the_rules_of_llama_server(sm):
    rng = random.Random(417)
    kinds = set()
    for _ in range(3000):
        tokens = ["".join(rng.choices("ab", k=rng.randint(1, 3))) for _ in range(rng.randint(1, 6))]
        stops = ["".join(rng.choices("abc", k=rng.randint(1, 4))) for _ in range(rng.randint(1, 3))]
        cut = rng.random() < 0.5

        text = sent = ""
        stopped = False
        for token in tokens:
            text += token
            if starts := [text.index(stop) for stop in stops if stop in text]:
                sent, stopped = text[:min(starts)], True
                break
            if not any(text.endswith(stop[:n]) for stop in stops for n in range(1, len(stop))):
                sent = text
        if not stopped and not cut:
            sent = text

        final = (FINISHED, 1, len(tokens), 10, 20)
        scripted = ScriptedManager(tokens, "finished", final).inference("m", [], None, {})
        pipe = sm.with_stop_texts(scripted, {"stop": stops, "max_new_tokens": len(tokens) + 1 if cut else 100}, "3fa9c21e")
        got = ""
        while isinstance(message := pipe.recv(), str):
            got += message
        assert (got, scripted.aborts, message[1] is None) == (sent, stopped, stopped), (tokens, stops, cut)
        assert stopped or message == final
        kinds.add((stopped, cut, sent == text))
    assert len(kinds) == 5, kinds


@pytest.mark.parametrize("openai", [False, True], ids=["api", "v1"])
@pytest.mark.parametrize("name, stream", LOOPS, ids=LOOP_IDS)
def test_an_answer_ends_before_the_first_stop_text(sm, caplog, name, stream, openai):
    # The limit of 5 cuts an answer at 4 tokens, and the stop text ends on the fourth
    options = {"stop": ["", "D z", "END"], "max_new_tokens": "5"}
    pipe, chunks = ask(sm, name, stream, ["x", "y E", "N", "D z", "w"], options, openai=openai)

    assert "".join(texts(chunks, name, openai)) == "xy "
    assert (pipe.aborts, pipe.closed, pipe.messages) == (1, True, ["w"])
    if openai:
        assert [chunk["choices"][0]["finish_reason"] for chunk in chunks][-1] == "stop"
        if not stream:
            assert chunks[0]["usage"] == {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7}
    else:
        last = chunks[-1]
        assert (last["done_reason"], last["eval_count"], last["prompt_eval_count"]) == ("stop", 4, 3)
        assert "prompt_eval_cached_count" not in last
        assert last["prompt_eval_duration"] > 0 and last["eval_duration"] > 0
        if stream:
            assert texts(chunks[:-1], name, openai) == ["x", "y "], "a token that is held back gives no chunk"
    _, end = one_start_and_one_end(caplog)
    assert (end["outcome"], end["tokens"], end["prompt_tokens"]) == ("stop text", "4", "-")


@pytest.mark.parametrize("name, stream", LOOPS, ids=LOOP_IDS)
def test_the_start_of_a_stop_text_at_the_end_of_an_answer(sm, caplog, name, stream):
    for limit, text, reason in [("100", "a EN", "stop"), ("3", "a", "length")]:
        pipe, chunks = ask(sm, name, stream, ["a", " EN"], {"stop": ["END"], "max_new_tokens": limit})
        assert "".join(texts(chunks, name, False)) == text
        assert (chunks[-1]["done_reason"], chunks[-1]["eval_count"], pipe.aborts) == (reason, 2, 0)
        assert chunks[-1]["prompt_eval_cached_count"] == 2
    # The token limit cuts this answer, and nothing is held
    ask(sm, name, stream, ["a", "b"], {"stop": ["END"], "max_new_tokens": "3"})
    assert len(re.findall(r"request [0-9a-f]+: the answer ends with the start of a stop text", caplog.text)) == 1

    _, chunks = ask(sm, name, stream, ["a", " EN"], {"stop": ["END"]}, ending="error")
    assert chunks[-1] == {"error": "the model failed"}
    assert texts(chunks[:-1], name, False) == (["a"] if stream else [])


@pytest.mark.parametrize("name, stream", LOOPS, ids=LOOP_IDS)
def test_a_silent_or_dead_worker_before_a_match_ends_the_request(sm, caplog, name, stream):
    for ending, outcome in [("timeout", "timed out"), ("dead", "worker dead")]:
        caplog.clear()
        scripted = Manager(["a"], ending)
        drain((chat if name == "chat" else generate)(sm, scripted, stream, options={"stop": ["aZ"]}), stream)
        _, end = one_start_and_one_end(caplog)
        assert (end["outcome"], scripted.pipe.closed) == (outcome, True)


def test_an_empty_stop_text_changes_nothing(sm):
    scripted = ScriptedManager([], "finished").inference("m", [], None, {})
    for options in (None, {}, {"stop": []}, {"stop": [""]}):
        assert sm.with_stop_texts(scripted, options, "3fa9c21e") is scripted


def test_the_prompt_count_of_a_stopped_answer_with_images_is_0(sm):
    # After the match, the worker is silent until the run has ended
    _, [answer] = ask(sm, "chat", False, ["a", "b"], {"stop": ["b"]}, ending="timeout", images=["aW1n"])
    assert (answer["message"]["content"], answer["prompt_eval_count"], answer["eval_count"]) == ("a", 0, 2)
    assert "prompt_eval_cached_count" not in answer


@pytest.mark.parametrize("modelfile, call", [("", JSON_CALL), ("PARSER=qwen3.5\n", XML_CALL)], ids=["generic", "qwen3.5"])
def test_the_stop_text_counts_in_the_text_before_the_parser(sm, monkeypatch, tmp_path, modelfile, call):
    (tmp_path / "qwen-test").mkdir()
    (tmp_path / "qwen-test" / "Modelfile").write_text(modelfile)
    monkeypatch.setattr(sm.rkllama.config, "get_path", lambda key: str(tmp_path))
    pipe, [answer] = ask(sm, "chat", False, [call[:20], call[20:], "\nObser", "vation: x", "y"], {"stop": ["Observation:"]},
                         tools=WEATHER_TOOLS)
    assert without_id_and_index(answer["message"]["tool_calls"]) == PARIS_CALL
    assert "Obser" not in answer["message"]["content"] and pipe.aborts == 1

    monkeypatch.setattr(sm.EndpointHandler, "prepare_prompt", staticmethod(lambda *args, **kwargs: ([1], None, THINK_PROMPT)))
    pipe, [answer] = ask(sm, "chat", False, ["let me ", "STOP", "</think>", "b"], {"stop": ["STOP"]}, enable_thinking=True)
    assert (answer["message"]["thinking"].strip(), answer["message"]["content"], pipe.aborts) == ("let me", "", 1)


@pytest.mark.parametrize("path", API_ROUTES + ["/v1/embeddings"])
def test_a_wrong_stop_option_is_an_error(server, monkeypatch, path):
    for stop, kind in [("a", "type array"), (5, "type array"), ({}, "type array"), (["a", 5], "an array of strings"),
                       ([None], "an array of strings")]:
        err = _rejected(server, monkeypatch, path, {"options": {"stop": stop}})
        assert_api_error(err, 400 if path == "/v1/embeddings" else 500, f'option "stop" must be of {kind}', "invalid_request_error", "stop")


def test_the_stop_option_of_a_request_reaches_the_handler_unchanged(server, monkeypatch):
    for stop in ([], [""], ["\n", " a "]):
        assert _options(server, monkeypatch, "/api/chat", {"options": {"stop": stop}})["stop"] == stop
    assert "stop" not in _options(server, monkeypatch, "/api/chat", {"options": {"stop": None}})


@pytest.mark.parametrize("path", V1_TEXT_ROUTES)
def test_the_stop_field_of_v1(server, monkeypatch, path):
    for stop, expected in [("\n", ["\n"]), ("", [""]), (["a", "b"], ["a", "b"])]:
        assert _options(server, monkeypatch, path, {"stop": stop})["stop"] == expected
    for stop in (None, [], 5, True, {"a": "b"}):
        assert "stop" not in _options(server, monkeypatch, path, {"stop": stop}), stop

    for item, kind in [(5, "float64"), (None, "<nil>"), (True, "bool"), (["b"], "[]interface {}"),
                       ({}, "map[string]interface {}")]:
        if path == "/v1/chat/completions":
            assert _options(server, monkeypatch, path, {"stop": ["a", item]})["stop"] == ["a"]
            assert "stop" not in _options(server, monkeypatch, path, {"stop": [item]})
        else:
            err = _rejected(server, monkeypatch, path, {"stop": ["a", item]})
            assert_api_error(err, 400, f"invalid type for 'stop' field: {kind}", "invalid_request_error", "stop")


def test_a_stop_line_of_the_modelfile_is_one_stop_text(tmp_path):
    (tmp_path / "m").mkdir()
    (tmp_path / "m" / "Modelfile").write_text('FROM=m.rkllm\nSTOP="User: x"\n')
    options = _real_model_utils().get_model_full_options
    for request, expected in [(None, ["User: x"]), ({"stop": None}, ["User: x"]), ({"stop": []}, []), ({"stop": ["a"]}, ["a"])]:
        assert options("m", str(tmp_path), request)["stop"] == expected
