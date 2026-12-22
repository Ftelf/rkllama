"""
Off-device tests for the usage of the /v1 chat and completion answers (issue #102).

As Ollama v0.40.21 (docs/specs/ollama-v0.40.21): a stream sends its usage only with
stream_options.include_usage, in one last chunk with empty choices and the timings
(middleware/openai.go, ChatWriter and CompleteWriter; openai/openai.go, ToUsage and ToTimings).
/v1/completions then has a zero usage in every other chunk. The usage has only the standard keys.
Before: the chat stream always sent the chunk, with five more keys, and /v1/completions sent an
empty chunk without usage.

The REAL routes, handlers and converters run (harness of test_empty_prompt.py).
"""
import json

import pytest

from test_empty_prompt import _client

FINISHED = "<RKLLM_TASK_FINISHED>"
TEXT = {"/v1/chat/completions": {"messages": [{"role": "user", "content": "q"}]}, "/v1/completions": {"prompt": "q"}}
PATHS = list(TEXT)
USAGE = {"prompt_tokens": 8, "completion_tokens": 5, "total_tokens": 13}
ZEROS = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
TIMINGS = {"prompt_n": 8, "prompt_ms": 500.0, "prompt_per_token_ms": 62.5, "prompt_per_second": 16.0,
           "predicted_n": 5, "predicted_ms": 2000.0, "predicted_per_token_ms": 400.0, "predicted_per_second": 2.5}


@pytest.fixture
def ask(monkeypatch, tmp_path):
    ask = _client(monkeypatch, tmp_path)
    ask.manager.final = (FINISHED, 8, 5, 500_000_000, 2_000_000_000)
    return ask


def stream(ask, path, **fields):
    """The chunks of a stream. It must end with one [DONE]."""
    status, text = ask(path, {**TEXT[path], "stream": True, **fields})
    *chunks, done, end = text.split("\n\n")
    assert (status, done, end) == (200, "data: [DONE]", "")
    return [json.loads(chunk.removeprefix("data: ")) for chunk in chunks]


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("options", [{}, {"stream_options": None}, {"stream_options": {}},
                                     {"stream_options": {"include_usage": False}},
                                     {"stream_options": {"include_usage": None}}],
                         ids=["missing", "null", "empty", "false", "null-flag"])
def test_a_stream_without_include_usage_ends_with_the_finish_chunk(ask, path, options):
    chunks = stream(ask, path, **options)
    assert [chunk["choices"][0]["finish_reason"] for chunk in chunks] == [None, None, "stop"]
    assert not any("usage" in chunk or "timings" in chunk for chunk in chunks)


@pytest.mark.parametrize("path, others", [("/v1/chat/completions", None), ("/v1/completions", ZEROS)], ids=PATHS)
def test_a_stream_with_include_usage_has_one_usage_chunk_at_its_end(ask, path, others):
    *chunks, last = stream(ask, path, stream_options={"include_usage": True})
    assert [chunk["choices"][0]["finish_reason"] for chunk in chunks] == [None, None, "stop"]
    assert [(chunk.get("usage"), "timings" in chunk) for chunk in chunks] == [(others, False)] * 3
    assert last == {**{key: chunks[0][key] for key in ("id", "object", "created", "model")},
                    "choices": [], "usage": USAGE, "timings": TIMINGS}


@pytest.mark.parametrize("path", PATHS)
def test_timings_of_a_run_without_times_are_0_and_not_an_error(ask, path):
    ask.manager.final = (FINISHED, 8, 1, 999_999, 0)        # less than a millisecond counts as none
    timings = stream(ask, path, stream_options={"include_usage": True})[-1]["timings"]
    assert timings == {**dict.fromkeys(TIMINGS, 0.0), "prompt_n": 8, "predicted_n": 1}


@pytest.mark.parametrize("path", PATHS)
def test_a_stream_that_fails_sends_no_usage_chunk(ask, path):
    ask.manager.ending = "error"
    chunks = stream(ask, path, stream_options={"include_usage": True})
    assert chunks[-1]["error"]["message"] == "the model failed"
    assert all("choices" not in chunk or chunk["choices"] for chunk in chunks)


@pytest.mark.parametrize("path", PATHS)
def test_a_non_stream_answer_has_only_the_standard_usage_keys(ask, path):
    status, body = ask(path, {**TEXT[path], "stream": False, "stream_options": {"include_usage": True}})
    answer = json.loads(body)
    assert (status, answer["usage"], "timings" in answer) == (200, USAGE, False)


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("streamed", [True, False])
@pytest.mark.parametrize("value, message", [
    ([], "stream_options must be an object"), ("x", "stream_options must be an object"),
    (True, "stream_options must be an object"), (0, "stream_options must be an object"),
    ({"include_usage": 1}, "include_usage must be a boolean"), ({"include_usage": 0}, "include_usage must be a boolean"),
    ({"include_usage": "true"}, "include_usage must be a boolean"), ({"include_usage": []}, "include_usage must be a boolean"),
])
def test_bad_stream_options_are_400_before_the_load(ask, path, streamed, value, message):
    status, body = ask(path, {**TEXT[path], "stream": streamed, "stream_options": value})
    assert (status, json.loads(body)["error"]) == (400, {
        "message": message, "type": "invalid_request_error", "param": "stream_options", "code": None})
    assert ask.manager.events == []


@pytest.mark.parametrize("path, text", [("/api/chat", TEXT["/v1/chat/completions"]), ("/api/generate", {"prompt": "q"})])
def test_the_api_routes_do_not_read_stream_options(ask, path, text):
    status, body = ask(path, {**text, "stream": False, "stream_options": "x"})
    assert (status, json.loads(body)["eval_count"]) == (200, 5)
