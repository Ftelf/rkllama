"""The token counts of the chat and completion answers on /api and /v1, as in Ollama (api/types.go,
Metrics; middleware/openai.go, ChatWriter and CompleteWriter; openai/openai.go, ToUsage,
ToUsageGenerate and ToTimings)."""
import json
import sys

import pytest

from test_empty_prompt import _client

FINISHED = "<RKLLM_TASK_FINISHED>"
TEXT = {"/v1/chat/completions": {"messages": [{"role": "user", "content": "q"}]}, "/v1/completions": {"prompt": "q"}}
PATHS = list(TEXT)
API_TEXT = {"/api/chat": TEXT["/v1/chat/completions"], "/api/generate": {"prompt": "q"}}
USAGE = {"prompt_tokens": 8, "completion_tokens": 5, "total_tokens": 13, "prompt_tokens_details": {"cached_tokens": 0}}
ZEROS = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
TIMINGS = {"prompt_n": 8, "prompt_ms": 500.0, "prompt_per_token_ms": 62.5, "prompt_per_second": 16.0,
           "predicted_n": 5, "predicted_ms": 2000.0, "predicted_per_token_ms": 400.0, "predicted_per_second": 2.5}


@pytest.fixture
def ask(monkeypatch, tmp_path):
    ask = _client(monkeypatch, tmp_path)
    ask.manager.final = (FINISHED, 8, 5, 500_000_000, 2_000_000_000)
    ask.prompt = [1] * 8
    for name in ("ChatEndpointHandler", "GenerateEndpointHandler"):
        monkeypatch.setattr(getattr(sys.modules["rkllama.api.server_utils"], name), "prepare_prompt",
                            staticmethod(lambda *args, **kwargs: (ask.prompt, None, "the rendered prompt")))
    return ask


def api_answer(ask, path, streamed, **fields):
    """The lines before the last one, and the last line or the complete answer."""
    status, text = ask(path, {**API_TEXT[path], "stream": streamed, **fields})
    assert status == 200, text
    *others, last = [json.loads(line) for line in text.splitlines()]
    assert len(others) == (2 if streamed else 0)
    return others, last


def prompt_counts(answer):
    return {key: value for key, value in answer.items() if key in ("prompt_eval_count", "prompt_eval_cached_count")}


def stream(ask, path, **fields):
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
    assert last == {**{key: chunks[0][key] for key in ("id", "object", "created", "model", "system_fingerprint")},
                    "choices": [], "usage": USAGE, "timings": TIMINGS}


@pytest.mark.parametrize("path", PATHS)
def test_timings_of_a_run_without_times_are_0_and_not_an_error(ask, path):
    ask.manager.final = (FINISHED, 8, 1, 999_999, 0)        # only whole milliseconds count
    timings = stream(ask, path, stream_options={"include_usage": True})[-1]["timings"]
    assert timings == {**dict.fromkeys(TIMINGS, 0.0), "prompt_n": 8, "predicted_n": 1}


@pytest.mark.parametrize("path", PATHS)
def test_a_stream_that_fails_sends_no_usage_chunk(ask, path):
    ask.manager.ending = "error"
    chunks = stream(ask, path, stream_options={"include_usage": True})
    assert chunks[-1]["error"]["message"] == "the model failed"
    assert all("choices" not in chunk or chunk["choices"] for chunk in chunks)


@pytest.mark.parametrize("path", PATHS)
def test_a_non_stream_answer_has_a_usage_and_no_timings(ask, path):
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


@pytest.mark.parametrize("path, text", API_TEXT.items(), ids=list(API_TEXT))
def test_the_api_routes_do_not_read_stream_options(ask, path, text):
    status, body = ask(path, {**text, "stream": False, "stream_options": "x"})
    assert (status, json.loads(body)["eval_count"]) == (200, 5)


# The runtime counts only the tokens that it evaluated, and 0 if it evaluated one token
CACHED = pytest.mark.parametrize("length, evaluated, cached", [(10, 3, 7), (10, 10, 0), (10, 0, 9), (1, 0, 0)])
STREAMED = pytest.mark.parametrize("streamed", [False, True], ids=["complete", "stream"])


@CACHED
@STREAMED
@pytest.mark.parametrize("path", API_TEXT)
def test_an_api_answer_ends_with_the_length_of_the_prompt_and_its_cached_tokens(
        ask, path, streamed, length, evaluated, cached):
    ask.prompt = [1] * length
    ask.manager.final = (FINISHED, evaluated, 5, 10, 20)
    others, last = api_answer(ask, path, streamed)
    assert prompt_counts(last) == {"prompt_eval_count": length, "prompt_eval_cached_count": cached}
    assert [prompt_counts(line) for line in others] == [{}] * len(others)


@CACHED
@STREAMED
@pytest.mark.parametrize("path", PATHS)
def test_a_v1_usage_has_the_length_of_the_prompt_and_its_cached_tokens(ask, path, streamed, length, evaluated, cached):
    ask.prompt = [1] * length
    ask.manager.final = (FINISHED, evaluated, 5, 500_000_000, 2_000_000_000)
    if streamed:
        answer = stream(ask, path, stream_options={"include_usage": True})[-1]
        assert answer["timings"]["prompt_n"] == length
    else:
        answer = json.loads(ask(path, {**TEXT[path], "stream": False})[1])
    assert answer["usage"] == {"prompt_tokens": length, "completion_tokens": 5, "total_tokens": length + 5,
                               "prompt_tokens_details": {"cached_tokens": cached}}


@STREAMED
@pytest.mark.parametrize("path", [*API_TEXT, "/v1/chat/completions"])
def test_a_request_with_images_has_the_count_of_the_runtime_and_no_cached_count(ask, path, streamed):
    def multimodal(model_name, prompt, images, prompt_cache_file, options, request_id=None):
        return ask.manager.inference(model_name, prompt, prompt_cache_file, options, request_id)

    ask.manager.multimodal = multimodal
    if path in API_TEXT:
        _, last = api_answer(ask, path, streamed, images=["QUJD"])
        assert prompt_counts(last) == {"prompt_eval_count": 8}
        return
    fields = {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}}]}]}
    if streamed:
        answer = stream(ask, path, **fields, stream_options={"include_usage": True})[-1]
    else:
        answer = json.loads(ask(path, {**fields, "stream": False})[1])
    assert answer["usage"] == {"prompt_tokens": 8, "completion_tokens": 5, "total_tokens": 13}
