"""
Off-device tests for issue #227: how a /v1 stream ends.

Ollama v0.40.21 ends a /v1 stream that fails after it started with the error frame and then
`data: [DONE]` (middleware/openai.go, writeMidStreamError), and the frame's type is
openai.NewError's for a 500, `api_error` (openai/openai.go, NewError). Before the fix rkllama
sent the frame with type `server_error` and no [DONE]. A converter also ran again for a line
after the error, so a stray line could still go out.

Each case goes through the REAL format_utils.handle_ollama_response (the loader of
test_tool_calls.py) with a fake streamed Response. The answer's own generator records when it
ends, because its finally block writes the request end line (request_log.traced_stream): the
/v1 stream must read it to its end at once, not leave it to garbage collection.
"""
import json

import pytest

from test_tool_calls import fu  # noqa: F401  (fixture: the REAL format_utils.py)

DONE = "data: [DONE]\n\n"
ERROR_FRAME = {"error": {"message": "the model failed", "type": "api_error", "param": None, "code": None}}


class StreamedAnswer:
    """The Ollama stream lines of a Flask Response. `closed` tells that its finally block ran."""

    def __init__(self, lines):
        self.lines = lines
        self.closed = False
        self.response = self._generate()

    def _generate(self):
        try:
            for line in self.lines:
                yield (json.dumps(line) + "\n").encode("utf-8")
        finally:
            self.closed = True


def chat_line(text, done=False):
    line = {"model": "m", "created_at": "t", "message": {"role": "assistant", "content": text}, "done": done}
    if done:
        line.update(done_reason="stop", prompt_eval_count=1, eval_count=2)
    return line


def generate_line(text, done=False):
    line = {"model": "m", "created_at": "t", "response": text, "done": done}
    if done:
        line.update(done_reason="stop", prompt_eval_count=1, eval_count=2)
    return line


ERROR_LINE = {"error": "the model failed"}
LINE = {"chat": chat_line, "generate": generate_line}


def frames_of(fu, answer, is_chat, include_usage=False):
    """The SSE frames of the /v1 stream, read until it ends."""
    return list(fu.handle_ollama_response(answer, stream=True, is_chat=is_chat, include_usage=include_usage))


def payloads(frames):
    return [f[len("data: "):].strip() for f in frames]


@pytest.mark.parametrize("route", ["chat", "generate"])
def test_an_error_after_tokens_ends_with_the_error_frame_and_done(fu, route):
    """Criterion 8 (a, b) and the converter side of criteria 1 and 2 (end to end:
    test_stream_timeout.py): the tokens, the error frame, [DONE], and nothing for a stray line."""
    line = LINE[route]
    answer = StreamedAnswer([line("Hel"), line("lo"), ERROR_LINE, line("stray")])
    frames = frames_of(fu, answer, route == "chat")

    assert len(frames) == 4, frames
    assert frames[-1] == DONE
    assert json.loads(payloads(frames)[2]) == ERROR_FRAME
    assert "stray" not in "".join(frames)
    assert answer.closed, "the answer's generator was not read to its end"


@pytest.mark.parametrize("route", ["chat", "generate"])
def test_an_error_as_the_first_line_gives_only_the_error_frame_and_done(fu, route):
    """Criterion 8 (c): no token went out, so the stream is the error frame and [DONE]."""
    answer = StreamedAnswer([ERROR_LINE, LINE[route]("stray")])
    frames = frames_of(fu, answer, route == "chat")

    assert len(frames) == 2, frames
    assert json.loads(payloads(frames)[0]) == ERROR_FRAME
    assert frames[1] == DONE
    assert answer.closed, "the answer's generator was not read to its end"


@pytest.mark.parametrize("include_usage", [False, True])
@pytest.mark.parametrize("route", ["chat", "generate"])
def test_a_finished_stream_ends_with_its_finish_chunk_and_done(fu, route, include_usage):
    """Tokens, the finish chunk, the usage chunk if the request asked for it (issue #102), [DONE].
    A stray line after the done line sends nothing, but the answer is still read to its end."""
    line = LINE[route]
    answer = StreamedAnswer([line("Hel"), line("", done=True), line("stray")])
    frames = frames_of(fu, answer, route == "chat", include_usage)

    assert frames[-1] == DONE and frames.count(DONE) == 1, frames
    chunks = [json.loads(payload) for payload in payloads(frames)[:-1]]
    assert [[c["finish_reason"] for c in chunk["choices"]] for chunk in chunks] == [[None], ["stop"]] + [[]] * include_usage
    assert not any("error" in chunk for chunk in chunks)
    assert "stray" not in "".join(frames)
    assert answer.closed, "the answer's generator was not read to its end"
