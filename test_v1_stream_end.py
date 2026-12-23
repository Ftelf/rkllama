"""The end of a /v1 stream: [DONE], also after an error (Ollama middleware/openai.go,
writeMidStreamError). Nothing follows it, also if the source has more lines."""
import json

import pytest

from test_tool_calls import fu  # noqa: F401

DONE = "data: [DONE]\n\n"
ERROR_FRAME = {"error": {"message": "the model failed", "type": "api_error", "param": None, "code": None}}


class StreamedAnswer:
    """`closed` stands for the end line of the request, which request_log.traced_stream writes in its
    finally block. It is true after a read to the end and also after close()."""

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
    return list(fu.handle_ollama_response(answer, stream=True, is_chat=is_chat, include_usage=include_usage))


def payloads(frames):
    return [f[len("data: "):].strip() for f in frames]


@pytest.mark.parametrize("route", ["chat", "generate"])
def test_an_error_after_tokens_ends_with_the_error_frame_and_done(fu, route):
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
    answer = StreamedAnswer([ERROR_LINE, LINE[route]("stray")])
    frames = frames_of(fu, answer, route == "chat")

    assert len(frames) == 2, frames
    assert json.loads(payloads(frames)[0]) == ERROR_FRAME
    assert frames[1] == DONE
    assert answer.closed, "the answer's generator was not read to its end"


@pytest.mark.parametrize("include_usage", [False, True])
@pytest.mark.parametrize("route", ["chat", "generate"])
def test_a_finished_stream_ends_with_its_finish_chunk_and_done(fu, route, include_usage):
    """The usage chunk has no choices, so it gives [] in the list of the finish reasons."""
    line = LINE[route]
    answer = StreamedAnswer([line("Hel"), line("", done=True), line("stray")])
    frames = frames_of(fu, answer, route == "chat", include_usage)

    assert frames[-1] == DONE and frames.count(DONE) == 1, frames
    chunks = [json.loads(payload) for payload in payloads(frames)[:-1]]
    assert [[c["finish_reason"] for c in chunk["choices"]] for chunk in chunks] == [[None], ["stop"]] + [[]] * include_usage
    assert not any("error" in chunk for chunk in chunks)
    assert "stray" not in "".join(frames)
    assert answer.closed, "the answer's generator was not read to its end"
