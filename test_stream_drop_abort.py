"""
Off-device tests for issue #98: a streamed /api/chat or /api/generate (and the /v1 streams
converted from them) whose generator ends before the answer is complete.

Before the fix nothing sent `request_abort()` or closed the request pipe when the server closed
a stream (the client left) or when rkllama's own code failed in it (issue #232's guard). The
worker stopped only when the pipe was garbage collected and its next send failed, and then
logged `run ended outcome=client gone`. On /v1 the converter did not close the Ollama stream it
read, and a converter failure left that stream suspended, so its end line said `client gone`.

Now (option A2, decided by @Ftelf 2026-12-17): a wrapper between the stream guard and the
handler's generator aborts and closes a pipe that is still open when the generator ends; its
cleanup never raises. The /v1 converter closes its source when it ends, and passes a failure of
its own into the source first, so the request ends as an error. Ollama v0.40.21 cancels the run
when the client disconnects (server/routes.go, ChatHandler and GenerateHandler).

The REAL server_utils.py and format_utils.py run on the scripted worker pipe of
test_request_log.py, with the harness of test_stream_timeout.py. No forking (issue #111).
"""
import logging
import sys

import pytest

from test_request_log import ScriptedPipe
from test_stream_timeout import ROUTES, ROUTE_IDS, ScriptedManager, end_line, sm
from test_tool_calls import answer_of, route_answer

SECRET = "/srv/private/path/boom"


class RecordingPipe(ScriptedPipe):
    """The scripted pipe, counting its closes; abort and close are also put in ``events``,
    where a test puts the stream's lines too, to check their order."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.closes = 0
        self.events = []

    def request_abort(self):
        super().request_abort()
        self.events.append("abort")

    def close(self):
        super().close()
        self.closes += 1
        self.events.append("close")


class CloseFailsPipe(RecordingPipe):
    def close(self):
        super().close()
        raise OSError("close failed")


class AbortFailsPipe(RecordingPipe):
    def request_abort(self):
        super().request_abort()
        raise OSError("abort failed")


class Manager(ScriptedManager):
    """The scripted manager with recording pipes; a request with images goes to multimodal()."""
    def __init__(self, *args, pipe_class=RecordingPipe, **kwargs):
        super().__init__(*args, pipe_class=pipe_class, **kwargs)
        self.multimodal_calls = 0

    def multimodal(self, model_name, prompt, images, prompt_cache_file, options, request_id=None):
        self.multimodal_calls += 1
        return self.inference(model_name, prompt, prompt_cache_file, options, request_id=request_id)


class FailsDuringStreamManager(Manager):
    """rkllama's own code fails in the middle of the stream: the expiration update after the
    second worker message raises (the first one comes from the wait before the stream)."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.updates = 0

    def update_expiration_date_for_model(self, model_name):
        self.updates += 1
        if self.updates == 2:
            raise RuntimeError(SECRET)


def handler_answer(sm, name, manager, openai, images=None):
    """The Ollama answer of the chat or generate handler (a Response with the stream), before
    its route converts it."""
    sm.variables.worker_manager_rkllm = manager
    api = "openai" if openai else "ollama"
    if name == "chat":
        return answer_of(sm, lambda: sm.ChatEndpointHandler.handle_request(
            "qwen-test", [{"role": "user", "content": "q"}], stream=True, images=images, api=api), openai)
    return answer_of(sm, lambda: sm.GenerateEndpointHandler.handle_request(
        "qwen-test", "q", stream=True, images=images, api=api), openai)


def stream_of(sm, name, manager, openai, images=None):
    """The stream the server sends for the request: the Ollama lines, or on /v1 the SSE frames."""
    answer = route_answer(handler_answer(sm, name, manager, openai, images), openai, True, is_chat=name == "chat")
    return answer.response


@pytest.mark.parametrize("images", [None, ["aW1n"]], ids=["text", "image"])
@pytest.mark.parametrize("name, openai", ROUTES, ids=ROUTE_IDS)
def test_a_stream_closed_before_its_end_aborts_and_closes_its_pipe(sm, caplog, name, openai, images):
    """Criterion 1: the server closes the stream because its client left."""
    manager = Manager(["Hel", "lo", "!"], "finished")
    stream = stream_of(sm, name, manager, openai, images)
    next(stream)
    pipe = manager.pipes[0]
    assert pipe.events == []   # the answer is running

    stream.close()

    assert (pipe.aborts, pipe.closes) == (1, 1)
    assert pipe.events == ["abort", "close"]   # the abort goes out on the pipe before its end closes
    assert manager.multimodal_calls == (1 if images else 0)
    assert end_line(caplog)["outcome"] == "client gone"


@pytest.mark.parametrize("ending, aborts, outcome", [("finished", 0, "finished"), ("error", 0, "error"),
                                                     ("timeout", 1, "timed out")],
                         ids=["finished", "worker-error", "timeout"])
@pytest.mark.parametrize("name, openai", ROUTES, ids=ROUTE_IDS)
def test_a_stream_that_ends_by_itself_sends_no_extra_abort(sm, caplog, name, openai, ending, aborts, outcome):
    """Criterion 2: the pipe is already closed (the timeout sent its own abort)."""
    manager = Manager(["Hel", "lo"], ending)
    stream = stream_of(sm, name, manager, openai)
    list(stream)
    stream.close()   # as the server does after the last chunk

    pipe = manager.pipes[0]
    assert (pipe.aborts, pipe.closes) == (aborts, 1)
    assert end_line(caplog)["outcome"] == outcome


@pytest.mark.parametrize("name, openai", ROUTES, ids=ROUTE_IDS)
def test_an_exception_in_the_stream_aborts_the_run_before_the_error_line(sm, caplog, name, openai):
    """Criterion 3: the guard's error line comes after the abort and the close."""
    manager = FailsDuringStreamManager(["Hel", "lo", "!"], "finished")
    stream = stream_of(sm, name, manager, openai)
    pipe = manager.pipes[0]
    for line in stream:
        pipe.events.append(line)
    stream.close()

    errors = [i for i, event in enumerate(pipe.events) if "Internal server error" in event]
    assert len(errors) == 1, pipe.events
    assert pipe.events[errors[0] - 2:errors[0]] == ["abort", "close"], pipe.events
    assert (pipe.aborts, pipe.closes) == (1, 1)
    assert end_line(caplog)["outcome"] == "error"


@pytest.mark.parametrize("pipe_class", [CloseFailsPipe, AbortFailsPipe], ids=["close-fails", "abort-fails"])
@pytest.mark.parametrize("name, openai", ROUTES, ids=ROUTE_IDS)
def test_a_cleanup_that_raises_does_not_break_the_close(sm, caplog, name, openai, pipe_class):
    """Criterion 4: close() or request_abort() of the pipe raises while the server closes the
    stream. A cleanup that raised would make the guard yield its error line during the close,
    and the close would raise RuntimeError("generator ignored GeneratorExit"). A failed abort
    still closes the pipe."""
    manager = Manager(["Hel", "lo", "!"], "finished", pipe_class=pipe_class)
    stream = stream_of(sm, name, manager, openai)
    next(stream)

    stream.close()

    pipe = manager.pipes[0]
    assert (pipe.aborts, pipe.closes) == (1, 1)
    assert end_line(caplog)["outcome"] == "client gone"
    logged = [r for r in caplog.records if r.name == "rkllama.server_utils" and r.exc_info]
    assert len(logged) == 1 and isinstance(logged[0].exc_info[1], OSError), [r.getMessage() for r in caplog.records]
    assert logged[0].levelno == logging.ERROR


@pytest.mark.parametrize("name", ["chat", "generate"])
def test_closing_a_v1_stream_closes_the_ollama_stream_at_once(sm, caplog, name):
    """Criterion 5: the abort does not wait until the Ollama stream is garbage collected; here
    a reference to it is held, so only an explicit close ends it."""
    manager = Manager(["Hel", "lo", "!"], "finished")
    answer = handler_answer(sm, name, manager, True)
    stream = route_answer(answer, True, True, is_chat=name == "chat").response
    next(stream)

    stream.close()

    pipe = manager.pipes[0]
    assert (pipe.aborts, pipe.closes) == (1, 1)
    assert end_line(caplog)["outcome"] == "client gone"
    assert answer.response.gi_frame is None   # the Ollama stream has ended


@pytest.mark.parametrize("name", ["chat", "generate"])
def test_a_v1_converter_failure_ends_as_error_and_aborts_the_run(sm, caplog, monkeypatch, name):
    """Criterion 6: the converter raises on the second Ollama line. What the client gets is
    out of scope (a cut stream, as before); the request ends as an error, not client gone."""
    fu = sys.modules["rkllama.api.format_utils"]
    attr = ("ollama_chat_stream_to_openai_chat_completions_chunks" if name == "chat"
            else "ollama_generate_stream_to_openai_completions_chunks")
    convert = getattr(fu, attr)
    calls = []

    def fails_on_the_second_line(lines, *args, **kwargs):
        calls.append(lines)
        if len(calls) == 2:
            raise RuntimeError(SECRET)
        yield from convert(lines, *args, **kwargs)

    monkeypatch.setattr(fu, attr, fails_on_the_second_line)
    manager = Manager(["Hel", "lo", "!"], "finished")
    answer = handler_answer(sm, name, manager, True)
    stream = route_answer(answer, True, True, is_chat=name == "chat").response

    with pytest.raises(RuntimeError, match=SECRET):
        list(stream)

    pipe = manager.pipes[0]
    assert (pipe.aborts, pipe.closes) == (1, 1)
    assert end_line(caplog)["outcome"] == "error"
    assert answer.response.gi_frame is None
