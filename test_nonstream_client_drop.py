"""
Off-device tests for issue #92: a non-stream /api/chat or /api/generate (and the /v1 forms)
whose client closes its connection while the worker is still answering.

Before the fix the handler read the worker's messages until the answer was complete and the
model decoded to the end (board evidence: after a drop 1 s into the request, all 389 tokens
were decoded and the request ended `finished`). Streams already saw a drop (issue #31).
Now every wait for a worker message of a non-stream request peeks at the client socket
(werkzeug's `werkzeug.socket`), also when the message is ready at once, because tokens come
faster than the check slice. On a drop the request is aborted on its own pipe, the pipe is
closed, the trace ends as "client gone" with the tokens read so far, and the request answers
HTTP 499 as an ApiError: Ollama's {"error": ...} on /api, an OpenAI error object on /v1.

Without a client socket (no request context, another WSGI server) every wait is the single
poll(timeout) of before. The REAL server_utils.py runs on the scripted pipes of
test_stream_timeout.py; the client sockets are real socket pairs. What a real werkzeug server
does when the client closes cannot be checked off-device.
"""
import json
import socket

import pytest

from test_nonstream_timeout import ROUTES, ROUTE_IDS, call
from test_request_log import END, FINISHED, request_lines
from test_stream_client_drop import PrefillPipe
from test_stream_timeout import ScriptedManager, ScriptedPipe, end_line, sm  # noqa: F401

TOKENS = [f"t{i}," for i in range(50)]
DROP_AFTER = 3   # tokens read before the client closes


class RecordingPipe(ScriptedPipe):
    """A scripted pipe that records the timeout of every poll."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.polls = []

    def poll(self, timeout=None):
        self.polls.append(timeout)
        return super().poll(timeout)


def dropping_pipe(client_end, after):
    """A pipe class whose client closes its connection once ``after`` messages were received:
    a client that clicks stop while the model is decoding."""
    class DroppingPipe(RecordingPipe):
        received = 0

        def recv(self):
            message = super().recv()
            DroppingPipe.received += 1
            if DroppingPipe.received == after:
                client_end.close()
            return message
    return DroppingPipe


@pytest.fixture
def sockets(monkeypatch, sm):  # noqa: F811
    """A real connection whose server end is the request's socket (``_client_socket``)."""
    server_end, client_end = socket.socketpair()
    monkeypatch.setattr(sm, "_client_socket", lambda: server_end)
    yield client_end
    server_end.close()
    client_end.close()


@pytest.fixture
def fake_clock(monkeypatch, sm):  # noqa: F811
    """A clock that moves one slice per reading, so a wait that never ends by itself reaches
    the worker timeout at once instead of in real time."""
    clock = [0.0]

    def monotonic():
        clock[0] += sm.FIRST_MESSAGE_POLL_SLICE
        return clock[0]

    monkeypatch.setattr(sm.time, "monotonic", monotonic)


def end_lines(caplog):
    return [END.search(line) for line in request_lines(caplog) if END.search(line)]


def text_of_answer(response, name, openai):
    body = json.loads(response.get_data())
    if openai:
        choice = body["choices"][0]
        return choice["message"]["content"] if name == "chat" else choice["text"]
    return body["message"]["content"] if name == "chat" else body["response"]


@pytest.mark.parametrize("name, openai", ROUTES, ids=ROUTE_IDS)
def test_a_client_that_leaves_mid_answer_aborts_the_request_with_499(sm, caplog, sockets, name, openai):  # noqa: F811
    manager = ScriptedManager(list(TOKENS), "finished", pipe_class=dropping_pipe(sockets, DROP_AFTER))

    response, code = call(sm, name, manager, openai)
    body = json.loads(response.get_data())

    assert code == 499
    assert "x-should-retry" not in response.headers
    assert list(body) == ["error"], body
    if openai:
        error = body["error"]
        assert error["type"] == "api_error" and error["param"] is None and error["code"] is None
        message = error["message"]
    else:
        message = body["error"]
    assert "disconnected" in message

    pipe = manager.pipes[0]
    assert pipe.aborts == 1 and pipe.closed
    assert len(pipe.messages) == len(TOKENS) - DROP_AFTER, "the handler kept reading after the drop"
    ends = end_lines(caplog)
    assert len(ends) == 1, request_lines(caplog)
    assert ends[0]["outcome"] == "client gone" and ends[0]["tokens"] == str(DROP_AFTER)
    assert manager.ended == 1   # the model's busy mark is released
    assert any("disconnected" in r.getMessage() and "non-stream" in r.getMessage() and f"after {DROP_AFTER} " in r.getMessage()
               for r in caplog.records)


@pytest.mark.parametrize("name, openai", ROUTES, ids=ROUTE_IDS)
def test_a_client_that_leaves_during_the_prefill_aborts_the_request_with_499(sm, caplog, sockets, name, openai):  # noqa: F811
    sockets.close()
    manager = ScriptedManager([], "timeout", pipe_class=PrefillPipe)

    response, code = call(sm, name, manager, openai)

    assert code == 499
    pipe = manager.pipes[0]
    assert pipe.aborts == 1 and pipe.closed
    assert pipe.polls == [sm.FIRST_MESSAGE_POLL_SLICE]  # one slice, not the whole worker timeout
    ends = end_lines(caplog)
    assert len(ends) == 1 and ends[0]["outcome"] == "client gone" and ends[0]["tokens"] == "0"
    assert manager.ended == 1


@pytest.mark.parametrize("name, openai", ROUTES, ids=ROUTE_IDS)
def test_a_client_still_connected_gets_the_unchanged_answer(sm, caplog, sockets, name, openai):  # noqa: F811
    manager = ScriptedManager(["Hel", "lo"], "finished", pipe_class=RecordingPipe)

    response, code = call(sm, name, manager, openai)

    assert code == 200
    assert text_of_answer(response, name, openai) == "Hello"
    pipe = manager.pipes[0]
    assert pipe.aborts == 0
    assert pipe.polls == [sm.FIRST_MESSAGE_POLL_SLICE] * 3   # two tokens and the final message, each waited for in a slice
    assert end_lines(caplog)[0]["outcome"] == "finished"
    assert manager.ended == 1


@pytest.mark.parametrize("name, openai", ROUTES, ids=ROUTE_IDS)
def test_without_a_client_socket_each_wait_is_one_poll_as_before(sm, monkeypatch, caplog, name, openai):  # noqa: F811
    monkeypatch.setattr(sm, "_client_socket", lambda: None)
    manager = ScriptedManager(["Hel", "lo"], "finished", pipe_class=RecordingPipe)

    response, code = call(sm, name, manager, openai)

    timeout = int(sm.rkllama.config.get("model", "max_seconds_waiting_worker_response"))
    assert code == 200
    assert text_of_answer(response, name, openai) == "Hello"
    assert manager.pipes[0].polls == [timeout] * 3   # two tokens and the final message


@pytest.mark.parametrize("name, openai", ROUTES, ids=ROUTE_IDS)
def test_without_a_client_socket_a_silent_worker_times_out_after_one_poll(sm, monkeypatch, caplog, name, openai):  # noqa: F811
    monkeypatch.setattr(sm, "_client_socket", lambda: None)
    manager = ScriptedManager([], "timeout", pipe_class=RecordingPipe)

    response, code = call(sm, name, manager, openai)

    assert code == 504
    assert manager.pipes[0].polls == [int(sm.rkllama.config.get("model", "max_seconds_waiting_worker_response"))]
    assert end_lines(caplog)[0]["outcome"] == "timed out"


def test_a_connected_client_waits_in_slices_until_the_worker_timeout(sm, caplog, sockets, fake_clock):  # noqa: F811
    manager = ScriptedManager(["Hel"], "timeout", pipe_class=RecordingPipe)

    response, code = call(sm, "chat", manager, False)

    assert code == 504
    pipe = manager.pipes[0]
    timeout = int(sm.rkllama.config.get("model", "max_seconds_waiting_worker_response"))
    # the first message is ready at once (one poll); the silent wait after it takes one slice per
    # clock reading until the timeout: timeout / slice polls in all (the fake clock moves one slice per reading)
    assert len(pipe.polls) == int(timeout / sm.FIRST_MESSAGE_POLL_SLICE)
    assert all(0 < t <= sm.FIRST_MESSAGE_POLL_SLICE for t in pipe.polls)
    ends = end_lines(caplog)
    assert len(ends) == 1 and ends[0]["outcome"] == "timed out" and ends[0]["tokens"] == "1"


@pytest.mark.parametrize("name, openai", ROUTES, ids=ROUTE_IDS)
def test_a_client_that_shuts_down_only_its_sending_side_is_taken_as_gone(sm, caplog, sockets, name, openai):  # noqa: F811
    """The documented false positive of _peer_closed: a half-closed client that still reads
    gets 499 for a non-stream request, also when the worker's first message is ready."""
    sockets.shutdown(socket.SHUT_WR)
    manager = ScriptedManager(["Hel", "lo"], "finished", pipe_class=RecordingPipe)

    response, code = call(sm, name, manager, openai)

    assert code == 499
    pipe = manager.pipes[0]
    assert pipe.aborts == 1 and pipe.closed
    ends = end_lines(caplog)
    assert len(ends) == 1 and ends[0]["outcome"] == "client gone" and ends[0]["tokens"] == "0"
    assert manager.ended == 1


def stepping_pipe(clock, step):
    """A pipe class that moves ``clock`` forward by ``step`` seconds each time a message is received:
    a worker that sends every message just inside the worker timeout."""
    class SteppingPipe(RecordingPipe):
        def recv(self):
            clock[0] += step
            return super().recv()
    return SteppingPipe


@pytest.mark.parametrize("name, openai", ROUTES, ids=ROUTE_IDS)
def test_the_worker_timeout_restarts_for_each_message(sm, monkeypatch, caplog, sockets, name, openai):  # noqa: F811
    """The timeout is per message, not per request: an answer whose messages each come
    1 s before the timeout runs for many times the timeout in all and still ends with 200."""
    timeout = int(sm.rkllama.config.get("model", "max_seconds_waiting_worker_response"))
    clock = [1000.0]
    monkeypatch.setattr(sm.time, "monotonic", lambda: clock[0])
    manager = ScriptedManager(["Hel", "lo", "!", "?"], "finished", pipe_class=stepping_pipe(clock, timeout - 1))

    response, code = call(sm, name, manager, openai)

    assert code == 200
    assert text_of_answer(response, name, openai) == "Hello!?"
    assert clock[0] - 1000.0 > 3 * timeout   # the request outlasted the timeout several times
    assert manager.pipes[0].aborts == 0
    assert end_lines(caplog)[0]["outcome"] == "finished"


# --- the stream path keeps its behavior ------------------------------------------------------

def test_a_stream_whose_first_message_is_ready_is_not_checked_for_a_drop(sm, sockets):  # noqa: F811
    """Only a non-stream request peeks when a message is ready at once: a stream keeps the
    wait of issue #31 (a check only when the wait has to wait)."""
    sockets.close()
    manager = ScriptedManager(["Hel", "lo"], "finished", (FINISHED, 7, 2, 10, 20), pipe_class=RecordingPipe)
    sm.variables.worker_manager_rkllm = manager

    result = sm.GenerateEndpointHandler.handle_request("qwen-test", "q", stream=True)

    assert not isinstance(result, tuple), "the stream was refused although its first message was ready"
    assert manager.pipes[0].aborts == 0
    list(result.response)   # drain: the stream ends its trace
