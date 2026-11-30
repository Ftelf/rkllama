"""
Off-device tests for issue #31: a client that closes a stream while the prompt is
still being prefilled.

The stream handlers wait for the worker's first message before the response starts
(issue #47); nothing touched the client socket during that wait, so a drop was seen
only at the first token. Now the wait peeks at the client socket (werkzeug's
`werkzeug.socket`) every FIRST_MESSAGE_POLL_SLICE seconds. When the peer has closed,
the request is aborted on its own pipe (the worker skips it if it is still queued;
a running prefill still finishes on the NPU: rkllm_abort cannot cut it, measured on
rk-sbox), the trace ends as "client gone" and the handler returns at once.

Without a client socket (no request context, another WSGI server) the wait is the
single poll(timeout) of before. The REAL server_utils.py runs on the scripted pipes of
test_stream_timeout.py; the client sockets are real socket pairs.
"""
import socket

import pytest

from test_stream_timeout import ROUTES, ROUTE_IDS, ScriptedManager, ScriptedPipe, call, end_line, read_stream, sm  # noqa: F401
from test_request_log import FINISHED


class PrefillPipe(ScriptedPipe):
    """A worker still prefilling: no first message ever arrives (until the test says so)."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.polls = []

    def poll(self, timeout=None):
        self.polls.append(timeout)
        return False


@pytest.fixture
def client(monkeypatch, sm):  # noqa: F811
    """The server end of a real connection, handed to server_utils as the request's socket."""
    server_end, client_end = socket.socketpair()
    monkeypatch.setattr(sm, "_client_socket", lambda: server_end, raising=False)  # unused before the fix
    # A fake clock that moves one slice per reading, so a wait that never sees the drop ends
    # at the worker timeout at once instead of spinning for it in real time
    clock = [0.0]

    def monotonic():
        clock[0] += 0.25
        return clock[0]

    monkeypatch.setattr(sm.time, "monotonic", monotonic)
    yield client_end
    server_end.close()
    client_end.close()


@pytest.mark.parametrize("name, openai", ROUTES, ids=ROUTE_IDS)
def test_a_client_that_leaves_during_the_prefill_is_detected_and_its_request_aborted(sm, caplog, client, name, openai):  # noqa: F811
    client.close()  # the client clicked stop: its end of the connection is closed
    manager = ScriptedManager([], "timeout", pipe_class=PrefillPipe)

    result = call(sm, name, manager, openai)

    assert isinstance(result, tuple), "the stream started although the client had left"
    end = end_line(caplog)
    assert end["outcome"] == "client gone" and end["tokens"] == "0"
    pipe = manager.pipes[0]
    assert pipe.aborts == 1 and pipe.closed
    assert pipe.polls == [sm.FIRST_MESSAGE_POLL_SLICE]  # one slice, not the whole worker timeout
    assert any("disconnected" in r.getMessage() and "first token" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("name, openai", ROUTES, ids=ROUTE_IDS)
def test_a_client_still_connected_gets_the_unchanged_stream(sm, client, name, openai):  # noqa: F811
    manager = ScriptedManager(["Hel", "lo"], "finished", (FINISHED, 7, 2, 10, 20))
    chunks = read_stream(call(sm, name, manager, openai), openai)

    assert manager.pipes[0].aborts == 0
    assert chunks[-1] == "[DONE]" if openai else chunks[-1]["done"] is True


def test_a_connected_client_waits_in_slices_until_the_worker_timeout(sm, caplog, client):  # noqa: F811
    manager = ScriptedManager([], "timeout", pipe_class=PrefillPipe)  # the client fixture's fake clock

    response, code = call(sm, "generate", manager, False)

    assert code == 504
    pipe = manager.pipes[0]
    assert len(pipe.polls) > 1 and all(0 < t <= sm.FIRST_MESSAGE_POLL_SLICE for t in pipe.polls)
    assert end_line(caplog)["outcome"] == "timed out"


def test_without_a_client_socket_the_wait_is_one_poll_as_before(sm, monkeypatch):  # noqa: F811
    monkeypatch.setattr(sm, "_client_socket", lambda: None)
    manager = ScriptedManager([], "timeout", pipe_class=PrefillPipe)

    response, code = call(sm, "chat", manager, False)

    assert code == 504
    assert manager.pipes[0].polls == [int(sm.rkllama.config.get("model", "max_seconds_waiting_worker_response"))]


# --- the socket peek itself --------------------------------------------------------------

@pytest.fixture
def pair():
    a, b = socket.socketpair()
    yield a, b
    a.close()
    b.close()


def test_peer_closed_is_true_once_the_client_closed(sm, pair):  # noqa: F811
    server_end, client_end = pair
    assert sm._peer_closed(server_end) is False   # idle connection
    client_end.close()
    assert sm._peer_closed(server_end) is True


def test_pipelined_bytes_are_not_a_drop_and_are_left_unread(sm, pair):  # noqa: F811
    server_end, client_end = pair
    client_end.sendall(b"GET / HTTP/1.1\r\n")
    assert sm._peer_closed(server_end) is False
    assert server_end.recv(64) == b"GET / HTTP/1.1\r\n"  # peeked, not consumed


def test_a_half_closed_client_looks_gone(sm, pair):  # noqa: F811
    """Known false positive, documented: a client that shuts down its sending side and
    still reads is taken as gone (no known client does this before the first token)."""
    server_end, client_end = pair
    client_end.shutdown(socket.SHUT_WR)
    assert sm._peer_closed(server_end) is True
