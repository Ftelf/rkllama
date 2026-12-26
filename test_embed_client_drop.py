import json
import logging
import socket
import sys

import pytest

from test_answer_at_route import EmbedWorker, _answer, _embed
from test_request_log import one_start_and_one_end

TEXTS = ["a", "b", "c", "d", "e"]


class DropWorker(EmbedWorker):
    """The client leaves when the server reads the vector number ``drop_at``. ``failure`` is raised
    instead of the first vector."""

    def __init__(self, client=None, drop_at=None, failure=None):
        super().__init__(vector=(3.0, 4.0))
        self.client, self.drop_at, self.failure = client, drop_at, failure
        self.pipes = []

    def embedding(self, *args, **kwargs):
        pipe = super().embedding(*args, **kwargs)
        self.pipes.append(pipe)
        number, answer = len(self.pipes), pipe.recv

        def recv():
            if self.failure is not None:
                raise self.failure
            if number == self.drop_at:
                self.client.close()
            return answer()

        pipe.recv = recv
        return pipe


@pytest.fixture
def client_socket():
    server_end, client_end = socket.socketpair()
    yield server_end, client_end
    server_end.close()
    client_end.close()


def _embed_with_socket(monkeypatch, tmp_path, path, fields, server_end, **worker):
    server, worker = _embed(monkeypatch, tmp_path, path, fields, worker_class=DropWorker, **worker)
    # The module of the handlers is not in sys.modules (_route)
    handler = sys.modules["rkllama.api.server_utils"].EmbedEndpointHandler
    monkeypatch.setitem(handler.handle_complete.__func__.__globals__, "_client_socket", lambda: server_end)
    return server, worker


@pytest.mark.parametrize("path, fields, drop_at", [
    ("/api/embed", {"input": TEXTS}, 2),
    ("/v1/embeddings", {"input": TEXTS}, 2),
    ("/api/embeddings", {"prompt": "a"}, 0),
], ids=["ollama", "openai", "legacy"])
def test_a_client_that_leaves_ends_the_embed_request_with_499(monkeypatch, tmp_path, caplog, client_socket, path, fields,
                                                              drop_at):
    caplog.set_level(logging.INFO, logger="rkllama.request")
    server_end, client_end = client_socket
    server, worker = _embed_with_socket(monkeypatch, tmp_path, path, fields, server_end, client=client_end, drop_at=drop_at)
    if drop_at == 0:
        client_end.close()

    with pytest.raises(server.ApiError) as info:
        server.embeddings_ollama()

    assert (info.value.status, info.value.type) == (499, "api_error")
    assert worker.texts == TEXTS[:drop_at + 1], "no text may start after the server saw the drop"
    assert [pipe.aborts for pipe in worker.pipes] == [0] * drop_at + [1]
    assert all(pipe.closed for pipe in worker.pipes)
    assert worker.ended == 1
    _, end = one_start_and_one_end(caplog)
    assert (end["outcome"], end["tokens"]) == ("client gone", str(3 * drop_at))


def test_a_connected_client_gets_every_vector(monkeypatch, tmp_path, client_socket):
    server, worker = _embed_with_socket(monkeypatch, tmp_path, "/api/embed", {"input": TEXTS}, client_socket[0])
    status, body, _, _ = _answer(server.embeddings_ollama())
    assert (status, json.loads(body)["embeddings"]) == (200, [[0.6, 0.8]] * 5)
    assert [(pipe.aborts, pipe.closed) for pipe in worker.pipes] == [(0, True)] * 5


@pytest.mark.parametrize("failure", [EOFError("the worker exited"), RuntimeError("unexpected")],
                         ids=["dead-worker", "unexpected"])
def test_a_failed_read_closes_the_request_pipe(monkeypatch, tmp_path, client_socket, failure):
    server, worker = _embed_with_socket(monkeypatch, tmp_path, "/api/embed", {"input": TEXTS}, client_socket[0],
                                        failure=failure)
    with pytest.raises(server.ApiError) as info:
        server.embeddings_ollama()
    assert info.value.status == 500
    assert [pipe.closed for pipe in worker.pipes] == [True]
