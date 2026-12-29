import logging

import pytest

from test_stream_timeout import (ROUTES, ROUTE_IDS, ScriptedManager, call, end_line,  # noqa: F401
                                 read_stream, sm, text_of)

SECRET = "/srv/private/path/boom"
FIXED = "Internal server error; details are in the rkllama server log"


def _raise(*args, **kwargs):
    raise RuntimeError(SECRET)


def _error_message(chunk, openai):
    if openai:
        assert chunk["error"]["type"] == "api_error" and chunk["error"]["param"] is None, chunk
        return chunk["error"]["message"]
    assert list(chunk) == ["error"], chunk
    return chunk["error"]


def _without_done(chunks, openai):
    if openai:
        assert chunks[-1] == "[DONE]" and chunks.count("[DONE]") == 1, chunks
        return chunks[:-1]
    return chunks


def _assert_logged_with_traceback(caplog):
    records = [r for r in caplog.records if r.name == "rkllama.server_utils" and r.exc_info]
    assert len(records) == 1, [r.getMessage() for r in caplog.records]
    assert records[0].levelno == logging.ERROR
    assert SECRET in str(records[0].exc_info[1])
    assert records[0].getMessage().startswith(f"request {end_line(caplog)['id']} "), records[0].getMessage()


@pytest.mark.parametrize("name, openai", ROUTES, ids=ROUTE_IDS)
def test_an_exception_after_the_tokens_ends_the_stream_with_one_error_line(sm, caplog, monkeypatch, name, openai):
    # Only the final chunk needs the durations, so this fails after both tokens went out
    monkeypatch.setattr(sm.EndpointHandler, "calculate_durations", staticmethod(_raise))
    manager = ScriptedManager(["Hel", "lo"], "finished")
    chunks = read_stream(call(sm, name, manager, openai), openai)

    assert [text_of(c, name, openai) for c in chunks[:2]] == ["Hel", "lo"]
    chunks = _without_done(chunks, openai)
    assert len(chunks) == 3, chunks
    assert _error_message(chunks[-1], openai) == FIXED
    assert SECRET not in repr(chunks)
    assert end_line(caplog)["outcome"] == "error"   # the last worker message already set finished
    _assert_logged_with_traceback(caplog)


@pytest.mark.parametrize("openai", [False, True], ids=["api", "v1"])
def test_an_exception_before_the_first_chunk_of_generate_gives_only_the_error_line(sm, caplog, monkeypatch, openai):
    """Ollama answers such an error with an HTTP error status (server/routes.go, streamResponse). Here
    the handler has already returned its stream with the status 200."""
    monkeypatch.setattr(sm.GenerateEndpointHandler, "format_streaming_chunk", staticmethod(_raise))
    manager = ScriptedManager(["Hel", "lo"], "finished")
    chunks = _without_done(read_stream(call(sm, "generate", manager, openai), openai), openai)

    assert len(chunks) == 1, chunks
    assert _error_message(chunks[0], openai) == FIXED
    assert SECRET not in repr(chunks)
    assert end_line(caplog)["outcome"] == "error"
    _assert_logged_with_traceback(caplog)


@pytest.mark.parametrize("openai", [False, True], ids=["api", "v1"])
def test_an_exception_before_the_first_chunk_of_chat_raises_and_closes_the_pipe(sm, caplog, monkeypatch, openai):
    """Flask gives it to the error handler of server.py, which answers with the status 500."""
    monkeypatch.setattr(sm.ChatEndpointHandler, "format_streaming_chunk", staticmethod(_raise))
    manager = ScriptedManager(["Hel", "lo"], "finished")
    with pytest.raises(RuntimeError, match=SECRET):
        call(sm, "chat", manager, openai)

    assert end_line(caplog)["outcome"] == "error"
    assert manager.pipes[0].closed
