"""
Off-device tests for issue #232: an unexpected exception in rkllama's own code while a
streamed /api/chat or /api/generate (and the /v1 streams converted from them) runs.

Before the fix the exception left the stream generator, and Werkzeug cut the chunked body
(the client saw a broken transfer, no error). Now (option B, decided by @Ftelf 2026-12-11):
the stream ends with one Ollama error line, `{"error": <fixed text>}` (Ollama v0.40.21
docs/api/errors.mdx, "Errors that occur while streaming"), which /v1 turns into its error
frame and `[DONE]` (issue #227), as for a worker error. The text is fixed, because an
exception text can hold server paths (issue #160); the traceback goes to the server log, and
the request ends as error.

Deviation from Ollama, on purpose: an exception before the first chunk also gives the
error line (status 200), not a 500, as a timeout during chat's held-back phase already does.

The REAL server_utils.py and format_utils.py run on the scripted worker pipe of
test_request_log.py, with the harness of test_stream_timeout.py.
"""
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
    """On /v1, the stream without its closing [DONE] (exactly one). An /api stream is returned as it is."""
    if openai:
        assert chunks[-1] == "[DONE]" and chunks.count("[DONE]") == 1, chunks
        return chunks[:-1]
    return chunks


def _assert_logged_with_traceback(caplog):
    records = [r for r in caplog.records if r.name == "rkllama.server_utils" and r.exc_info]
    assert len(records) == 1, [r.getMessage() for r in caplog.records]
    assert records[0].levelno == logging.ERROR
    assert SECRET in str(records[0].exc_info[1])
    # the traceback names the request, so it matches the request's end line
    assert records[0].getMessage().startswith(f"request {end_line(caplog)['id']} "), records[0].getMessage()


@pytest.mark.parametrize("name, openai", ROUTES, ids=ROUTE_IDS)
def test_an_exception_after_the_tokens_ends_the_stream_with_one_error_line(sm, caplog, monkeypatch, name, openai):
    # The final chunk needs the durations: raising there fails after both tokens went out
    monkeypatch.setattr(sm.EndpointHandler, "calculate_durations", staticmethod(_raise))
    manager = ScriptedManager(["Hel", "lo"], "finished")
    chunks = read_stream(call(sm, name, manager, openai), openai)

    assert [text_of(c, name, openai) for c in chunks[:2]] == ["Hel", "lo"]
    # the two tokens and the error, nothing after it but [DONE] on /v1 (issue #227)
    chunks = _without_done(chunks, openai)
    assert len(chunks) == 3, chunks
    assert _error_message(chunks[-1], openai) == FIXED
    assert SECRET not in repr(chunks)
    assert end_line(caplog)["outcome"] == "error"   # not the finished set before the final chunk
    _assert_logged_with_traceback(caplog)


@pytest.mark.parametrize("name, openai", ROUTES, ids=ROUTE_IDS)
def test_an_exception_before_the_first_chunk_gives_only_the_error_line(sm, caplog, monkeypatch, name, openai):
    monkeypatch.setattr(sm.ChatEndpointHandler, "format_streaming_chunk", staticmethod(_raise))
    monkeypatch.setattr(sm.GenerateEndpointHandler, "format_streaming_chunk", staticmethod(_raise))
    manager = ScriptedManager(["Hel", "lo"], "finished")
    chunks = _without_done(read_stream(call(sm, name, manager, openai), openai), openai)

    assert len(chunks) == 1, chunks
    assert _error_message(chunks[0], openai) == FIXED
    assert SECRET not in repr(chunks)
    assert end_line(caplog)["outcome"] == "error"
    _assert_logged_with_traceback(caplog)
