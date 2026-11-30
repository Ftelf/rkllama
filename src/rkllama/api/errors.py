"""Errors that end a request before its answer starts (issue #69).

A handler raises ApiError where the request fails; the server's one error handler
(server.py, ``app.register_error_handler``) turns it into the answer, in the error
shape of the protocol the request came in on:

- Ollama (``/api/*``): ``{"error": message}`` (docs/specs ollama docs/api/errors.mdx,
  "Error messages");
- OpenAI (``/v1/*``): ErrorResponse, ``{"error": {"message", "type", "param", "code"}}``
  (docs/specs openai openapi.yaml, ``ErrorResponse`` and ``Error``).

Errors inside an answer that has already started (a stream) are not ApiErrors: they stay
with the stream formatter.

This module imports nothing from Flask or the rest of the package, so it loads off-device.
"""

OLLAMA = "ollama"
OPENAI = "openai"


class ApiError(Exception):
    """A failed request: HTTP ``status`` with ``message``. ``type``, ``code`` and ``param``
    are the OpenAI Error fields (only a /v1 answer shows them); ``headers`` go out with
    the answer on both protocols."""

    def __init__(self, status, message, type="server_error", code=None, param=None, headers=None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.type = type
        self.code = code
        self.param = param
        self.headers = headers


def protocol_of(path):
    """The protocol of a request path: OPENAI for ``/v1/...``, else OLLAMA."""
    return OPENAI if path.startswith("/v1/") else OLLAMA


def error_body(protocol, err):
    """The error body of ``err`` (an ApiError) in the shape of ``protocol``."""
    if protocol == OPENAI:
        return {"error": {"message": err.message, "type": err.type, "param": err.param, "code": err.code}}
    return {"error": err.message}
