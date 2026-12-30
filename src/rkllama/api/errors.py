"""Errors that end a request before its answer starts.

A handler raises ApiError, and ``handle_api_error`` (server.py) answers in the shape of the
protocol of the request:

- Ollama: docs/api/errors.mdx, "Error messages"
- OpenAI: openapi.yaml, ``ErrorResponse`` and ``Error``

A started stream reports an error of its run as a line, not as an ApiError (Ollama
docs/api/errors.mdx, "Errors that occur while streaming").

The module imports nothing from Flask or the package, so a test can load it by path without the
native Rockchip libraries.
"""

OLLAMA = "ollama"
OPENAI = "openai"

# A fixed text, because the text of the exception can hold server paths
INTERNAL_ERROR_MESSAGE = "Internal server error; details are in the rkllama server log"


class WorkerDeadError(RuntimeError):
    """The worker process exited or closed the pipe of a task without a result."""


class ApiError(Exception):
    """``type``, ``code`` and ``param`` are fields of the OpenAI error, so only a /v1 answer shows
    them. ``headers`` go out on both protocols."""

    def __init__(self, status, message, type="api_error", code=None, param=None, headers=None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.type = type
        self.code = code
        self.param = param
        self.headers = headers


def protocol_of(path):
    return OPENAI if path.startswith("/v1/") else OLLAMA


def error_body(protocol, err):
    if protocol == OPENAI:
        return {"error": {"message": err.message, "type": err.type, "param": err.param, "code": err.code}}
    return {"error": err.message}
