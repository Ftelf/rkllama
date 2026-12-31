"""Request lifecycle lines of the server log, and the stop reason of an answer.

Each chat, generate, embed, image, speech, transcription and translation request that is not refused
before the load of its model logs one start line and at most one end line, with the same short random id:

    request 3fa9c21e start endpoint=chat api=ollama model=qwen2.5:3b
    request 3fa9c21e end outcome=finished duration_ms=1840 tokens=57 prompt_tokens=214 prompt_ms=310 answer_ms=1420 tokens_per_second=40.14

The fields after ``tokens`` are there only for a chat or generate run whose worker reported stats
that are not all zero, and for a run that a stop text ended. StopTextPipe measures the fields of
such a run, and its ``prompt_tokens`` is ``-``.
The ``request <id>`` lines of the worker and the worker manager carry the same id.

This module logs only categories, numbers and the model name: never prompt text, response text,
options or error texts, which can hold user content.

The module imports nothing from the package, so a test can load it by path without the native
Rockchip libraries.
"""
import logging
import re
import secrets
import threading
import time

logger = logging.getLogger("rkllama.request")

FINISHED = "finished"
TOKEN_LIMIT = "token limit"
CLIENT_GONE = "client gone"
ABORTED = "aborted"
STOP_TEXT = "stop text"
TIMED_OUT = "timed out"          # no worker message within max_seconds_waiting_worker_response, also in mid-answer
WORKER_DEAD = "worker dead"      # the worker process exited or closed the pipe without a result
ERROR = "error"

_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")


def clean(value):
    """A value as one line: the model name is client input and must not forge log lines."""
    return _CONTROL_CHARS.sub("?", str(value))


def hit_token_limit(options, token_count):
    """True if max_new_tokens cut the answer.

    The worker reports no finish reason, so the token count decides. The runtime counts
    max_new_tokens - 1 tokens for a cut answer (measured on RK3588 with RKLLM runtime 1.3.1:
    limits of 6, 8, 12 and 16 gave 5, 7, 11 and 15). An answer that ends by itself on exactly
    that count also gives True. A limit of 0 or less gives False. The chat and generate handlers
    replace it by the free context (EndpointHandler.limit_to_free_context)."""
    try:
        limit = int((options or {}).get("max_new_tokens"))
        return limit > 0 and int(token_count) >= limit - 1
    except (TypeError, ValueError):
        return False


def outcome_of_final_stats(options, prompt_token_count, token_count, prompt_eval, eval_time):
    """The outcome for the final message of a run that was not reported as an error.

    ``prompt_token_count`` is None only if a stop text ended the answer (StopTextPipe).
    All-zero stats are the worker's report of an aborted run (run_rkllm_worker). Only the reader
    of the request can abort it, and that reader stops reading, so ABORTED here is unexpected."""
    if prompt_token_count is None:
        return STOP_TEXT
    if not any((prompt_token_count, token_count, prompt_eval, eval_time)):
        return ABORTED
    if hit_token_limit(options, token_count):
        return TOKEN_LIMIT
    return FINISHED


def done_reason_of(outcome):
    """The done_reason of Ollama (llm/server.go, DoneReason.String). It comes from the logged
    outcome, so the answer and the log agree about a token limit."""
    return "length" if outcome == TOKEN_LIMIT else "stop"


class RequestTrace:
    def __init__(self, endpoint, model, api="ollama"):
        self.id = secrets.token_hex(4)
        self.endpoint = endpoint
        self.model = model
        self.api = api
        # Chat and generate: answer tokens, the worker's count if it finished, else those read so far.
        # Embed: input tokens. A .gguf model: only the count in the usage data of llama-server.
        # None (logged as "-") if no count is known
        self.tokens = None
        self.speed = ""
        self.outcome = None
        # True for a streamed answer: traced_stream ends the trace, not the return of the handler
        self.owned_by_stream = False
        # Values of time.monotonic(). _with_loaded_model sets ``loaded`` after the load of the model
        self.started = self.loaded = time.monotonic()
        self._lock = threading.Lock()
        self._ended = False

    def start(self):
        logger.info("request %s start endpoint=%s api=%s model=%s", self.id, self.endpoint, self.api, clean(self.model))

    def set_outcome(self, outcome):
        """The first outcome wins, so the ERROR of a request that raised does not replace a timeout,
        a client drop or a dead worker. A direct assignment to ``outcome`` replaces it."""
        if self.outcome is None:
            self.outcome = outcome

    def set_stats(self, prompt_tokens, tokens, prompt_ns, answer_ns):
        """The all-zero stats of an aborted run say nothing about its speed, so the end line has
        only ``tokens`` of them. A ``prompt_tokens`` of None is not known."""
        self.tokens = tokens
        if not any((prompt_tokens, tokens, prompt_ns, answer_ns)):
            return
        per_second = f"{(tokens or 0) * 1e9 / answer_ns:.2f}" if answer_ns else "-"
        self.speed = (f" prompt_tokens={'-' if prompt_tokens is None else prompt_tokens} prompt_ms={(prompt_ns or 0) // 1_000_000}"
                      f" answer_ms={(answer_ns or 0) // 1_000_000} tokens_per_second={per_second}")

    def end(self, outcome=None):
        if outcome is not None:
            self.set_outcome(outcome)
        with self._lock:
            if self._ended:
                return
            self._ended = True
        logger.info("request %s end outcome=%s duration_ms=%d tokens=%s%s",
                    self.id, self.outcome or ERROR, (time.monotonic() - self.started) * 1000,
                    "-" if self.tokens is None else self.tokens, self.speed)


class NullTrace:
    id = None
    tokens = None
    outcome = None
    owned_by_stream = False
    started = loaded = 0.0

    def start(self):
        pass

    def set_outcome(self, outcome):
        pass

    def set_stats(self, prompt_tokens, tokens, prompt_ns, answer_ns):
        pass

    def end(self, outcome=None):
        pass


NULL_TRACE = NullTrace()


def traced_stream(trace, stream):
    """A close of the generator raises GeneratorExit here. The server closes it when the client leaves, and
    format_utils.handle_ollama_response after the last line of a /v1 stream. That stream already has its
    outcome, and set_outcome keeps the first one."""
    try:
        yield from stream
    except GeneratorExit:
        trace.set_outcome(CLIENT_GONE)
        raise
    finally:
        trace.end()
