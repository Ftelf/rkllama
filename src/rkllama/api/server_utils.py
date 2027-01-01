import contextvars
import functools
import json
import time
import datetime
import logging
import hashlib
import base64
import os
import re
import shutil
import socket
import tempfile
import rkllama.api.variables as variables
from .worker import worker_error_message, WORKER_TASK_ERROR, WORKER_TASK_FINISHED
from transformers import AutoTokenizer, PreTrainedTokenizerFast
from transformers.utils import cached_file
from flask import jsonify, Response
from .chat_types import ChatTypeError
from .format_utils import GO_SPACE, create_format_instruction, validate_format_response, get_base64_image_from_pil, get_url_image_from_pil, new_thinking_parser, ollama_empty_answer
from .model_utils import get_property_modelfile, context_length_from_options, prompt_too_long_message, vision_encoder_settings
from .worker import ModelSlotsBusy
from .parsers import GenericParser, new_answer_parser, log_parser_selection, ParserError, RENDERERS, renderer_name, log_renderer_selection
from .errors import ApiError, WorkerDeadError, OLLAMA, INTERNAL_ERROR_MESSAGE
from .request_log import (RequestTrace, clean, NULL_TRACE, traced_stream, outcome_of_final_stats, done_reason_of, hit_token_limit,
                          TIMED_OUT, WORKER_DEAD, ERROR, FINISHED, CLIENT_GONE)
import rkllama.config

DEBUG_MODE = rkllama.config.is_debug_mode()

logger = logging.getLogger("rkllama.server_utils")

# Takes the place of <image> until the chat template is applied, because a text of the client can have the
# word <image> too. Random, so that no client can write it. The number is the index of the image in the
# ``images`` of the endpoint handler
IMAGE_MARK = f"<rkllama-image-{os.urandom(8).hex()}-%s>"
IMAGE_MARKS = re.compile(IMAGE_MARK % r"(\d+)")

# The server is a gateway to the worker of the model, so worker_timeout_error has 504 and not 500, the
# status of a failed worker
WORKER_TIMEOUT_STATUS = 504

# Ollama server/routes.go, scheduleError: the status of a canceled request. Only a client that shut
# down its sending side and still reads can see it (_peer_closed)
CLIENT_GONE_STATUS = 499

WORKER_CLOSED_MESSAGE = "The model worker closed the connection without a result. Check the rkllama server log."


def worker_timeout_message(model_name, timeout):
    return (f"The worker of model '{model_name}' did not answer within {timeout} seconds "
            f"(max_seconds_waiting_worker_response). The model may still be busy with a long input: "
            f"try again later, or raise the limit.")


def worker_timeout_error(model_name, timeout, message=None):
    """Returns the error, and the caller raises it.

    ``x-should-retry: false`` stops the automatic retries of the OpenAI Python SDK, which retries each
    5xx (openai-python 3.76.1, _base_client.py, _should_retry). The worker can still be busy with the
    run after the timeout, so a retry waits behind it: with RKLLM runtime 1.3.1 on RK3588,
    rkllm_abort does not cut a prefill short."""
    return ApiError(WORKER_TIMEOUT_STATUS, message or worker_timeout_message(model_name, timeout),
                    code="timeout", headers={"x-should-retry": "false"})


def rknn_task_result(model_name, run, trace=NULL_TRACE):
    """Call ``run``, which raises like WorkerManager._run_rknn_task or run_rknn_process, and raise its
    failures as ApiError: a timeout as worker_timeout_error, the others as a 500."""
    try:
        return run()
    except TimeoutError as e:
        trace.set_outcome(TIMED_OUT)
        trace.tokens = 0
        raise worker_timeout_error(model_name, int(rkllama.config.get("model", "max_seconds_waiting_worker_response"))) from e
    except RuntimeError as e:
        if isinstance(e, WorkerDeadError):
            trace.set_outcome(WORKER_DEAD)
        raise ApiError(500, str(e)) from e


def guarded_stream(stream, model_name, trace):
    """Yield the chunks of ``stream``. An exception ends the stream with one error line and not with a
    cut connection (Ollama docs/api/errors.mdx, "Errors that occur while streaming")."""
    try:
        yield from stream
    except Exception:
        logger.exception(f"request {trace.id} streamed answer of model {model_name} failed")
        # A plain assignment, because the run can already have an outcome, for example finished
        trace.outcome = ERROR
        yield f"{json.dumps({'error': INTERNAL_ERROR_MESSAGE})}\n"


def abort_on_close(stream, parent_pipe, model_name, trace):
    """Yield the chunks of ``stream``. If it ends with the request pipe still open, abort the run and
    close the pipe. The pipe is still open if the server closed the stream because the client left, or
    if rkllama's own code raised. A finished answer, a worker error and a timeout close it earlier.

    guarded_stream wraps this generator, so the abort comes before the error line. The cleanup must
    not raise: guarded_stream would yield the error line into a stream that the server closes, and
    Python raises RuntimeError for that."""
    try:
        yield from stream
    finally:
        try:
            if not parent_pipe.closed:
                try:
                    parent_pipe.request_abort()
                finally:
                    parent_pipe.close()
        except Exception:
            logger.exception(f"request {trace.id} could not abort the run of model {model_name} on its pipe")


# Tokens kept free for the prompt template that the RKLLM runtime adds to a text input (rkllm.h,
# rkllm_set_chat_template). The token count of the HF tokenizer does not include it. Measured on
# RK3588 with RKLLM runtime 1.3.1: 12 tokens for Qwen3.5-2B. Other models are not measured
EMBED_TEMPLATE_MARGIN = 64


# The longest time in seconds between two checks of the client socket in wait_for_worker_message and
# wait_for_image_lock
FIRST_MESSAGE_POLL_SLICE = 0.25


def _client_socket():
    """The client connection of the current request. None outside a request, or if the WSGI server does
    not set ``werkzeug.socket``. The werkzeug server sets it."""
    try:
        from flask import has_request_context, request
    except ImportError:
        return None
    if not has_request_context():
        return None
    return request.environ.get("werkzeug.socket")


def _peer_closed(sock):
    """True if the client closed its end. A client that only shut down its sending side and still reads
    also gives True. Pending bytes are not consumed, and they hide a close behind them."""
    try:
        return sock.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT) == b""
    except (BlockingIOError, InterruptedError):
        return False
    except ConnectionError:
        return True
    except OSError:
        return False


WAIT_MESSAGE = "message"
WAIT_TIMEOUT = "timeout"
WAIT_CLIENT_GONE = "client gone"


def wait_for_worker_message(parent_pipe, timeout, check_ready=False):
    """Wait up to ``timeout`` seconds for one worker message. Returns WAIT_MESSAGE, WAIT_TIMEOUT or
    WAIT_CLIENT_GONE. For the last two, the caller must abort the run and close the pipe. A dead worker
    or a closed pipe also gives WAIT_MESSAGE. recv() then raises EOFError after the last message that
    the worker sent.

    Without ``check_ready``, a ready message ends the wait with no check of the client socket. A
    non-stream request reads one message per token, or per text of an embed request. These can come
    faster than FIRST_MESSAGE_POLL_SLICE, so it needs ``check_ready`` to see a client that left. The
    client that left then wins over a ready message: an error message of the worker is not read and not
    logged."""
    client = _client_socket()
    if client is None:
        return WAIT_MESSAGE if parent_pipe.poll(timeout) else WAIT_TIMEOUT
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return WAIT_TIMEOUT
        ready = parent_pipe.poll(min(FIRST_MESSAGE_POLL_SLICE, remaining))
        if ready and not check_ready:
            return WAIT_MESSAGE
        if _peer_closed(client):
            return WAIT_CLIENT_GONE
        if ready:
            return WAIT_MESSAGE


def wait_for_image_lock(lock, model_name):
    """Take the lock of the image requests. The caller must release it. Raises the worker timeout error
    after max_seconds_waiting_worker_response, and ApiError 499 if the client left, also if the lock
    is free (Ollama server/sched.go, processPending, skips a canceled request)."""
    timeout = int(rkllama.config.get("model", "max_seconds_waiting_worker_response"))
    client = _client_socket()
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        taken = lock.acquire(timeout=max(0, min(FIRST_MESSAGE_POLL_SLICE, remaining)))
        if client is not None and _peer_closed(client):
            if taken:
                lock.release()
            logger.info(f"The client of model {model_name} disconnected before its image request started")
            raise ApiError(CLIENT_GONE_STATUS, "The client disconnected before the image request started.")
        if taken:
            return
        if remaining <= 0:
            logger.error(f"The image request for model {model_name} waited {timeout} seconds for another image request.")
            raise worker_timeout_error(
                model_name, timeout,
                f"The request waited {timeout} seconds (max_seconds_waiting_worker_response) for another image "
                f"request, and no image was generated. Try again later, or raise the limit.")


PREFILL_DROP_UNLOAD_REASON = "prefill drop"

# The prefill drop of the current request: _with_loaded_model sets an empty dict, note_prefill_drop
# fills it. A context variable, because parallel requests run in threads of one process
_prefill_drop = contextvars.ContextVar("prefill_drop", default=None)


class StopTextPipe:
    """The request pipe of an answer that ends before the first of the texts ``stops``, as llama.cpp
    b12973, tools/server/server-context.cpp, process_token.

    While the end of the text can still become a stop text, recv() holds back all text that it has not
    given yet, and gives "" for the token. The held text comes with a later token or before the final
    message. It is dropped if the token limit cut the answer or if the run failed.

    After a match, the run is aborted, and recv() gives a final message with the tokens and the times
    that this object measured. Its prompt count is None, because an aborted run reports only zeros."""

    def __init__(self, pipe, stops, options, request_id):
        self._pipe = pipe
        self._request_id = request_id
        self._stops = stops
        self._options = options
        self._held = ""
        self._final = None
        self._tokens = 0
        self._started = self._first_token = time.monotonic_ns()

    def __getattr__(self, name):
        return getattr(self._pipe, name)

    def poll(self, timeout=0.0):
        return self._final is not None or self._pipe.poll(timeout)

    def recv(self):
        if self._final is not None:
            return self._final
        message = self._pipe.recv()
        if worker_error_message(message) is not None:
            return message
        if isinstance(message, tuple):
            if not self._held:
                return message
            if hit_token_limit(self._options, message[2]):
                logger.info(f"request {self._request_id}: the answer ends with the start of a stop text, which is not sent")
                return message
            self._final = message
            return self._held

        if not self._tokens:
            self._first_token = time.monotonic_ns()
        self._tokens += 1
        text = self._held + message
        matches = [text.index(stop) for stop in self._stops if stop in text]
        if matches:
            self._pipe.request_abort()
            self._final = (WORKER_TASK_FINISHED, None, self._tokens, self._first_token - self._started,
                           time.monotonic_ns() - self._first_token)
            return text[:min(matches)]
        if any(text.endswith(stop[:length]) for stop in self._stops for length in range(1, len(stop))):
            self._held = text
            return ""
        self._held = ""
        return text


def with_stop_texts(parent_pipe, options, request_id):
    """``parent_pipe``, in a StopTextPipe if the ``stop`` option has a text that is not empty."""
    stops = [stop for stop in (options or {}).get("stop", []) if stop]
    return StopTextPipe(parent_pipe, stops, options, request_id) if stops else parent_pipe


def start_run(model_name, final_prompt, images, prompt_cache_file, options, trace):
    """Send a chat or generate prompt to the worker and return the pipe of the run. With images, this
    waits for the vision encoder, and its failure raises like rknn_task_result."""
    manager = variables.worker_manager_rkllm
    if images:
        parent_pipe = rknn_task_result(model_name, lambda: manager.multimodal(
            model_name, final_prompt, images, prompt_cache_file, options, request_id=trace.id), trace)
    else:
        parent_pipe = manager.inference(model_name, final_prompt, prompt_cache_file, options, request_id=trace.id)
    return with_stop_texts(parent_pipe, options, trace.id)


def prompt_tokens_of(final_prompt, images):
    """The token count of a chat or generate prompt. None for a request with images, because its
    final_prompt is a text and not a list of tokens."""
    return None if images else len(final_prompt)


def prompt_counts(final_prompt, images, evaluated):
    """The metrics of the prompt of a chat or generate answer. ``evaluated`` is the token count of the
    runtime, without the tokens from the prompt cache, or None if it is not known. It is the only count of
    a request with images."""
    length = prompt_tokens_of(final_prompt, images)
    if length is None:
        return {"prompt_tokens": evaluated}
    if evaluated is None:
        return {"prompt_tokens": length}
    # RKLLM runtime 1.3.1 reports 0 if it evaluated one token
    return {"prompt_tokens": length, "cached_prompt_tokens": max(length - max(evaluated, 1), 0)}


def note_prefill_drop(parent_pipe, prompt_tokens):
    """For a client that left before the first answer token: ask _with_loaded_model to kill the worker
    of the request, if the prompt has at least ``prefill_drop_kill_min_tokens`` tokens (0 turns it
    off). With RKLLM runtime 1.3.1 on RK3588, rkllm_abort does not cut a prefill short, so the abort
    alone does not free the worker before the prefill ends. If ``prompt_tokens`` is None (not known),
    or outside _with_loaded_model, nothing is killed."""
    min_tokens = int(rkllama.config.get("model", "prefill_drop_kill_min_tokens"))
    record = _prefill_drop.get()
    if record is not None and min_tokens > 0 and prompt_tokens is not None and prompt_tokens >= min_tokens:
        record.update(worker=parent_pipe.worker, prompt_tokens=prompt_tokens, min_tokens=min_tokens)


def _kill_worker_after_prefill_drop(manager, model_name, trace, record):
    """Do the kill that note_prefill_drop asked for. The request must hold no busy mark, also not that
    of its pipe, because _stop_if_idle does not stop a busy model. ``expected`` protects a worker that
    was loaded after the drop."""
    killed = manager._stop_if_idle(model_name, reason=PREFILL_DROP_UNLOAD_REASON, expected=record["worker"], timeout=0)
    drop = (f"request {trace.id}: the client of model {model_name} left before the first token of a prompt of "
            f"{record['prompt_tokens']} tokens (prefill_drop_kill_min_tokens={record['min_tokens']})")
    if killed:
        logger.info(f"{drop}: killed its worker (unload reason: {PREFILL_DROP_UNLOAD_REASON})")
    else:
        logger.info(f"{drop}: its worker was not killed, because another request runs or waits on the model, "
                    f"or the model was unloaded or loaded again meanwhile")


def client_left_nonstream_error(parent_pipe, model_name, trace, tokens_read, started, prompt_tokens=None):
    """End a non-stream request whose client left: abort its run, set the outcome and close the pipe.
    Returns the error, and the caller raises it. ``started`` is a value of time.time()."""
    parent_pipe.request_abort()
    trace.set_outcome(CLIENT_GONE)
    trace.tokens = tokens_read
    logger.info(f"The client of model {model_name} disconnected {time.time() - started:.1f} s into a non-stream "
                f"request, after {tokens_read} answer tokens: request aborted")
    if tokens_read == 0:
        note_prefill_drop(parent_pipe, prompt_tokens)
    parent_pipe.close()
    return ApiError(CLIENT_GONE_STATUS, "The client disconnected before the answer was complete.")


def wait_for_first_message(parent_pipe, model_name, trace, prompt_tokens=None):
    """Wait for the first message of a streamed answer. The response has not started yet, so a timeout
    or a worker error can still answer its HTTP status (Ollama server/routes.go, streamResponse).
    Returns (first message, None), or (None, answer) if the client left. Raises the worker timeout
    error, or ApiError 500 for a worker error. In all cases but the first, the pipe is closed, and a
    run that has not ended is aborted."""
    timeout = int(rkllama.config.get("model", "max_seconds_waiting_worker_response"))
    started = time.monotonic()
    waited = wait_for_worker_message(parent_pipe, timeout)

    if waited == WAIT_CLIENT_GONE:
        parent_pipe.request_abort()
        trace.set_outcome(CLIENT_GONE)
        trace.tokens = 0
        logger.info(f"The client of model {model_name} disconnected {time.monotonic() - started:.1f} s into the wait "
                    f"for the first token: request aborted")
        note_prefill_drop(parent_pipe, prompt_tokens)
        parent_pipe.close()
        return None, (jsonify({"error": "The client disconnected before the first token."}), CLIENT_GONE_STATUS)
    if waited == WAIT_MESSAGE:
        first_message = EndpointHandler.receive_worker_message(parent_pipe)
        variables.worker_manager_rkllm.update_expiration_date_for_model(model_name)
        worker_error = worker_error_message(first_message)
        if worker_error is not None:
            trace.set_outcome(WORKER_DEAD if getattr(parent_pipe, "worker_gone", False) else ERROR)
            logger.error(f"Inference failed for model {model_name}: {worker_error}")
            parent_pipe.close()
            raise ApiError(500, worker_error)
        return first_message, None
    parent_pipe.request_abort()
    trace.set_outcome(TIMED_OUT)
    trace.tokens = 0
    logger.error(f"No response received by the Worker of the model {model_name} in {timeout} seconds.")
    parent_pipe.close()
    raise worker_timeout_error(model_name, timeout)


def embed_too_long_message(n_tokens, fit, context_length):
    return (f"The input has {n_tokens} tokens, more than the {fit} tokens that fit the model's context length "
            f"of {context_length} tokens (the runtime adds its prompt template). Shorten the input, or leave "
            f"truncate on to cut its end.")


def embed_no_room_message(context_length):
    return (f"The model's context length of {context_length} tokens has no room for the input, because the "
            f"prompt template of the runtime gets {EMBED_TEMPLATE_MARGIN} tokens. Load the model with a larger num_ctx.")


def fit_embed_input(text, tokenizer, context_length, truncate):
    """Fit one embedding input to the context length (Ollama docs/api.md, "Generate Embeddings",
    ``truncate``). Returns (text, None), or (None, error message) if the input is too long and
    ``truncate`` is false, or if not even one token fits (server/routes.go, EmbedHandler).

    A cut input is decoded to text again, so the runtime adds its prompt template as for an uncut
    input. Without a tokenizer or a context length, the text is returned with no check. If the
    runtime then rejects it, the worker reports an error."""
    if tokenizer is None or context_length is None or not isinstance(text, str):
        return text, None
    ids = tokenizer.encode(text, add_special_tokens=False)
    fit = context_length - EMBED_TEMPLATE_MARGIN
    if len(ids) <= max(fit, 0):
        return text, None
    if fit < 1:
        return None, embed_no_room_message(context_length)
    if not truncate:
        return None, embed_too_long_message(len(ids), fit, context_length)
    logger.info(f"Truncating an embedding input from {len(ids)} to {fit} tokens to fit the context length of {context_length}")
    return tokenizer.decode(ids[:fit]), None


def l2_norm(vector):
    """NaN or Inf if ``vector`` has such a value."""
    return sum(value * value for value in vector) ** 0.5


def scaled_to_unit(vector):
    """``vector`` with an L2 norm of 1. Zeros stay zeros (Ollama server/routes.go, normalize, has the same
    floor 1e-12)."""
    norm = max(l2_norm(vector), 1e-12)
    return [value / norm for value in vector]


def _tokenizer_file(source, name):
    """The path of a file of ``source``, a folder or a Hugging Face repository (downloaded if needed).
    None if the file is missing, or if it is not cached and the download failed. Some errors raise, for
    example the one of a gated repository."""
    return cached_file(source, name, _raise_exceptions_for_missing_entries=False)


def tokenizer_has_code(source):
    """Whether AutoTokenizer would look for a Python class in ``source``. As transformers 4.57.6,
    models/auto/tokenization_auto.py, AutoTokenizer.from_pretrained: ``auto_map`` of config.json counts
    only if tokenizer_config.json names no class."""
    for name in ("tokenizer_config.json", "config.json"):
        path = _tokenizer_file(source, name)
        config = {}
        if path is not None:
            try:
                with open(path, encoding="utf-8") as f:
                    config = json.load(f)
            except ValueError as e:
                raise ValueError(f"{path} is not valid JSON: {e}") from e
        auto_map = config.get("auto_map")
        # A list is the old form of the entry for AutoTokenizer
        if auto_map.get("AutoTokenizer") if isinstance(auto_map, dict) else auto_map:
            return True
        if config.get("tokenizer_class") is not None:
            return False
    return False


def load_tokenizer_as_data(model_name, source):
    """The tokenizer of ``source``, a folder or a Hugging Face repository. No Python code of ``source``
    runs."""
    if not tokenizer_has_code(source):
        return AutoTokenizer.from_pretrained(source, trust_remote_code=False)
    tokenizer_file = _tokenizer_file(source, "tokenizer.json")
    if tokenizer_file is None:
        # Not an error, because an embed request works without the tokenizer
        logger.warning(f"The tokenizer in {source} needs its own Python code, which rkllama does not run. Its "
                       f"tokenizer.json is missing or could not be downloaded")
        raise ApiError(500, f"The tokenizer of model '{model_name}' needs its own Python code, which rkllama does not "
                            f"run. Its tokenizer.json is missing or could not be downloaded. Put one into the "
                            f"tokenizer/ folder of the model, together with the other tokenizer files.")
    logger.warning(f"The tokenizer in {source} has its own Python code. rkllama does not run it and loads the "
                   f"tokenizer.json as data")
    # The argument wins over a tokenizer_file entry of tokenizer_config.json, which can be null or old
    return PreTrainedTokenizerFast.from_pretrained(source, trust_remote_code=False, tokenizer_file=tokenizer_file)


def save_model_config(model_name, source, folder):
    """Copy config.json of ``source`` into ``folder``, for derived_parser_name. A failure is only logged."""
    try:
        path = _tokenizer_file(source, "config.json")
        if path is None:
            logger.info(f"There is no config.json to save for model {model_name}: {source} has none, or its download failed")
        else:
            shutil.copyfile(path, os.path.join(folder, "config.json"))
    except Exception as e:
        logger.warning(f"The config.json of model {model_name} could not be saved: {e}")


def is_template_refusal(error):
    """Whether ``error`` comes from raise_exception in a chat template. It raises TemplateError itself
    (transformers 4.57.6, utils/chat_template_utils.py), and a broken template raises a subclass."""
    return f"{type(error).__module__}.{type(error).__name__}" == "jinja2.exceptions.TemplateError"


def refuses_system_role(render):
    """Whether the chat template refuses a system message in front of a user message. For any other
    error, the render of the real messages decides."""
    try:
        render([{"role": "system", "content": "System message"}, {"role": "user", "content": "User message"}])
    except Exception as e:
        return is_template_refusal(e)
    return False


def system_in_next_message(system, messages):
    """``messages`` with the system prompt in front of the text of the first one, as llama.cpp b12973,
    common/chat.cpp, system_message_not_supported. Without a message, the system prompt becomes a user
    message, but llama.cpp drops it."""
    if not messages:
        return [{"role": "user", "content": system or ""}]
    if not system:
        return messages
    return [{**messages[0], "content": f"{system}\n{messages[0].get('content') or ''}"}] + messages[1:]


def split_texts(messages):
    """``messages`` with one message for each text of a ``content`` that is a list of texts. The other
    fields, for example the tool calls, are only in the last one, but those of a tool message are in each
    one (Ollama openai/openai.go, FromChatRequest)."""
    split = []
    for message in messages:
        if isinstance(message.get("content"), list):
            *texts, last = message["content"]
            fields = message if message["role"].lower() == "tool" else {"role": message["role"]}
            split += [{**fields, "content": text} for text in texts]
            message = {**message, "content": last}
        split.append(message)
    return split


def place_marks(content, marks, has_renderer):
    """``content`` with the ``marks`` of its images.

    ``content`` is a text or a list of parts. A None in the list is the place of one of the last marks. Of the
    marks before them, the n-th is at the n-th [img] of the first part, and the others are in front of it (Ollama
    server/prompt.go, imageTaggedMessages). With a renderer, a space comes between those in front and the text,
    except before white space and U+FFFD (model/renderers/image_tags.go, renderContentWithImageTags)."""
    parts = list(content) if isinstance(content, list) else [content]
    first = parts[0] or ""
    own = len(marks) - parts.count(None)
    placed = min(own, first.count("[img]"))
    in_front = "".join(marks[placed:own])
    if has_renderer and in_front and first and first[0] not in GO_SPACE + "\ufffd":
        in_front += " "
    of_parts = iter(marks[own:])
    parts = [next(of_parts) if part is None else part for part in parts]
    start, *after_img = parts[0].split("[img]", placed)
    parts[0] = in_front + start + "".join(mark + text for mark, text in zip(marks, after_img))
    return parts if isinstance(content, list) else parts[0]


def images_in_prompt_order(prompt, images):
    """(``prompt`` with <image> in place of each mark, ``images`` in the order of the marks). This is not the
    order of the request if place_marks puts a later image in front of an [img], or if the template moves a
    message (Ollama v0.40.26, llm/llama_server.go, Completion). If a mark is missing or there twice, the number
    of <image> is not that of the images, and image_prompt_tokens refuses the prompt."""
    order = [int(number) for number in IMAGE_MARKS.findall(prompt)]
    found = sorted(order)
    if found == list(range(len(images))):
        images = [images[number] for number in order]
    else:
        missing = sorted(set(range(len(images))) - set(order))
        repeated = sorted({number for number, following in zip(found, found[1:]) if number == following})
        logger.warning(f"Images without a place in the final prompt: {missing}, images with more than one place: "
                       f"{repeated} (the first image is 0)")
        # No <image> of the client may take the place of a missing mark. The space keeps the texts beside a
        # removed text from becoming a new <image>
        prompt = prompt.replace("<image>", " ")
        if len(order) == len(images):
            prompt = IMAGE_MARKS.sub(" ", prompt, count=1)
    return IMAGE_MARKS.sub("<image>", prompt), images


def join_neighbours(messages):
    """``messages`` with the neighbours of one role as one message, except tool messages. No tool call gets
    lost: a message with tool calls takes no later message, and the fields of a later message stay. In
    Ollama, only the text of a later message stays (template/template.go, collate)."""
    joined = []
    for message in messages:
        if joined and message["role"] == joined[-1]["role"] != "tool" and not joined[-1].get("tool_calls"):
            before = joined.pop()
            message = {**before, **message, "content": f"{before['content']}\n\n{message['content']}"}
        joined.append(message)
    return joined


def render_chat(render, messages):
    """The prompt of the chat template. If the template refuses ``messages``, for example because the one of
    Gemma 3 wants user and assistant in turn, it gets them with join_neighbours."""
    try:
        return render(messages)
    except Exception as e:
        joined = join_neighbours(messages)
        if not is_template_refusal(e) or len(joined) == len(messages):
            raise
        logger.debug(IMAGE_MARKS.sub("<image>", f"The chat template refused the messages ({e}). Neighbour messages "
                                                "of one role are joined"))
    return render(joined)


def json_or_unchanged(model_name, text, format_spec):
    """Returns the JSON in the answer ``text`` if it fits ``format_spec``, else ``text``."""
    success, _, error, json_text = validate_format_response(text, format_spec)
    if not success:
        logger.debug(f"The answer of model {model_name} does not fit format: {error}")
        logger.info(f"The answer of model {model_name} does not fit format; sending it unchanged")
        return text
    if json_text != text:
        logger.info(f"Cut the answer of model {model_name} to its JSON ({len(json_text)} of {len(text)} characters)")
    return json_text


def load_and_begin_request_or_error(model_name, options=None, request_id=None):
    """WorkerManager.load_and_begin_request with two failures as ApiError: 503 for ModelSlotsBusy, 500 if
    the loader returned an error. An exception of the loader passes through. If it returns, the model
    is marked busy and the caller must call end_request. If it raises, the model is not marked busy."""
    try:
        error = variables.worker_manager_rkllm.load_and_begin_request(model_name, options, request_id=request_id)
    except ModelSlotsBusy as e:
        raise ApiError(503, str(e)) from e
    if error:
        raise ApiError(500, f"Failed to load model '{model_name}': {error}")
    return None


def _warn_other_num_ctx(num_ctx, loaded):
    if loaded is not None and num_ctx != loaded:
        logger.warning(f"Request asks for num_ctx={num_ctx}, but the model is loaded with {loaded}; "
                       f"using {loaded} (unload the model to load it with another context length)")


def _with_loaded_model(endpoint):
    """Load the model if needed, and keep it marked busy until the handler and ``convert`` are done. A
    failed load raises like load_and_begin_request_or_error. The busy mark also covers the time before
    the task is sent, for example the tokenization, so the load of another model cannot unload the
    model in that time. The request pipe holds a busy mark of its own, which covers a stream that
    outlives the handler.

    Also logs the start line of the request (RequestTrace, with ``endpoint`` as the label), and the end
    line when the load raises or when the handler returns or raises. For a streamed answer,
    traced_stream logs the end line.

    The wrapper takes four more keyword arguments from the route. The handler does not get them:
    - keep_alive: seconds for WorkerManager.set_keep_alive, or None
    - num_ctx: the num_ctx of the request itself, or None. The num_ctx of ``options`` can also come from
      the Modelfile or the configuration
    - api: errors.OLLAMA (default) or errors.OPENAI, for the start line
    - convert: converts the answer of the handler for /v1 or the legacy /api/embeddings. It runs
      before the end line, so that line shows a failed conversion as an error and includes its time.
      For a stream, it only wraps the generator

    The kill after a prefill drop (note_prefill_drop) comes last: after end_request, because
    _stop_if_idle does not stop a busy model, and after the end line, so the duration of the request
    does not include the kill."""
    def decorator(handle_request):
        @functools.wraps(handle_request)
        def wrapper(cls, model_name, *args, **kwargs):
            manager = variables.worker_manager_rkllm
            trace = RequestTrace(endpoint, model_name, kwargs.pop("api", OLLAMA))
            convert = kwargs.pop("convert", None)
            num_ctx = kwargs.pop("num_ctx", None)
            keep_alive = kwargs.pop("keep_alive", None)
            trace.start()
            try:
                load_and_begin_request_or_error(model_name, kwargs.get("options"), request_id=trace.id)
            except BaseException:
                trace.end(ERROR)
                raise
            trace.loaded = time.monotonic()
            prefill_drop = {}
            context = _prefill_drop.set(prefill_drop)
            try:
                try:
                    if keep_alive is not None:
                        manager.set_keep_alive(model_name, keep_alive)
                    if num_ctx is not None:
                        _warn_other_num_ctx(num_ctx, manager.loaded_context_length(model_name))
                    result = handle_request(cls, model_name, *args, _trace=trace, **kwargs)
                    if convert is not None:
                        try:
                            result = convert(result)
                        except BaseException:
                            # A plain assignment, because the handler can already have set an outcome
                            trace.outcome = ERROR
                            raise
                except BaseException:
                    trace.end(ERROR)
                    raise
                finally:
                    _prefill_drop.reset(context)
                    manager.end_request(model_name)
                if not trace.owned_by_stream:
                    trace.end()
                return result
            finally:
                if prefill_drop:
                    _kill_worker_after_prefill_drop(manager, model_name, trace, prefill_drop)
        return wrapper
    return decorator


class EndpointHandler:
    @staticmethod
    def prompt_context_error(prompt_tokens, options, loaded_context_length=None):
        """The error text if ``prompt_tokens``, the token count of the prompt, is above the context length,
        else None. RKLLM.run makes the same check for a prompt without images, but only when the task runs.

        rkllm_init fixes the context length when the model loads, so ``loaded_context_length`` wins
        over a larger or smaller num_ctx of ``options``. None means that the length is not known. Then
        the num_ctx of ``options`` counts, or its default."""
        max_context = loaded_context_length
        if max_context is None:
            try:
                max_context = context_length_from_options(options)
            except (TypeError, ValueError):
                return None
        if prompt_tokens <= max_context:
            return None
        return prompt_too_long_message(prompt_tokens, max_context)

    @staticmethod
    def limit_to_free_context(options, prompt_tokens, loaded_context_length=None):
        """``options`` with a max_new_tokens that is at most the context length minus the tokens of the
        prompt. A negative value means no limit and gives the same value (Ollama llm/llama_server.go,
        noShiftNumPredict). 0 does the same, because the runtime has no limit of 0: for 0 or less it
        uses the limit of the model load (rkllm.h, RKLLMInferParam). For this reason, the result is at
        least 1, also for a prompt that fills the context.

        For ``prompt_tokens`` and ``loaded_context_length`` see prompt_context_error."""
        options = dict(options or {})
        context_length = loaded_context_length if loaded_context_length is not None else context_length_from_options(options)
        free = max(context_length - prompt_tokens, 1)
        limit = int(options.get("max_new_tokens", rkllama.config.get("model", "default_max_new_tokens")))
        options["max_new_tokens"] = min(limit, free) if limit > 0 else free
        return options

    @staticmethod
    def receive_worker_message(parent_pipe):
        """The next message of the worker. If the worker died or closed the pipe without a final
        message, returns an error report (worker_error_message) and does not raise."""
        try:
            return parent_pipe.recv()
        except (EOFError, OSError):
            return (WORKER_TASK_ERROR, WORKER_CLOSED_MESSAGE)
    
    
    @staticmethod
    def renderer(model_name):
        """The function of RENDERERS for the model, or None."""
        return RENDERERS.get(renderer_name(
            model_name, lambda: EndpointHandler.get_tokenizer(model_name).chat_template))

    @staticmethod
    def chat_template_prompt(model_name, messages, system, tools, enable_thinking):
        """The prompt of the chat template. Raises ApiError 500 with the text of the template if it refuses the
        messages or the level."""
        tokenizer = EndpointHandler.get_tokenizer(model_name)
        # `enable_thinking` can be a level. The template of Qwen3.5-2B tests `enable_thinking is true`, which is
        # false for a string, so a level goes in a second variable (Ollama llm/llama_server.go,
        # llamaServerChatTemplateKwargs)
        level = {"reasoning_effort": enable_thinking} if isinstance(enable_thinking, str) else {}
        render = functools.partial(tokenizer.apply_chat_template, tools=tools, tokenize=False,
                                   add_generation_prompt=True, enable_thinking=bool(enable_thinking), **level)

        prompt_messages = split_texts(messages)
        # The route takes the system messages out of the list. If `system` is empty too, the chat has only
        # an empty system message
        if system or not messages:
            system_message = {"role": "system", "content": system or ""}
            if refuses_system_role(render):
                logger.debug(f"The chat template of model {model_name} refuses a chat with a system message. The system "
                             f"prompt goes in front of the next message")
                prompt_messages = system_in_next_message(system, prompt_messages)
            else:
                prompt_messages = [system_message] + prompt_messages

        # A client sends the reasoning of an earlier answer back as thinking (Ollama api/types.go,
        # Message). The chat template of Qwen3.5 reads it as reasoning_content (chat_template.jinja)
        prompt_messages = [{**message, "reasoning_content": message["thinking"]}
                           if message.get("role") == "assistant" and message.get("thinking")
                           and not message.get("reasoning_content") else message
                           for message in prompt_messages]

        try:
            return render_chat(render, prompt_messages)
        except Exception as e:
            if not is_template_refusal(e):
                raise
            message = IMAGE_MARKS.sub("<image>", f"The chat template of model '{model_name}' refused the request: {e}")
            logger.error(message)
            raise ApiError(500, message) from e

    @staticmethod
    def prepare_prompt(model_name, messages, system="", tools=None, enable_thinking=False, images= None, chat=None):
        """Returns (token ids, name of the prompt cache file, rendered text). The token ids are None with
        images, and the rendered text still has the marks for images_in_prompt_order. For ``chat`` see
        ChatEndpointHandler.handle_request. Raises ApiError 400 for a tool or a message that the renderer cannot
        write, and ApiError 500 as chat_template_prompt."""

        tokenizer = EndpointHandler.get_tokenizer(model_name)
        ordered = [{"role": "system", "content": system or ""}] + messages if system or not messages else messages
        renderer = EndpointHandler.renderer(model_name)
        if renderer is None:
            final_prompt = EndpointHandler.chat_template_prompt(model_name, messages, system, tools, enable_thinking)
        else:
            if chat is not None:
                # ``messages`` has the image marks and the format instruction
                others = iter(messages)
                ordered = [message if message["role"] == "system" else next(others) for message in chat]
            try:
                final_prompt = renderer(split_texts(ordered), tools, bool(enable_thinking))
            except ChatTypeError as e:
                logger.error(f"Rejected request for model {model_name}: {clean(e)}")
                raise ApiError(400, str(e), type="invalid_request_error", param=e.param) from e
        logger.debug(IMAGE_MARKS.sub("<image>", f"Chat Template generated:\n{final_prompt}"))

        tokenized = None if images else tokenizer(
            final_prompt,
            add_special_tokens=False,
        )["input_ids"]

        # Not from the messages of the prompt: the split changes their number, and the system prompt can be in an assistant
        # message, whose text the name does not cover
        prompt_cache_file = EndpointHandler.build_prompt_chat_session_file_id(ordered)
        logger.debug(f"Prompt Cache File expected for the model {model_name} in this session:\n{prompt_cache_file}")

        return tokenized, prompt_cache_file, final_prompt
    
    @staticmethod
    def raw_prompt_tokens(model_name, prompt):
        """The tokens of a prompt that gets no chat template. With RKLLM runtime 1.3.1 on RK3588, the
        runtime adds no BOS token to token input, so the tokenizer adds it. If the text of the client
        already starts with BOS tokens, only one stays."""
        tokenizer = EndpointHandler.get_tokenizer(model_name)
        tokens = tokenizer(prompt, add_special_tokens=True)["input_ids"]
        bos = tokenizer.bos_token_id
        while tokens[:2] == [bos, bos]:
            tokens = tokens[1:]
        return tokens

    @staticmethod
    def image_prompt_tokens(model_name, prompt, images, options, param):
        """The token count of a prompt text with images. RKLLM runtime 1.3.1 replaces each <image> with
        IMG_START, the N_IMAGE_TOKENS tokens of the image and IMG_END. Raises like vision_encoder_settings,
        and ApiError 400 if the prompt does not have one <image> for each image, because the runtime
        refuses such a prompt."""
        n_image_tokens = vision_encoder_settings(model_name)[-1]
        marks = prompt.count("<image>")
        if marks != len(images):
            message = (f'The final prompt has the text "<image>" {marks} time(s) for {len(images)} image(s), but the '
                       f"RKLLM runtime needs it exactly once for each image. rkllama adds it to the message "
                       f"that has the image, but not to a raw prompt. The chat template can leave out a text with an image")
            logger.error(f"Rejected request for model {model_name}: {message}")
            raise ApiError(400, message, type="invalid_request_error", param=param)
        options = options or {}
        text = prompt.replace("<image>", options.get("img_start", "") + options.get("img_end", ""))
        tokenizer = EndpointHandler.get_tokenizer(model_name)
        return len(tokenizer(text, add_special_tokens=False)["input_ids"]) + marks * n_image_tokens

    @staticmethod
    def get_tokenizer(model_name):
        try:
            return variables.worker_manager_rkllm.tokenizer(
                model_name, lambda: EndpointHandler.load_tokenizer(model_name))
        except ApiError:
            raise
        except Exception as e:
            # Not an error, because an embed request works without the tokenizer
            logger.warning(f"Failed to load the tokenizer of model {model_name}", exc_info=True)
            raise ApiError(500, f"Failed to load the tokenizer of model '{model_name}'. Check its tokenizer/ folder and "
                                f"HUGGINGFACE_PATH in its Modelfile; details are in the rkllama server log") from e

    @staticmethod
    def chat_template(model_name, tools):
        """The template that prepare_prompt renders with these tools."""
        return EndpointHandler.get_tokenizer(model_name).get_chat_template(tools=tools)

    @staticmethod
    def load_tokenizer(model_name):
        local_tokenizer_path = os.path.join(rkllama.config.get_path("models"),model_name, "tokenizer")
        
        if not os.path.isdir(local_tokenizer_path):
            logger.debug("Local Tokenizer doesn't exists!")

            model_in_hf = get_property_modelfile(model_name, "HUGGINGFACE_PATH", rkllama.config.get_path("models"))
            logger.info(f"Download the tokenizer only one time from Hugging face repo: {model_in_hf}")
            
            tokenizer = load_tokenizer_as_data(model_name, model_in_hf)

            # A tokenizer/ folder counts as complete, so it gets its name after the save. The temporary folder
            # has mode 0700, but a subfolder of it has the mode of the umask
            try:
                with tempfile.TemporaryDirectory(prefix="tokenizer.", dir=os.path.dirname(local_tokenizer_path)) as folder:
                    complete = os.path.join(folder, "tokenizer")
                    tokenizer.save_pretrained(complete)
                    save_model_config(model_name, model_in_hf, complete)
                    # A pull can replace the Modelfile while the tokenizer downloads
                    models = rkllama.config.get_path("models")
                    if get_property_modelfile(model_name, "HUGGINGFACE_PATH", models) == model_in_hf:
                        os.rename(complete, local_tokenizer_path)
                    else:
                        logger.info(f"The Modelfile of {model_name} names another tokenizer repository now: the "
                                    f"tokenizer of {model_in_hf} is not saved")
            except Exception as e:
                logger.warning(f"The tokenizer of model {model_name} could not be saved: {e}")

        else:     
            logger.debug("Local Tokenizer found! Using it...")
            tokenizer = load_tokenizer_as_data(model_name, local_tokenizer_path)

        log_parser_selection(model_name)
        log_renderer_selection(model_name, lambda: tokenizer.chat_template)
        return tokenizer


    @staticmethod
    def calculate_durations(trace):
        """Durations in nanoseconds. Both start before the load of the model (Ollama server/routes.go,
        GenerateHandler, checkpointStart)."""
        return {
            "total": int((time.monotonic() - trace.started) * 1_000_000_000),
            "load": int((trace.loaded - trace.started) * 1_000_000_000)
        }


    @staticmethod
    def build_prompt_chat_session_file_id(messages, hash_len=50):
        """The name of the prompt cache file for this turn of a chat: a hash of the system and user
        messages among the first two, and the message count. RKLLM.run reads the count from the last
        three characters. Chats with the same start and the same message count get the same name."""

        if not messages:
            raise ValueError("messages list cannot be empty")

        parts = []
        for msg in messages[:2]:
            role = msg.get("role", "")
            if role.lower() in ("system", "user"):
                content = msg.get("content", "")
                parts.append(f"{role}:{content}")

        # IMAGE_MARK is different after each server start
        base_string = IMAGE_MARKS.sub("<image>", "|".join(parts))

        digest = hashlib.sha256(base_string.encode("utf-8")).digest()

        short_hash = base64.urlsafe_b64encode(digest).decode("utf-8").rstrip("=")

        short_hash = short_hash[:hash_len]

        message_count = f"{len(messages):03d}"

        return f"{short_hash}_{message_count}"
    

def _utc_now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def parse_piece(answer_parser, piece, parent_pipe, model_name, trace):
    """(content, thinking, calls) of the next piece of the answer. The calls have an ``id``. For a call that
    cannot be parsed, aborts the run and raises ApiError 500 (Ollama server/routes.go, ChatHandler,
    parserErr)."""
    try:
        content, thinking, calls = answer_parser.add(piece)
    except ParserError as e:
        parent_pipe.request_abort()
        parent_pipe.close()
        trace.set_outcome(ERROR)
        logger.error(f"request {trace.id}: a tool call of model {model_name} cannot be parsed: {e}")
        raise ApiError(500, str(e)) from e
    for call in calls:
        call["id"] = f"call_{os.urandom(4).hex()}"
    return content, thinking, calls


def log_unsent(answer_parser, model_name, trace):
    unsent = answer_parser.unsent() if answer_parser is not None else ""
    if unsent:
        logger.info(f"request {trace.id}: the answer of model {model_name} ends with {unsent}, which is not sent")


def error_line(error, status_open):
    """The error line that ends a stream. If ``status_open``, raises ``error``, because the client can still
    get its HTTP status and its headers (Ollama server/routes.go, streamResponse)."""
    if status_open:
        raise error
    return f"{json.dumps({'error': error.message})}\n"


def started(stream):
    """``stream`` after its first line. An error that the stream raises before that line raises here."""
    first = next(stream)

    def lines():
        try:
            yield first
            yield from stream
        finally:
            stream.close()
    return lines()


class ChatEndpointHandler(EndpointHandler):
    @staticmethod
    def format_streaming_chunk(model_name, token, is_final=False, metrics=None, tool_calls=None, thinking=None):
        """One line of a streamed answer. The final chunk ignores ``token``. ``thinking`` is left out if it
        is empty (Ollama api/types.go, Message.Thinking, omitempty)."""
        chunk = {
            "model": model_name,
            "created_at": _utc_now(),
            "message": {
                "role": "assistant",
                "content": token if not is_final else ""
            },
            "done": is_final
        }

        if thinking:
            chunk["message"]["thinking"] = thinking

        if tool_calls:
            chunk["message"]["tool_calls"] = tool_calls

        if is_final:
            # Also after a tool call (Ollama server/routes.go, ChatHandler). Only /v1 turns stop into
            # tool_calls (_finish_reason_after_tool_call)
            chunk["done_reason"] = (metrics or {}).get("done_reason", "stop")
            if metrics:
                chunk.update({
                    "total_duration": metrics.get("total", 0)  if metrics.get("total", 0) is not None else 0,
                    "load_duration": metrics.get("load", 0)  if metrics.get("load", 0) is not None else 0,
                    "prompt_eval_count": metrics.get("prompt_tokens", 0) if metrics.get("prompt_tokens", 0) is not None else 0,
                    **({"prompt_eval_cached_count": metrics["cached_prompt_tokens"]} if "cached_prompt_tokens" in metrics else {}),
                    "prompt_eval_duration": metrics.get("prompt_eval", 0) if metrics.get("prompt_eval", 0) is not None else 0,
                    "eval_count": metrics.get("token_count", 0) if metrics.get("token_count", 0) is not None else 0,
                    "eval_duration": metrics.get("eval", 0) if metrics.get("eval", 0) is not None else 0
                })
                
        return chunk
    
    @staticmethod
    def format_complete_response(model_name, complete_text, metrics, tool_calls=None, thinking=None):
        """``thinking`` is left out if it is empty (Ollama api/types.go, Message.Thinking, omitempty)."""
        response = {
            "model": model_name,
            "created_at": _utc_now(),
            "message": {
                "role": "assistant",
                "content": complete_text
            },
            "done_reason": metrics.get("done_reason", "stop"),
            "done": True,
            "total_duration": metrics.get("total", 0)  if metrics.get("total", 0) is not None else 0,
            "load_duration": metrics.get("load", 0)  if metrics.get("load", 0) is not None else 0,
            "prompt_eval_count": metrics.get("prompt_tokens", 0) if metrics.get("prompt_tokens", 0) is not None else 0,
            **({"prompt_eval_cached_count": metrics["cached_prompt_tokens"]} if "cached_prompt_tokens" in metrics else {}),
            "prompt_eval_duration": metrics.get("prompt_eval", 0) if metrics.get("prompt_eval", 0) is not None else 0,
            "eval_count": metrics.get("token_count", 0) if metrics.get("token_count", 0) is not None else 0,
            "eval_duration": metrics.get("eval", 0) if metrics.get("eval", 0) is not None else 0
        }

        if thinking:
            response["message"]["thinking"] = thinking

        if tool_calls:
            response["message"]["tool_calls"] = tool_calls
        
        return response
        
    @classmethod
    @_with_loaded_model("chat")
    def handle_request(cls, model_name, messages, system="", stream=True, format_spec=None, options=None, tools=None, enable_thinking=False, images=None, chat=None, _trace=None):
        """If ``messages`` is None, only load the model (Ollama server/routes.go, ChatHandler). An
        empty list is a normal request: the route takes the system messages out of the list, so a
        request with only system messages gives one.

        ``chat`` is for a model with a renderer: ``messages`` and the system messages that ``system`` joins, each
        one at its place."""
        trace = _trace if _trace is not None else NULL_TRACE

        if messages is None:
            trace.tokens = 0
            trace.set_outcome(FINISHED)
            return jsonify(ollama_empty_answer(model_name, "load", is_chat=True)), 200

        if images:
            has_renderer = cls.renderer(model_name) is not None
            marks, marked = iter([IMAGE_MARK % number for number in range(len(images))]), []
            for message in messages:
                if message.get("images"):
                    own = [next(marks) for _ in message["images"]]
                    message = {**message, "content": place_marks(message["content"], own, has_renderer)}
                marked.append(message)
            messages = marked
        if format_spec:
            format_instruction = create_format_instruction(format_spec)
            if format_instruction:
                for i in range(len(messages) - 1, -1, -1):
                    if messages[i]["role"] == "user":
                        if isinstance(messages[i]["content"], list):
                            messages[i]["content"][-1] += format_instruction
                        else:
                            messages[i]["content"] += format_instruction
                        break
        
        
        final_prompt, prompt_cache_file, prompt_text = cls.prepare_prompt(model_name, messages, system, tools, enable_thinking, images, chat)
        last_role = (chat or messages or [{}])[-1].get("role") or ""
        if last_role.lower() == "assistant" and cls.renderer(model_name):
            # The prompt continues this message and opens no thinking. The answer can be the rest of a JSON
            # document, so it is not cut to the JSON in it
            enable_thinking, format_spec = False, None
        if images:
            prompt_text, images = images_in_prompt_order(prompt_text, images)
            # The runtime gets a prompt with images as text
            final_prompt = prompt_text
            prompt_tokens = cls.image_prompt_tokens(model_name, prompt_text, images, options, "messages")
        else:
            prompt_tokens = len(final_prompt)

        # Before the response starts, so the client gets an HTTP 400. For an error line in a
        # started stream, Open WebUI 0.13.3 shows an empty answer
        loaded_context_length = variables.worker_manager_rkllm.loaded_context_length(model_name)
        context_error = cls.prompt_context_error(prompt_tokens, options, loaded_context_length)
        if context_error:
            logger.error(f"Rejected request for model {model_name}: {context_error}")
            raise ApiError(400, context_error, type="invalid_request_error", param="messages")

        options = cls.limit_to_free_context(options, prompt_tokens, loaded_context_length)
        
        if stream:
            ollama_chunk = cls.handle_streaming(model_name, final_prompt, 
                                      tools, enable_thinking, images, prompt_cache_file, options, trace, prompt_text=prompt_text)
            return ollama_chunk
        else:
            ollama_response, code =  cls.handle_complete(model_name, final_prompt, 
                                     format_spec, tools, enable_thinking,images, prompt_cache_file, options, trace, prompt_text=prompt_text)

            return ollama_response, code

            
    @classmethod
    def answer_parser(cls, model_name, tools, enable_thinking, prompt_text):
        """The parser of the model, or GenericParser. ``prompt_text`` is the rendered prompt. For
        GenericParser with thinking on, its end decides whether the answer starts as thinking
        (new_thinking_parser)."""
        parser = new_answer_parser(model_name, tools, enable_thinking)
        if parser is None:
            template = cls.chat_template(model_name, tools) if tools else ""
            parser = GenericParser(tools, template, new_thinking_parser(enable_thinking, prompt_text))
        return parser

    @classmethod
    def handle_streaming(cls, model_name, final_prompt, tools, enable_thinking, images=None, prompt_cache_file = None, options = None, _trace=None, *, prompt_text):
        """Returns the streamed Response, or a (response, status) tuple if the client left before the
        first message of the worker. Raises the worker timeout error if that message does not come in
        time. A worker error or a tool call that cannot be parsed raises ApiError before the first line.

        ``final_prompt`` holds the tokens of ``prompt_text``, or the same text for a request with images.
        For ``prompt_text`` see answer_parser."""
        trace = _trace if _trace is not None else NULL_TRACE
        answer_parser = cls.answer_parser(model_name, tools, enable_thinking, prompt_text)

        parent_pipe = start_run(model_name, final_prompt, images, prompt_cache_file, options, trace)
        
        timeout = int(rkllama.config.get("model", "max_seconds_waiting_worker_response"))

        first_message, early_response = wait_for_first_message(parent_pipe, model_name, trace, prompt_tokens_of(final_prompt, images))
        if early_response is not None:
            return early_response


        def generate():
            
            count = 0
            pending = [first_message]
            final_sent = False
            prompt_token_count = 0 
            token_count = 0
            prompt_eval = None
            eval = None
            
            thread_finished = False

            status_open = True

            while not thread_finished or not final_sent:
                if pending:
                    token = pending.pop()
                elif parent_pipe.poll(timeout):
                    token = EndpointHandler.receive_worker_message(parent_pipe)

                    variables.worker_manager_rkllm.update_expiration_date_for_model(model_name)

                else:
                    parent_pipe.request_abort()
                    trace.set_outcome(TIMED_OUT)
                    logger.error(f"No response received by the Worker of the model {model_name} in {timeout} seconds.")
                    parent_pipe.close()
                    # After the first line, the status 200 can no longer change, so the stream ends with an error line and no
                    # final chunk (Ollama docs/api/errors.mdx, "Errors that occur while streaming")
                    yield error_line(worker_timeout_error(model_name, timeout), status_open)
                    return

                worker_error = worker_error_message(token)
                if worker_error is not None:
                    trace.set_outcome(WORKER_DEAD if getattr(parent_pipe, "worker_gone", False) else ERROR)
                    logger.error(f"Inference failed for model {model_name}: {worker_error}")
                    parent_pipe.close()
                    yield error_line(ApiError(500, worker_error), status_open)
                    return

                if isinstance(token, tuple):      
                    thread_finished = True
                    _, prompt_token_count, token_count, prompt_eval, eval = token
                    trace.set_stats(prompt_token_count, token_count, prompt_eval, eval)
                    outcome = outcome_of_final_stats(options, prompt_token_count, token_count, prompt_eval, eval)
                    trace.set_outcome(outcome)

                    parent_pipe.close()
            
                if not thread_finished:
                    count += 1
                    trace.tokens = count

                    try:
                        text, thinking_text, calls = parse_piece(answer_parser, token, parent_pipe, model_name, trace)
                    except ApiError as e:
                        yield error_line(e, status_open)
                        return
                    if text or thinking_text or calls:
                        status_open = False
                        # A parser of a model name finds calls also without tools in the request (Ollama
                        # server/routes.go, ChatHandler)
                        chunk = cls.format_streaming_chunk(model_name, text, tool_calls=calls, thinking=thinking_text)
                        yield f"{json.dumps(chunk)}\n"

                if thread_finished and not final_sent:
                    final_sent = True

                    rest = answer_parser.finish()
                    log_unsent(answer_parser, model_name, trace)
                    if rest:
                        yield f"{json.dumps(cls.format_streaming_chunk(model_name, rest))}\n"

                    metrics = cls.calculate_durations(trace)
                    metrics.update(prompt_counts(final_prompt, images, prompt_token_count))
                    metrics["token_count"] = token_count
                    metrics["prompt_eval"] = prompt_eval 
                    metrics["eval"] = eval
                    metrics["done_reason"] = done_reason_of(outcome)
                    
                    final_chunk = cls.format_streaming_chunk(model_name=model_name, token="", is_final=True, metrics=metrics)
                    yield f"{json.dumps(final_chunk)}\n"
                    
        stream = started(abort_on_close(generate(), parent_pipe, model_name, trace))
        trace.owned_by_stream = True
        return Response(traced_stream(trace, guarded_stream(stream, model_name, trace)), content_type='application/x-ndjson')
    

    @classmethod
    def handle_complete(cls, model_name, final_prompt, format_spec, tools, enable_thinking, images=None, prompt_cache_file = None, options = None, _trace=None, *, prompt_text):
        """Returns (response, 200) for a complete answer. A worker error, a worker timeout and a client
        that left raise ApiError, and the text so far is dropped. ``final_prompt`` and ``prompt_text``:
        see handle_streaming."""
        trace = _trace if _trace is not None else NULL_TRACE
        
        start_time = time.time()
        thread_finished = False
        prompt_token_count = 0 
        token_count = 0
        prompt_eval = None 
        eval = None
        
        count = 0
        complete_text = ""
        thinking_text = ""
        answer_parser = cls.answer_parser(model_name, tools, enable_thinking, prompt_text)
        parsed_calls = []
    
        parent_pipe = start_run(model_name, final_prompt, images, prompt_cache_file, options, trace)

        timeout = int(rkllama.config.get("model", "max_seconds_waiting_worker_response"))

        while not thread_finished:
            waited = wait_for_worker_message(parent_pipe, timeout, check_ready=True)
            if waited == WAIT_CLIENT_GONE:
                raise client_left_nonstream_error(parent_pipe, model_name, trace, count, start_time,
                                                  prompt_tokens_of(final_prompt, images))
            if waited == WAIT_MESSAGE:
                token = EndpointHandler.receive_worker_message(parent_pipe)
            else:
                parent_pipe.request_abort()
                trace.set_outcome(TIMED_OUT)
                trace.tokens = count  # If no token came, the end line shows 0 and not "-" (not known)
                logger.error(f"No response received by the Worker of the model {model_name} in {timeout} seconds.")
                parent_pipe.close()
                raise worker_timeout_error(model_name, timeout)
 
            worker_error = worker_error_message(token)
            if worker_error is not None:
                trace.set_outcome(WORKER_DEAD if getattr(parent_pipe, "worker_gone", False) else ERROR)
                logger.error(f"Inference failed for model {model_name}: {worker_error}")
                parent_pipe.close()
                raise ApiError(500, worker_error)

            if isinstance(token, tuple):    
                thread_finished = True
                _, prompt_token_count, token_count, prompt_eval, eval = token
                trace.set_stats(prompt_token_count, token_count, prompt_eval, eval)
                outcome = outcome_of_final_stats(options, prompt_token_count, token_count, prompt_eval, eval)
                trace.set_outcome(outcome)

                parent_pipe.close()

                continue
            
            count += 1
            trace.tokens = count

            text, thinking_piece, calls = parse_piece(answer_parser, token, parent_pipe, model_name, trace)
            complete_text += text
            thinking_text += thinking_piece
            parsed_calls += calls

        complete_text += answer_parser.finish()
        log_unsent(answer_parser, model_name, trace)
        metrics = cls.calculate_durations(trace)
        metrics.update(prompt_counts(final_prompt, images, prompt_token_count))
        metrics["token_count"] = token_count
        metrics["prompt_eval"] = prompt_eval 
        metrics["eval"] = eval
        metrics["done_reason"] = done_reason_of(outcome)
        
        # Without tools in the request, the calls of a parser of a model name are removed from the content and
        # not reported (Ollama server/routes.go, writeChatResponse)
        tool_calls = parsed_calls if tools else None
        if format_spec and not tool_calls:
            complete_text = json_or_unchanged(model_name, complete_text, format_spec)

        response = cls.format_complete_response(model_name, complete_text, metrics, tool_calls, thinking=thinking_text)
        return jsonify(response), 200


class GenerateEndpointHandler(EndpointHandler):
    @staticmethod
    def format_streaming_chunk(model_name, token, is_final=False, metrics=None, thinking=None):
        """``thinking`` is left out if it is empty (Ollama api/types.go, GenerateResponse.Thinking,
        omitempty)."""
        chunk = {
            "model": model_name,
            "created_at": _utc_now(),
            "response": token if not is_final else "",
            "done": is_final
        }

        if thinking:
            chunk["thinking"] = thinking

        if is_final:
            chunk["done_reason"] = (metrics or {}).get("done_reason", "stop")
            if metrics:
                chunk.update({
                    "total_duration": metrics.get("total", 0)  if metrics.get("total", 0) is not None else 0,
                    "load_duration": metrics.get("load", 0)  if metrics.get("load", 0) is not None else 0,
                    "prompt_eval_count": metrics.get("prompt_tokens", 0) if metrics.get("prompt_tokens", 0) is not None else 0,
                    **({"prompt_eval_cached_count": metrics["cached_prompt_tokens"]} if "cached_prompt_tokens" in metrics else {}),
                    "prompt_eval_duration": metrics.get("prompt_eval", 0) if metrics.get("prompt_eval", 0) is not None else 0,
                    "eval_count": metrics.get("token_count", 0) if metrics.get("token_count", 0) is not None else 0,
                    "eval_duration": metrics.get("eval", 0) if metrics.get("eval", 0) is not None else 0
                })

        return chunk
    
    @staticmethod
    def format_complete_response(model_name, complete_text, metrics, thinking=None):
        """``thinking`` is left out if it is empty (Ollama api/types.go, GenerateResponse.Thinking,
        omitempty)."""
        response = {
            "model": model_name,
            "created_at": _utc_now(),
            "response": complete_text,
            **({"thinking": thinking} if thinking else {}),
            "done_reason": metrics.get("done_reason", "stop"),
            "done": True,
            "total_duration": metrics.get("total", 0)  if metrics.get("total", 0) is not None else 0,
            "load_duration": metrics.get("load", 0)  if metrics.get("load", 0) is not None else 0,
            "prompt_eval_count": metrics.get("prompt_tokens", 0) if metrics.get("prompt_tokens", 0) is not None else 0,
            **({"prompt_eval_cached_count": metrics["cached_prompt_tokens"]} if "cached_prompt_tokens" in metrics else {}),
            "prompt_eval_duration": metrics.get("prompt_eval", 0) if metrics.get("prompt_eval", 0) is not None else 0,
            "eval_count": metrics.get("token_count", 0) if metrics.get("token_count", 0) is not None else 0,
            "eval_duration": metrics.get("eval", 0) if metrics.get("eval", 0) is not None else 0,
            "context": []
        }
        
        return response
    
    @classmethod
    @_with_loaded_model("generate")
    def handle_request(cls, model_name, prompt, system="", stream=True, format_spec=None, options=None,enable_thinking=False, images=None, raw=False, _trace=None):
        """If ``prompt`` is empty or None, only load the model (Ollama server/routes.go,
        GenerateHandler). With ``raw``, the prompt gets no chat template (Ollama docs/api.md, "Request
        (Raw Mode)") and no format instruction."""
        trace = _trace if _trace is not None else NULL_TRACE

        if not prompt:
            trace.tokens = 0
            trace.set_outcome(FINISHED)
            return jsonify(ollama_empty_answer(model_name, "load")), 200

        content = prompt
        if images and not raw:
            content = place_marks(prompt, [IMAGE_MARK % number for number in range(len(images))],
                                  cls.renderer(model_name) is not None)
        messages = [{"role": "user", "content": content}]

        if DEBUG_MODE:
            logger.debug(f"GenerateEndpointHandler: processing request for {model_name}")
            logger.debug(f"Format spec: {format_spec}")

        if format_spec and not raw:
            format_instruction = create_format_instruction(format_spec)
            if format_instruction and messages:
                if DEBUG_MODE:
                    logger.debug(f"Adding format instruction to prompt: {format_instruction}")
                messages[0]["content"] += format_instruction

        
        if raw:
            final_prompt, prompt_text = None if images else cls.raw_prompt_tokens(model_name, prompt), prompt
        else:
            final_prompt, _, prompt_text = cls.prepare_prompt(model_name=model_name, messages=messages, system=system,enable_thinking=enable_thinking, images=images)
            if images:
                prompt_text, images = images_in_prompt_order(prompt_text, images)
        if images:
            # The runtime gets a prompt with images as text
            final_prompt = prompt_text
            prompt_tokens = cls.image_prompt_tokens(model_name, prompt_text, images, options, "prompt")
        else:
            prompt_tokens = len(final_prompt)

        # Before the response starts, so the client gets an HTTP 400
        loaded_context_length = variables.worker_manager_rkllm.loaded_context_length(model_name)
        context_error = cls.prompt_context_error(prompt_tokens, options, loaded_context_length)
        if context_error:
            logger.error(f"Rejected request for model {model_name}: {context_error}")
            raise ApiError(400, context_error, type="invalid_request_error", param="prompt")

        options = cls.limit_to_free_context(options, prompt_tokens, loaded_context_length)
            
        # No prompt cache file (None), because a generate request is not a turn of a chat
        if stream:
            ollama_chunk = cls.handle_streaming(model_name, final_prompt, 
                                       enable_thinking, images, None, options, trace, prompt_text=prompt_text, raw=raw)
            return ollama_chunk
        else:
            ollama_response, code =  cls.handle_complete(model_name, final_prompt, 
                                      format_spec, enable_thinking, images, None, options, trace, prompt_text=prompt_text, raw=raw)

            return ollama_response, code
        
    
    @classmethod
    def handle_streaming(cls, model_name, final_prompt, enable_thinking, images=None, prompt_cache_file = None, options = None, _trace=None, *, prompt_text, raw=False):
        """Returns the streamed Response, or a (response, status) tuple if the client left before the
        first message of the worker. Raises the worker timeout error if that message does not come in
        time, and ApiError 500 if it is a worker error. For a model with an answer parser (parsers.py),
        each error before the first line raises, also a tool call that cannot be parsed.

        ``prompt_text`` is the rendered prompt or the raw prompt. ``final_prompt`` holds its tokens, or
        the same text for a request with images. With thinking on and without an answer parser, the
        end of ``prompt_text`` decides whether the answer starts as thinking (new_thinking_parser)."""
        trace = _trace if _trace is not None else NULL_TRACE
        answer_parser = None if raw else new_answer_parser(model_name, None, enable_thinking)

        parent_pipe = start_run(model_name, final_prompt, images, prompt_cache_file, options, trace)
        
        timeout = int(rkllama.config.get("model", "max_seconds_waiting_worker_response"))

        first_message, early_response = wait_for_first_message(parent_pipe, model_name, trace, prompt_tokens_of(final_prompt, images))
        if early_response is not None:
            return early_response


        def generate():
            
            count = 0
            pending = [first_message]
            final_sent = False
            prompt_token_count = 0
            token_count = 0
            prompt_eval = None 
            eval = None

            thread_finished = False

            # Only the stream of a model with a parser runs to its first line before the response starts
            status_open = answer_parser is not None
            think_parser = new_thinking_parser(enable_thinking, prompt_text)
  
            while not thread_finished or not final_sent:
                if pending:
                    token = pending.pop()
                elif parent_pipe.poll(timeout):
                    token = EndpointHandler.receive_worker_message(parent_pipe)

                    variables.worker_manager_rkllm.update_expiration_date_for_model(model_name)

                else:
                    parent_pipe.request_abort()
                    trace.set_outcome(TIMED_OUT)
                    logger.error(f"No response received by the Worker of the model {model_name} in {timeout} seconds.")
                    parent_pipe.close()
                    # After the first line, the status 200 can no longer change, so the stream ends with an error line and no
                    # final chunk (Ollama docs/api/errors.mdx, "Errors that occur while streaming")
                    yield error_line(worker_timeout_error(model_name, timeout), status_open)
                    return
               
                worker_error = worker_error_message(token)
                if worker_error is not None:
                    trace.set_outcome(WORKER_DEAD if getattr(parent_pipe, "worker_gone", False) else ERROR)
                    logger.error(f"Inference failed for model {model_name}: {worker_error}")
                    parent_pipe.close()
                    yield error_line(ApiError(500, worker_error), status_open)
                    return

                if isinstance(token, tuple):      
                    thread_finished = True
                    _, prompt_token_count, token_count, prompt_eval, eval = token
                    trace.set_stats(prompt_token_count, token_count, prompt_eval, eval)
                    outcome = outcome_of_final_stats(options, prompt_token_count, token_count, prompt_eval, eval)
                    trace.set_outcome(outcome)

                    parent_pipe.close()
                
                if not thread_finished:
                    count += 1
                    trace.tokens = count
                    # StopTextPipe holds the token back. An empty text gives no chunk (Ollama
                    # llm/llama_server.go, Completion)
                    if not token:
                        continue

                    thinking_text = ""
                    if answer_parser is not None:
                        try:
                            token, thinking_text, _ = parse_piece(answer_parser, token, parent_pipe, model_name, trace)
                        except ApiError as e:
                            yield error_line(e, status_open)
                            return
                        if not token and not thinking_text:
                            continue
                        status_open = False
                    elif think_parser is not None:
                        # Each token gives a chunk, also if the parser returns no text for it (Ollama
                        # server/routes.go, GenerateHandler, thinkTagParser). The chat handler sends no
                        # chunk then
                        thinking_text, token = think_parser.add_content(token)

                    chunk = cls.format_streaming_chunk(model_name, token, thinking=thinking_text)
                    yield f"{json.dumps(chunk)}\n"
                
                if thread_finished and not final_sent:
                    final_sent = True
                    log_unsent(answer_parser, model_name, trace)
                    
                    metrics = cls.calculate_durations(trace)
                    metrics.update(prompt_counts(final_prompt, images, prompt_token_count))
                    metrics["token_count"] = token_count
                    metrics["prompt_eval"] = prompt_eval 
                    metrics["eval"] = eval
                    metrics["done_reason"] = done_reason_of(outcome)
                    
                    final_chunk = cls.format_streaming_chunk(model_name, "", True, metrics)
                    yield f"{json.dumps(final_chunk)}\n"
                
                    
        stream = abort_on_close(generate(), parent_pipe, model_name, trace)
        if answer_parser is not None:
            stream = started(stream)
        trace.owned_by_stream = True
        return Response(traced_stream(trace, guarded_stream(stream, model_name, trace)), content_type='application/x-ndjson')
    
    @classmethod
    def handle_complete(cls, model_name, final_prompt, format_spec, enable_thinking, images=None, prompt_cache_file = None, options = None, _trace=None, *, prompt_text, raw=False):
        """Returns (response, 200) for a complete answer. A worker error, a worker timeout and a client
        that left raise ApiError, and the text so far is dropped. ``final_prompt`` and ``prompt_text``:
        see handle_streaming."""
        trace = _trace if _trace is not None else NULL_TRACE

        start_time = time.time()
        thread_finished = False
        prompt_token_count = 0
        token_count = 0
        prompt_eval = None 
        eval = None
        
        count = 0
        complete_text = ""
        thinking_text = ""
        think_parser = new_thinking_parser(enable_thinking, prompt_text)
        answer_parser = None if raw else new_answer_parser(model_name, None, enable_thinking)
        
        parent_pipe = start_run(model_name, final_prompt, images, prompt_cache_file, options, trace)
        
        timeout = int(rkllama.config.get("model", "max_seconds_waiting_worker_response"))

        while not thread_finished:
            waited = wait_for_worker_message(parent_pipe, timeout, check_ready=True)
            if waited == WAIT_CLIENT_GONE:
                raise client_left_nonstream_error(parent_pipe, model_name, trace, count, start_time,
                                                  prompt_tokens_of(final_prompt, images))
            if waited == WAIT_MESSAGE:
                token = EndpointHandler.receive_worker_message(parent_pipe)
            else:
                parent_pipe.request_abort()
                trace.set_outcome(TIMED_OUT)
                trace.tokens = count  # If no token came, the end line shows 0 and not "-" (not known)
                logger.error(f"No response received by the Worker of the model {model_name} in {timeout} seconds.")
                parent_pipe.close()
                raise worker_timeout_error(model_name, timeout)

            worker_error = worker_error_message(token)
            if worker_error is not None:
                trace.set_outcome(WORKER_DEAD if getattr(parent_pipe, "worker_gone", False) else ERROR)
                logger.error(f"Inference failed for model {model_name}: {worker_error}")
                parent_pipe.close()
                raise ApiError(500, worker_error)

            if isinstance(token, tuple):  
                thread_finished = True
                _, prompt_token_count, token_count, prompt_eval, eval = token
                trace.set_stats(prompt_token_count, token_count, prompt_eval, eval)
                outcome = outcome_of_final_stats(options, prompt_token_count, token_count, prompt_eval, eval)
                trace.set_outcome(outcome)

                parent_pipe.close()
                
                continue
            
            count += 1
            trace.tokens = count

            if answer_parser is not None:
                text, thinking_piece, _ = parse_piece(answer_parser, token, parent_pipe, model_name, trace)
                complete_text += text
                thinking_text += thinking_piece
            elif think_parser is None:
                complete_text += token
            else:
                thinking_piece, answer_piece = think_parser.add_content(token)
                thinking_text += thinking_piece
                complete_text += answer_piece
        
        log_unsent(answer_parser, model_name, trace)
        metrics = cls.calculate_durations(trace)
        metrics.update(prompt_counts(final_prompt, images, prompt_token_count))
        metrics["token_count"] = token_count
        metrics["prompt_eval"] = prompt_eval 
        metrics["eval"] = eval
        metrics["done_reason"] = done_reason_of(outcome)
        
        if format_spec:
            complete_text = json_or_unchanged(model_name, complete_text, format_spec)

        response = cls.format_complete_response(model_name, complete_text, metrics, thinking=thinking_text)
        if raw:
            del response["context"]  # Ollama docs/api.md, "Request (Raw Mode)"
        
        return jsonify(response), 200



class EmbedEndpointHandler(EndpointHandler):
    @staticmethod
    def format_complete_response(model_name, complete_embedding, metrics, format_data=None):
        response = {
            "model": model_name,
            "embeddings": complete_embedding,
            "total_duration": metrics["total"],
            "load_duration": metrics["load"],
            "prompt_eval_count": metrics.get("prompt_tokens", 0)
        }
        
        return response
    
    @classmethod
    @_with_loaded_model("embed")
    def handle_request(cls, model_name, input_text, truncate=True, options=None, dimensions=0, normalize=False, _trace=None):
        trace = _trace if _trace is not None else NULL_TRACE

        if DEBUG_MODE:
            logger.debug(f"EmbedEndpointHandler: processing request for {model_name}")

        ollama_response, code =  cls.handle_complete(model_name, input_text, options, trace, truncate, dimensions, normalize)

        return ollama_response, code
    
    
    @classmethod
    def handle_complete(cls, model_name, input_text, options, _trace=None, truncate=True, dimensions=0, normalize=False):
        """Returns (response, 200) with one vector for each text. ``input_text`` is one text or a list
        of texts, which run one after the other. If one text fails, the whole request fails: the
        vectors so far are dropped, and the later texts do not run. A text that is too long with
        ``truncate`` off, a context without room for a text, a worker error, a worker timeout, a vector
        with NaN or Inf, ``dimensions`` above the length of the vector and a client that left raise
        ApiError.

        ``normalize`` scales each vector to an L2 norm of 1. ``dimensions`` above 0 and below the length
        of the vector cuts each vector to its first ``dimensions`` values and scales the result again
        (Ollama server/routes.go, EmbedHandler). Any other accepted value keeps the full vector. Unlike
        EmbedHandler, this method does not check the sizes that the model was trained for."""
        trace = _trace if _trace is not None else NULL_TRACE

        # Without text, only load the model (Ollama server/routes.go, EmbedHandler and
        # EmbeddingsHandler)
        if not input_text:
            trace.tokens = 0
            trace.set_outcome(FINISHED)
            return jsonify({"model": model_name, "embeddings": []}), 200

        start_time = time.time()
        
        all_inputs = []
        all_embeddings = []

        if isinstance(input_text, list):
            all_inputs.extend(input_text)
        else:
            all_inputs.append(input_text)   

        # Before the first run, so a text that is too long with truncate off fails the request without
        # a run
        context_length = variables.worker_manager_rkllm.loaded_context_length(model_name)
        tokenizer = None
        if context_length is not None:
            try:
                tokenizer = cls.get_tokenizer(model_name)
            except Exception:
                logger.warning(f"No tokenizer for model {model_name}: embedding inputs are sent without a length check")
        fitted_inputs = []
        for text in all_inputs:
            text, too_long = fit_embed_input(text, tokenizer, context_length, truncate)
            if too_long:
                trace.set_outcome(ERROR)
                logger.error(f"Rejected embedding request for model {model_name}: {too_long}")
                raise ApiError(400, too_long, type="invalid_request_error", param="input")
            fitted_inputs.append(text)
        all_inputs = fitted_inputs

        total_tokens=0
        # Set here and after each text, so the end line of a request that fails has the tokens of the
        # embedded texts
        trace.tokens = 0

        for input in all_inputs:
            
            parent_pipe = variables.worker_manager_rkllm.embedding(model_name, input, None, options, request_id=trace.id)

            try:
                timeout = int(rkllama.config.get("model", "max_seconds_waiting_worker_response"))
                waited = wait_for_worker_message(parent_pipe, timeout, check_ready=True)
                if waited == WAIT_CLIENT_GONE:
                    parent_pipe.request_abort()
                    trace.set_outcome(CLIENT_GONE)
                    logger.info(f"The client of model {model_name} disconnected {time.time() - start_time:.1f} s into an "
                                f"embed request, after {len(all_embeddings)} of {len(all_inputs)} texts: request "
                                f"aborted (a running embedding still finishes on the NPU)")
                    raise ApiError(CLIENT_GONE_STATUS, "The client disconnected before the answer was complete.")
                if waited == WAIT_TIMEOUT:
                    parent_pipe.request_abort()
                    trace.set_outcome(TIMED_OUT)
                    logger.error(f"No response received by the Worker of the model {model_name} in {timeout} seconds.")
                    raise worker_timeout_error(model_name, timeout)
                try:
                    last_embeddings = parent_pipe.recv()
                except (EOFError, OSError) as e:
                    trace.set_outcome(WORKER_DEAD)
                    logger.error(f"The worker of model {model_name} closed the connection without a result: {e!r}")
                    raise ApiError(500, WORKER_CLOSED_MESSAGE) from e
            finally:
                parent_pipe.close()

            worker_error = worker_error_message(last_embeddings)
            if worker_error is not None:
                trace.set_outcome(ERROR)
                logger.error(f"Embedding failed for model {model_name}: {worker_error}")
                raise ApiError(500, worker_error)

            total_tokens= total_tokens + last_embeddings["num_tokens"]
            trace.tokens = total_tokens

            embedding = last_embeddings["embedding"].tolist()
            # The comparison is false for NaN too
            if not l2_norm(embedding) < float("inf"):
                not_finite = "embedding contains NaN or Inf values"
                trace.set_outcome(ERROR)
                logger.error(f"Embedding failed for model {model_name}: {not_finite}")
                if normalize:
                    # The status of EmbedHandler
                    raise ApiError(400, not_finite, type="invalid_request_error")
                raise ApiError(500, not_finite)
            if normalize:
                embedding = scaled_to_unit(embedding)
            if dimensions > len(embedding):
                too_many = f"dimensions {dimensions} exceeds embedding length {len(embedding)}"
                trace.set_outcome(ERROR)
                logger.error(f"Rejected embedding request for model {model_name}: {too_many}")
                raise ApiError(400, too_many, type="invalid_request_error", param="dimensions")
            if 0 < dimensions < len(embedding):
                embedding = scaled_to_unit(embedding[:dimensions])

            all_embeddings.append(embedding)

        trace.set_outcome(FINISHED)

        metrics = cls.calculate_durations(trace)
        metrics["prompt_tokens"] = total_tokens
            
        response = cls.format_complete_response(model_name, all_embeddings, metrics, None)
        
        return jsonify(response), 200
    

class GenerateImageEndpointHandler(EndpointHandler):
    @staticmethod
    def format_complete_response(image_list, model_name, model_dir, output_format, response_format, base_url):
        if response_format == "url":
            output_dir = f"{model_dir}/images"

            data = [{"url": get_url_image_from_pil(img, model_name, output_dir, output_format, base_url)} for img in image_list]
        else:
            data = [{"b64_json": get_base64_image_from_pil(img, output_format)} for img in image_list]

        response = {
            "created": int(time.time()),
            "data": data,
            "usage": {
                "total_tokens": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "input_tokens_details": {
                    "text_tokens": 0,
                    "image_tokens": 0
                }
            }
        }
        
        return response
    
    @classmethod
    def handle_request(cls,  model_name, prompt, stream, size, response_format, output_format, num_images, seed, num_inference_steps, guidance_scale, base_url):
        if DEBUG_MODE:
            logger.debug(f"GenerateImageEndpointHandler: processing request for {model_name}")
        
        if not stream:
            ollama_response, code =  cls.handle_complete(model_name, prompt, size, response_format, output_format, num_images, seed, num_inference_steps, guidance_scale, base_url)
        
            return ollama_response, code
        else:
            raise ApiError(400, "Streaming not supported yet for image generation", type="invalid_request_error",
                           param="stream")
        
    
    @classmethod
    def handle_complete(cls, model_name, prompt, size, response_format, output_format, num_images, seed, num_inference_steps, guidance_scale, base_url):
        model_dir = os.path.join(rkllama.config.get_path("models"), model_name)

        manager = variables.worker_manager_rkllm
        wait_for_image_lock(manager.image_lock, model_name)
        try:
            image_list = rknn_task_result(model_name, lambda: manager.generate_image(
                model_name, model_dir, prompt, size, num_images, seed, num_inference_steps, guidance_scale))
        finally:
            manager.image_lock.release()
        
        response = cls.format_complete_response(image_list, model_name, model_dir, output_format, response_format, base_url)

        return jsonify(response), 200
    


class GenerateSpeechEndpointHandler(EndpointHandler):
    @classmethod
    def handle_request(cls, model_name,input,voice,response_format,stream_format,speed):
        def stream_bytes(data: bytes, chunk_size: int = 1024):
            for i in range(0, len(data), chunk_size):
                yield data[i:i + chunk_size]

        if DEBUG_MODE:
            logger.debug(f"GenerateSpeechEndpointHandler: processing request for {model_name}")
        
        audio_bytes, media_type =  cls.handle_complete(model_name,input,voice,response_format,stream_format,speed)
        
        response = Response(
            response=stream_bytes(audio_bytes),
            mimetype=media_type
        )

        response.headers["Content-Length"] = str(len(audio_bytes))
        response.headers["Accept-Ranges"] = "bytes"
        
        return response
    
    @classmethod
    def handle_complete(cls, model_name,input,voice,response_format,stream_format,speed):
        model_dir = os.path.join(rkllama.config.get_path("models"), model_name)

        audio = rknn_task_result(model_name, lambda: variables.worker_manager_rkllm.generate_speech(
            model_name, model_dir, input,voice,response_format,stream_format,speed))
        
        return audio
    


def _audio_text_answer(text, response_format):
    """The answer of a transcription or translation: plain text for "text", JSON for "json"."""
    if response_format == "text":
        return Response(text, mimetype="text/plain")
    return {"text": text}


class GenerateTranscriptionsEndpointHandler(EndpointHandler):
    @classmethod
    def handle_request(cls, model_name,file, language, response_format):
        if DEBUG_MODE:
            logger.debug(f"GenerateTranscriptionsEndpointHandler: processing request for {model_name}")
        
        transcription_text =  cls.handle_complete(model_name,file, language, response_format)

        return _audio_text_answer(transcription_text, response_format)
    
    @classmethod
    def handle_complete(cls, model_name,file, language, response_format):
        model_dir = os.path.join(rkllama.config.get_path("models"), model_name)

        transcription_text = rknn_task_result(model_name, lambda: variables.worker_manager_rkllm.generate_transcription(
            model_name, model_dir, file, language, response_format))

        return transcription_text
    

class GenerateTranslationsEndpointHandler(EndpointHandler):
    @classmethod
    def handle_request(cls, model_name,file, language, response_format):
        if DEBUG_MODE:
            logger.debug(f"GenerateTranslationsEndpointHandler: processing request for {model_name}")
        
        translation_text =  cls.handle_complete(model_name,file, language, response_format)
    
        return _audio_text_answer(translation_text, response_format)
    
    @classmethod
    def handle_complete(cls, model_name,file, language, response_format):
        model_dir = os.path.join(rkllama.config.get_path("models"), model_name)

        translation_text = rknn_task_result(model_name, lambda: variables.worker_manager_rkllm.generate_translation(
            model_name, model_dir, file, language, response_format))
        
        return translation_text
