import contextvars
import functools
import json
import time
import datetime
import logging
import hashlib
import base64
import os
import re  # Add import for regex used in JSON extraction
import socket
import rkllama.api.variables as variables
from .worker import worker_error_message, WORKER_TASK_ERROR
from transformers import AutoTokenizer
from flask import jsonify, Response
from .format_utils import create_format_instruction, validate_format_response, get_tool_calls, extract_tool_calls, get_base64_image_from_pil, get_url_image_from_pil, new_thinking_parser, ollama_empty_answer
from .model_utils import get_property_modelfile, context_length_from_options, prompt_too_long_message
from .worker import ModelSlotsBusy
from .errors import ApiError, OLLAMA
from .request_log import (RequestTrace, NULL_TRACE, traced_stream, outcome_of_final_stats, done_reason_of,
                          TIMED_OUT, WORKER_DEAD, ERROR, FINISHED, CLIENT_GONE)
import rkllama.config

# Check for debug mode using the improved method from config
DEBUG_MODE = rkllama.config.is_debug_mode()

# Set up logging based on debug mode
logging_level = logging.DEBUG if DEBUG_MODE else logging.INFO
logging.basicConfig(
    level=logging_level,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(rkllama.config.get_path("logs"),'rkllama_debug.log')) if DEBUG_MODE else logging.NullHandler()
    ]
)
logger = logging.getLogger("rkllama.server_utils")

# HTTP status of a request whose worker did not answer within max_seconds_waiting_worker_response
# (issue #43): the server acts as a gateway to the model's worker, and a timeout is told apart from
# a crash (500). The same status is meant for every endpoint that times out.
WORKER_TIMEOUT_STATUS = 504

# HTTP status of a request whose client closed its connection before the answer was complete
# (issue #92), as the stream that ends before its first token already answers. The client is gone,
# so nobody reads the answer.
CLIENT_GONE_STATUS = 499


def worker_timeout_message(model_name, timeout):
    """The text of the worker timeout error (HTTP answer and stream error line alike)."""
    return (f"The worker of model '{model_name}' did not answer within {timeout} seconds "
            f"(max_seconds_waiting_worker_response). The model may still be busy with a long input: "
            f"try again later, or raise the limit.")


def worker_timeout_error(model_name, timeout):
    """The error for a worker that did not answer in time, for the caller to raise: status
    WORKER_TIMEOUT_STATUS, OpenAI type ``api_error`` and code ``timeout`` (issue #69:
    the server's error handler picks the body shape).

    ``x-should-retry: false`` stops the automatic retries of the OpenAI SDKs (they retry
    every 5xx): the timed-out run goes on on the NPU, because rkllm_abort cannot cut a
    prefill short, so a retry would only wait behind it and likely time out again."""
    return ApiError(WORKER_TIMEOUT_STATUS, worker_timeout_message(model_name, timeout),
                    code="timeout", headers={"x-should-retry": "false"})


def rknn_task_result(model_name, run):
    """The answer of an RKNN worker task (speech, transcription, translation), with its
    failures as typed errors (issue #25): a timeout is the worker timeout error (504), and a
    worker error, a worker that exited or a model that is not loaded is a 500."""
    try:
        return run()
    except TimeoutError as e:
        raise worker_timeout_error(model_name, int(rkllama.config.get("model", "max_seconds_waiting_worker_response"))) from e
    except RuntimeError as e:
        raise ApiError(500, str(e)) from e


# The error line of a stream that failed in rkllama's own code. Fixed text: the exception
# text can hold server paths (issue #160); the traceback goes to the server log.
UNEXPECTED_STREAM_ERROR_MESSAGE = "Internal server error; details are in the rkllama server log"


def guarded_stream(stream, model_name, trace):
    """Yield the chunks of ``stream``. An unexpected exception ends the stream with one
    ``{"error": ...}`` line instead of a cut connection (issue #232; Ollama v0.40.21
    docs/api/errors.mdx, "Errors that occur while streaming"). On /v1 the converter turns
    that line into an error frame, as for a worker error.

    A client that leaves closes the stream with GeneratorExit, which is no Exception:
    it passes through, and traced_stream logs it as client gone."""
    try:
        yield from stream
    except Exception:
        logger.exception(f"request {trace.id} streamed answer of model {model_name} failed")
        # Replaces an outcome set before the failure (e.g. finished, set before the final chunk):
        # the client got an error line, so the request failed
        trace.outcome = ERROR
        yield f"{json.dumps({'error': UNEXPECTED_STREAM_ERROR_MESSAGE})}\n"


def abort_on_close(stream, parent_pipe, model_name, trace):
    """Yield the chunks of ``stream``; when it ends with the request pipe still open (the server
    closed it because the client left, or rkllama's own code raised), abort the run on that
    pipe and close it (issue #98), as Ollama cancels a run whose client disconnected. A finished
    answer, a worker error and a timeout have closed the pipe already.

    Sits inside guarded_stream, so the run is aborted before the guard's error line. The cleanup
    never raises: an exception during the client's close would make the guard yield, and the
    close would fail with "generator ignored GeneratorExit"."""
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


# Tokens of an embedding's input that are kept free for the prompt template the RKLLM runtime adds
# around text input (RKLLM_INPUT_PROMPT, rkllm_set_chat_template): the input is counted with the
# HF tokenizer, the runtime counts the input with its template (issue #48). Not measured yet on the
# board; chosen large enough for the Qwen3.5 template (about 15 tokens).
EMBED_TEMPLATE_MARGIN = 64


# While a request waits for a worker message, how often the client socket is checked (issues #31, #92)
FIRST_MESSAGE_POLL_SLICE = 0.25


def _client_socket():
    """The client connection of the current request, or None (no request context, or a
    server that does not expose it: only werkzeug's server sets ``werkzeug.socket``)."""
    try:
        from flask import has_request_context, request
    except ImportError:
        return None
    if not has_request_context():
        return None
    return request.environ.get("werkzeug.socket")


def _peer_closed(sock):
    """True when the client has closed its end: a non-blocking peek reads EOF. Pending
    bytes (a pipelined request) are not consumed and do not count. A client that only
    shut down its sending side looks closed too (known false positive)."""
    try:
        return sock.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT) == b""
    except (BlockingIOError, InterruptedError):
        return False
    except ConnectionError:
        return True
    except OSError:
        return False


# What wait_for_worker_message found
WAIT_MESSAGE = "message"           # a worker message is ready to be received
WAIT_TIMEOUT = "timeout"           # none came within the timeout
WAIT_CLIENT_GONE = "client gone"   # the client closed its connection first


def wait_for_worker_message(parent_pipe, timeout, check_ready=False):
    """Wait up to ``timeout`` seconds for one worker message, and return WAIT_MESSAGE,
    WAIT_TIMEOUT or WAIT_CLIENT_GONE (issues #31, #92). The client socket is checked every
    FIRST_MESSAGE_POLL_SLICE seconds of the wait; the caller aborts and closes the pipe on
    WAIT_CLIENT_GONE and on WAIT_TIMEOUT. Without a client socket: one poll, as before.

    A message that is ready at once ends the wait without a check, unless ``check_ready``:
    a non-stream request reads a message per token, and tokens come faster than the slice,
    so only a check on each message sees a drop in the middle of its answer. With ``check_ready``
    the client drop wins over a message that is ready at the same time: if the worker's error or
    its death is pending and the client has left, the request ends as client gone, and the
    worker's error text is not read or logged (the worker's exit is still logged by the pipe)."""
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


# The unload reason of a worker killed because the client of its long prefill left (issue #87)
PREFILL_DROP_UNLOAD_REASON = "prefill drop"

# The prefill drop of the current request (issue #87): _with_loaded_model sets a fresh dict for each
# request, note_prefill_drop fills it. A context variable, so the requests on other Flask threads
# never see it.
_prefill_drop = contextvars.ContextVar("prefill_drop", default=None)


def prompt_tokens_of(final_prompt, images):
    """The token count of a chat or generate prompt, for note_prefill_drop: a text-only request
    sends the HF tokens of its rendered template or raw prompt, so their count. A request
    with images sends text, whose token count is not known here: None."""
    return None if images else len(final_prompt)


def note_prefill_drop(parent_pipe, prompt_tokens):
    """At a client drop before the first answer token: ask ``_with_loaded_model`` to kill the worker
    the request went to, when the prompt has at least ``prefill_drop_kill_min_tokens`` tokens (0
    turns it off), issue #87. rkllm_abort cannot cut a running prefill short, so without the kill
    the worker stays busy with a prompt nobody reads. ``prompt_tokens`` is the token count of the
    rendered prompt, or None when it is not known (a request with images): then it never kills.
    Called outside _with_loaded_model it records nothing."""
    min_tokens = int(rkllama.config.get("model", "prefill_drop_kill_min_tokens"))
    record = _prefill_drop.get()
    if record is not None and min_tokens > 0 and prompt_tokens is not None and prompt_tokens >= min_tokens:
        record.update(worker=parent_pipe.worker, prompt_tokens=prompt_tokens, min_tokens=min_tokens)


def _kill_worker_after_prefill_drop(manager, model_name, trace, record):
    """The kill note_prefill_drop asked for, once the request has released its busy marks. The
    worker is stopped without a graceful wait, and only if no other request runs or waits on the
    model and the model still runs on the worker the dropped request went to (_stop_if_idle). The
    next request loads the model again. One line after the decision: killed or not killed."""
    killed = manager._stop_if_idle(model_name, reason=PREFILL_DROP_UNLOAD_REASON, expected=record["worker"], timeout=0)
    drop = (f"request {trace.id}: the client of model {model_name} left before the first token of a prompt of "
            f"{record['prompt_tokens']} tokens (prefill_drop_kill_min_tokens={record['min_tokens']})")
    if killed:
        logger.info(f"{drop}: killed its worker (unload reason: {PREFILL_DROP_UNLOAD_REASON})")
    else:
        logger.info(f"{drop}: its worker was not killed, because another request runs or waits on the model, "
                    f"or the model was unloaded or loaded again meanwhile")


def client_left_nonstream_error(parent_pipe, model_name, trace, tokens_read, started, prompt_tokens=None):
    """End a non-stream request whose client closed its connection while the worker was
    still answering (issue #92): abort it on its own pipe, so the worker stops decoding it,
    and close the pipe. Returns the ApiError for the caller to raise: status
    CLIENT_GONE_STATUS, in the error shape of the request's protocol like the worker
    timeout error. The decorator ``_with_loaded_model`` ends the trace with the outcome set
    here and releases the model's busy mark. ``started`` is the time.time() the request began.
    A drop before the first answer token can kill the worker (note_prefill_drop, issue #87);
    ``prompt_tokens`` is the token count of the prompt, None when unknown."""
    parent_pipe.request_abort()
    trace.set_outcome(CLIENT_GONE)
    trace.tokens = tokens_read  # answer tokens read before the drop
    logger.info(f"The client of model {model_name} disconnected {time.time() - started:.1f} s into a non-stream "
                f"request, after {tokens_read} answer tokens: request aborted")
    if tokens_read == 0:
        note_prefill_drop(parent_pipe, prompt_tokens)
    parent_pipe.close()
    return ApiError(CLIENT_GONE_STATUS, "The client disconnected before the answer was complete.")


def wait_for_first_message(parent_pipe, model_name, trace, prompt_tokens=None):
    """Wait for the worker's first message of a stream, before the response starts (issue #47).
    Returns (first_message, None), or (None, response) when the client left during the wait
    (issue #31); raises the worker timeout error (ApiError) when the worker did not answer in
    time. The client socket is checked every FIRST_MESSAGE_POLL_SLICE seconds; on a drop
    the request is aborted on its own pipe, so the worker skips it if it is still queued.
    A running prefill still finishes on the NPU (rkllm_abort cannot cut it), unless the drop
    kills the worker (note_prefill_drop, issue #87; ``prompt_tokens`` is the token count of the
    prompt, None when unknown). Without a client socket: one poll, as before."""
    timeout = int(rkllama.config.get("model", "max_seconds_waiting_worker_response"))
    started = time.monotonic()
    waited = wait_for_worker_message(parent_pipe, timeout)

    if waited == WAIT_CLIENT_GONE:
        parent_pipe.request_abort()
        trace.set_outcome(CLIENT_GONE)
        trace.tokens = 0
        logger.info(f"The client of model {model_name} disconnected {time.monotonic() - started:.1f} s into the wait "
                    f"for the first token: request aborted (a running prefill still finishes on the NPU)")
        note_prefill_drop(parent_pipe, prompt_tokens)
        parent_pipe.close()
        return None, (jsonify({"error": "The client disconnected before the first token."}), CLIENT_GONE_STATUS)
    if waited == WAIT_MESSAGE:
        first_message = EndpointHandler.receive_worker_message(parent_pipe)
        variables.worker_manager_rkllm.update_expiration_date_for_model(model_name)
        return first_message, None
    parent_pipe.request_abort()
    trace.set_outcome(TIMED_OUT)
    trace.tokens = 0  # no answer token came, never the timeout itself (issue #44)
    logger.error(f"No response received by the Worker of the model {model_name} in {timeout} seconds.")
    parent_pipe.close()
    raise worker_timeout_error(model_name, timeout)


def embed_too_long_message(n_tokens, fit, context_length):
    """The error text for an embedding input that does not fit and may not be truncated."""
    return (f"The input has {n_tokens} tokens, more than the {fit} tokens that fit the model's context length "
            f"of {context_length} tokens (the runtime adds its prompt template). Shorten the input, or leave "
            f"truncate on to cut its end.")


def fit_embed_input(text, tokenizer, context_length, truncate):
    """Fit one embedding input to the context, as Ollama's embed API does (docs/specs ollama
    docs/api.md, "Generate Embeddings", ``truncate``: "truncates the end of each input to fit
    within context length. Returns error if false and context length is exceeded. Defaults to
    true"). Returns ``(text, None)`` or ``(None, error message)``.

    An input that fits is returned unchanged, so its vector does not change. A longer one is cut
    to its first ``context_length - EMBED_TEMPLATE_MARGIN`` tokens and stays text (the runtime then
    adds its template as for any input). Without a tokenizer or a known context length the input
    is returned unchanged; the worker then reports a runtime rejection as an error."""
    if tokenizer is None or context_length is None or not isinstance(text, str):
        return text, None
    ids = tokenizer.encode(text, add_special_tokens=False)
    fit = context_length - EMBED_TEMPLATE_MARGIN
    if len(ids) <= fit:
        return text, None
    if not truncate:
        return None, embed_too_long_message(len(ids), fit, context_length)
    logger.info(f"Truncating an embedding input from {len(ids)} to {fit} tokens to fit the context length of {context_length}")
    return tokenizer.decode(ids[:fit]), None


def load_and_begin_request_or_error(model_name, options=None, request_id=None):
    """WorkerManager.load_and_begin_request as an HTTP outcome: returns None when the model
    is loaded and marked busy (the caller must end_request), else raises ApiError:
    503 if no model slot freed up in time, 500 if the load failed. Nothing is marked
    busy when it raises."""
    try:
        error = variables.worker_manager_rkllm.load_and_begin_request(model_name, options, request_id=request_id)
    except ModelSlotsBusy as e:
        raise ApiError(503, str(e)) from e
    if error:
        raise ApiError(500, f"Failed to load model '{model_name}': {error}")
    return None


def _with_loaded_model(endpoint):
    """Load the model if needed and keep it marked busy for the whole request,
    prompt preparation (tokenization) included, so a concurrent load of another
    model cannot unload it to free an NPU domain before its task reaches the
    worker. A model that is not loaded, or was unloaded for another one, is loaded
    here (WorkerManager.load_and_begin_request); a failure raises ApiError (503 / 500)
    and the model is not released, because it was never marked busy.
    The worker pipe holds its own busy mark until it is closed, which covers
    streamed responses that outlive this call.

    Also owns the request's trace (request_log.RequestTrace, ``endpoint`` is its
    label): the start line first, the end line when the handler is done or raised
    (an ApiError of the handler included: the server's error handler answers it). A
    streamed answer outlives this call, so its generator ends the trace instead.
    The trace's api label is the keyword ``api`` the route passes (errors.OLLAMA, the
    default, or errors.OPENAI); it is taken out here and never reaches the handler,
    which answers in Ollama's format only: the route converts a /v1 answer (issue #71) and the
    answer of the legacy /api/embeddings (issue #89).
    The route passes that conversion as the keyword ``convert`` (taken out here too, None for
    none); it runs on the handler's answer before the trace ends, so a conversion that raises
    ends the trace as an error (over the handler's outcome) and its time is in the end line's
    duration.

    A client that left before the first answer token of a long prompt (note_prefill_drop,
    issue #87) gets its worker killed here, once: after end_request, so the request's own busy
    mark is gone (its pipe was closed at the drop), and after the end line, so the kill is not in
    the request's duration. One place for stream and non-stream, chat and generate, /api and /v1."""
    def decorator(handle_request):
        @functools.wraps(handle_request)
        def wrapper(cls, model_name, *args, **kwargs):
            manager = variables.worker_manager_rkllm
            trace = RequestTrace(endpoint, model_name, kwargs.pop("api", OLLAMA))
            convert = kwargs.pop("convert", None)
            trace.start()
            try:
                load_and_begin_request_or_error(model_name, kwargs.get("options"), request_id=trace.id)
            except ApiError:
                trace.end(ERROR)
                raise
            prefill_drop = {}
            context = _prefill_drop.set(prefill_drop)
            try:
                try:
                    result = handle_request(cls, model_name, *args, _trace=trace, **kwargs)
                    if convert is not None:
                        try:
                            result = convert(result)
                        except BaseException:
                            # The handler's outcome (finished) is not what the client gets: it gets the error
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


class RequestWrapper:
    """A class that mimics Flask's request object for custom request handling"""
    def __init__(self, json_data, path="/"):
        self.json = json_data
        self.path = path


class EndpointHandler:
    """Base class for endpoint handlers with common functionality"""

    @staticmethod
    def prompt_context_error(prompt_tokens, options, loaded_context_length=None):
        """Return an error message if the tokenized prompt does not fit the context length
        the model is loaded with, else None. Same check as RKLLM.run, done earlier.

        The context length is fixed when the model loads (rkllm_init), so a loaded model's
        value (loaded_context_length) wins over the request's num_ctx: a request asking for a
        different num_ctx neither shrinks nor grows the context of a model already loaded.
        The request's num_ctx is used only when the model's value is unknown."""
        try:
            requested = context_length_from_options(options)
        except (TypeError, ValueError):
            requested = None
        max_context = loaded_context_length if loaded_context_length is not None else requested
        if max_context is None:
            return None
        if requested is not None and requested != max_context:
            logger.warning(f"Request asks for num_ctx={requested}, but the model is loaded with {max_context}; "
                           f"using {max_context} (unload the model to load it with another context length)")
        if len(prompt_tokens) <= max_context:
            return None
        return prompt_too_long_message(len(prompt_tokens), max_context)

    @staticmethod
    def receive_worker_message(parent_pipe):
        """Receive the next message from a worker pipe. A worker that closed the pipe
        without its final message (crash, killed) becomes an error report instead of
        an EOFError escaping into the response generator."""
        try:
            return parent_pipe.recv()
        except (EOFError, OSError):
            return (WORKER_TASK_ERROR, "The model worker closed the connection without a result. Check the rkllama server log.")
    
    
    @staticmethod
    def prepare_prompt(model_name, messages, system="", tools=None, enable_thinking=False, images= None):
        """Prepare prompt with proper system handling"""

        # Get the tokenizer configured for the model (locally or remote)
        tokenizer = EndpointHandler.get_tokenizer(model_name)
        # Without a template it is None: apply_chat_template below then raises an error that says so
        template = tokenizer.chat_template
        supports_system_role = not (isinstance(template, str)
                                    and "raise_exception('System role not supported')" in template)
        
        if system and supports_system_role:
            prompt_messages = [{"role": "system", "content": system}] + messages
        else:
            prompt_messages = messages
        
        # Tokenize the <image> required token by rkllm
        if images:
            prompt_messages = EndpointHandler.add_image_tag_to_last_user_message(prompt_messages,len(images))

        # The "thinking" of an assistant message that a client sends back (Ollama's field) is the
        # reasoning_content that chat templates read (Qwen3.5: chat_template.jinja, "message.reasoning_content
        # is string"), so the template still renders the reasoning of the turns of a tool loop. Copies:
        # the caller's messages stay as they are
        prompt_messages = [{**message, "reasoning_content": message["thinking"]}
                           if message.get("role") == "assistant" and message.get("thinking")
                           and not message.get("reasoning_content") else message
                           for message in prompt_messages]

        # Apply the template to the message without tokenize for debuging
        final_prompt = tokenizer.apply_chat_template(prompt_messages, tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking)
        logger.debug(f"Chat Template generated:\n{final_prompt}")

        # Tokenize the prompt
        tokenized = tokenizer(
            final_prompt,
            add_special_tokens=False,
        )["input_ids"]

        # Get the prompt file for the chat session
        prompt_cache_file = EndpointHandler.build_prompt_chat_session_file_id(prompt_messages)
        logger.debug(f"Prompt Cache File expected for the model {model_name} in this session:\n{prompt_cache_file}")

        # Return the tokens
        return tokenized, prompt_cache_file, final_prompt
    
    @staticmethod
    def raw_prompt_tokens(model_name, prompt):
        """The runtime adds no BOS token to token input, so the tokenizer must add it. The text of the
        client can already start with one: several at the start become one."""
        tokenizer = EndpointHandler.get_tokenizer(model_name)
        tokens = tokenizer(prompt, add_special_tokens=True)["input_ids"]
        bos = tokenizer.bos_token_id
        while tokens[:2] == [bos, bos]:
            tokens = tokens[1:]
        return tokens

    @staticmethod
    def add_image_tag_to_last_user_message(messages, num_images = 1):
        for msg in reversed(messages):
            if msg.get("role") == "user":
                msg["content"] = f"{'<image>'*num_images}{msg['content']}"
                return messages
        return messages  # no user message found

    @staticmethod
    def get_tokenizer(model_name):
        """Get the tokenizer for the model, loaded once per loaded model and reused
        (WorkerManager.tokenizer, issue #67)"""
        return variables.worker_manager_rkllm.tokenizer(
            model_name, lambda: EndpointHandler.load_tokenizer(model_name))

    @staticmethod
    def load_tokenizer(model_name):
        """Load the tokenizer for the model. First try to get from local filesystem and then from HF"""

        # Construct the path for the local tokenizer
        local_tokenizer_path = os.path.join(rkllama.config.get_path("models"),model_name, "tokenizer")
        
        if not os.path.isdir(local_tokenizer_path):
            logger.debug("Local Tokenizer doesn't exists!")

            # Get model specific tokenizer from Huggin Face specified in Modelfile
            model_in_hf = get_property_modelfile(model_name, "HUGGINGFACE_PATH", rkllama.config.get_path("models")).replace('"', '').replace("'", "")
            logger.info(f"Download the tokenizer only one time from Hugging face repo: {model_in_hf}")
            
            # Get the tokenizer configured for the model
            tokenizer = AutoTokenizer.from_pretrained(model_in_hf, trust_remote_code=True)

            # Save to the disk the local tokenizer for future use
            tokenizer.save_pretrained(local_tokenizer_path)

        else:     
            logger.debug("Local Tokenizer found! Using it...")
            # Get the local tokenizer for the model
            tokenizer = AutoTokenizer.from_pretrained(local_tokenizer_path, trust_remote_code=True)    

        # Return the tokenizer
        return tokenizer


    @staticmethod
    def calculate_durations(start_time, prompt_eval_time, current_time=None):
        """Calculate duration metrics for responses"""
        if not current_time:
            current_time = time.time()
            
        total_duration = current_time - start_time
        
        if prompt_eval_time is None:
            prompt_eval_time = start_time + (total_duration * 0.1)
            
        prompt_eval_duration = prompt_eval_time - start_time
        eval_duration = current_time - prompt_eval_time
        
        return {
            "total": int(total_duration * 1_000_000_000),
            "prompt_eval": int(prompt_eval_duration * 1_000_000_000),
            "eval": int(eval_duration * 1_000_000_000),
            "load": int(0.1 * 1_000_000_000)
        }


    @staticmethod
    def build_prompt_chat_session_file_id(messages, hash_len=50):
        """
        Generate a deterministic file ID for a prompt chat session.

        The ID is based on the first two messages of the chat (or the first one
        if only one exists) and includes a 3-digit padded message count.

        Example output:
            ksdfJld38dh4k887fJgfKnjsd38j4ss99djP8sd9LmQa21_005
        """

        if not messages:
            raise ValueError("messages list cannot be empty")

        # Build deterministic base string using up to the first two messages
        parts = []
        for msg in messages[:2]:
            role = msg.get("role", "")
            if role.lower() in ("system", "user"):
                content = msg.get("content", "")
                parts.append(f"{role}:{content}")

        base_string = "|".join(parts)

        # Compute SHA256 hash
        digest = hashlib.sha256(base_string.encode("utf-8")).digest()

        # Convert to URL-safe base64 (safe for filenames)
        short_hash = base64.urlsafe_b64encode(digest).decode("utf-8").rstrip("=")

        # Truncate to desired length
        short_hash = short_hash[:hash_len]

        # Message count padded to 3 digits
        message_count = f"{len(messages):03d}"

        # Return the generated prompt cache file name
        return f"{short_hash}_{message_count}"
    

class ChatEndpointHandler(EndpointHandler):
    """Handler for /api/chat endpoint requests"""
    
    @staticmethod
    def format_streaming_chunk(model_name, token, is_final=False, metrics=None, format_data=None, tool_calls=None, thinking=None):
        """Format a streaming chunk for chat endpoint. ``thinking`` is the thinking text of the
        chunk; the field is left out when it is empty (Ollama api/types.go, Message.Thinking omitempty)"""
        chunk = {
            "model": model_name,
            "created_at": datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
            "message": {
                "role": "assistant",
                "content": token if not is_final else ""
            },
            "done": is_final
        }

        if thinking:
            chunk["message"]["thinking"] = thinking

        if tool_calls:
            chunk["message"]["content"] = ""
            if not is_final:
               chunk["message"]["tool_calls"] = token
            
        
        if is_final:
            # Also after a tool call, as in Ollama: only /v1 has the reason tool_calls
            chunk["done_reason"] = (metrics or {}).get("done_reason", "stop")
            if metrics:
                chunk.update({
                    "total_duration": metrics.get("total", 0)  if metrics.get("total", 0) is not None else 0,
                    "load_duration": metrics.get("load", 0)  if metrics.get("load", 0) is not None else 0,
                    "prompt_eval_count": metrics.get("prompt_tokens", 0) if metrics.get("prompt_tokens", 0) is not None else 0,
                    "prompt_eval_duration": metrics.get("prompt_eval", 0) if metrics.get("prompt_eval", 0) is not None else 0,
                    "eval_count": metrics.get("token_count", 0) if metrics.get("token_count", 0) is not None else 0,
                    "eval_duration": metrics.get("eval", 0) if metrics.get("eval", 0) is not None else 0
                })
                
        return chunk
    
    @staticmethod
    def format_complete_response(model_name, complete_text, metrics, format_data=None, thinking=None):
        """Format a complete non-streaming response for chat endpoint. ``thinking`` is the thinking
        text of the answer, left out when empty (Ollama api/types.go, Message.Thinking omitempty)"""
        response = {
            "model": model_name,
            "created_at": datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
            "message": {
                "role": "assistant",
                "content": complete_text if not (format_data and "cleaned_json" in format_data) 
                          else format_data["cleaned_json"]
            },
            "done_reason": metrics.get("done_reason", "stop"),
            "done": True,
            "total_duration": metrics.get("total", 0)  if metrics.get("total", 0) is not None else 0,
            "load_duration": metrics.get("load", 0)  if metrics.get("load", 0) is not None else 0,
            "prompt_eval_count": metrics.get("prompt_tokens", 0) if metrics.get("prompt_tokens", 0) is not None else 0,
            "prompt_eval_duration": metrics.get("prompt_eval", 0) if metrics.get("prompt_eval", 0) is not None else 0,
            "eval_count": metrics.get("token_count", 0) if metrics.get("token_count", 0) is not None else 0,
            "eval_duration": metrics.get("eval", 0) if metrics.get("eval", 0) is not None else 0
        }

        if thinking:
            response["message"]["thinking"] = thinking

        if format_data and "tool_call" in format_data:
            response["message"]["tool_calls"] = format_data["tool_call"]
        
        return response
        
    @classmethod
    @_with_loaded_model("chat")
    def handle_request(cls, model_name, messages, system="", stream=True, format_spec=None, options=None, tools=None, enable_thinking=False, images=None, _trace=None):
        """Process a chat request with proper format handling. Answers in Ollama's format; the route
        converts a /v1 answer (format_utils.openai_answer). ``messages`` None only loads the model;
        an empty list does not, because the route takes a system message out of the list."""
        trace = _trace if _trace is not None else NULL_TRACE

        # As Ollama's ChatHandler: a request without messages only loads the model (issue #84)
        if messages is None:
            trace.tokens = 0
            trace.set_outcome(FINISHED)
            return jsonify(ollama_empty_answer(model_name, "load", is_chat=True)), 200

        if format_spec:
            format_instruction = create_format_instruction(format_spec)
            if format_instruction:
                for i in range(len(messages) - 1, -1, -1):
                    if messages[i]["role"] == "user":
                        messages[i]["content"] += format_instruction
                        break
        
        
        # If Multimodal request, do not use tokenizer
        final_prompt = None
        prompt_cache_file = None
        if not images:    
            # Create the final prompt for token input requests
            final_prompt, prompt_cache_file, prompt_text = cls.prepare_prompt(model_name, messages, system, tools, enable_thinking, images)

            # Reject an over-long prompt before the response starts: a client gets an HTTP error it
            # can show, while an error line inside an already started 200 stream is dropped by some
            # clients (Open WebUI shows an empty answer)
            context_error = cls.prompt_context_error(final_prompt, options,
                                                     variables.worker_manager_rkllm.loaded_context_length(model_name))
            if context_error:
                logger.error(f"Rejected request for model {model_name}: {context_error}")
                raise ApiError(400, context_error, type="invalid_request_error", param="messages")
        
        else:
            if DEBUG_MODE:
                logger.debug(f"Multimodal request detected. Skipping tokenization.")
            
            # Create the final prompt for text only requests
            _ , prompt_cache_file , final_prompt = cls.prepare_prompt(model_name, messages, system, tools, enable_thinking, images)
            prompt_text = final_prompt
        
        # Ollama request handling 
        if stream:
            ollama_chunk = cls.handle_streaming(model_name, final_prompt, 
                                      format_spec, tools, enable_thinking, images, prompt_cache_file, options, trace, prompt_text=prompt_text)
            # Return Ollama streaming response, or the (response, status) tuple of a client
            # that left before the stream started
            return ollama_chunk
        else:
            ollama_response, code =  cls.handle_complete(model_name, final_prompt, 
                                     format_spec, tools, enable_thinking,images, prompt_cache_file, options, trace, prompt_text=prompt_text)

            # Return Ollama response
            return ollama_response, code

            
    @classmethod
    def handle_streaming(cls, model_name, final_prompt, format_spec, tools, enable_thinking, images=None, prompt_cache_file = None, options = None, _trace=None, *, prompt_text):
        """Handle streaming chat response. Returns the stream, or a (response, status) tuple
        if the client left before the stream started; raises the worker timeout error
        (ApiError) if the worker sent nothing before the stream started. ``prompt_text`` is the
        rendered chat prompt (for a text-only request final_prompt holds its tokens; with images
        final_prompt is this same text): with thinking on, whether it ends
        with the opening think tag decides how the answer is split (new_thinking_parser)."""
        trace = _trace if _trace is not None else NULL_TRACE

        # Check if multimodal or text only
        if not images:
            # Send the task of inference to the model
            parent_pipe = variables.worker_manager_rkllm.inference(model_name, final_prompt, prompt_cache_file, options, request_id=trace.id)
        else:
            # Send the task of multimodal inference to the model
            parent_pipe = variables.worker_manager_rkllm.multimodal(model_name, final_prompt, images, prompt_cache_file, options, request_id=trace.id)
        
        timeout = int(rkllama.config.get("model", "max_seconds_waiting_worker_response"))

        # Wait for the worker's first message before the response starts (issue #47): a timeout
        # now can still answer an HTTP error, which every client shows. Once the stream has started,
        # a timeout can only end it with an error line. The response headers went out with the first
        # token before too, so clients see no change in timing. A client that leaves during the
        # wait is noticed here (issue #31).
        request_start = time.time()
        first_message, early_response = wait_for_first_message(parent_pipe, model_name, trace, prompt_tokens_of(final_prompt, images))
        if early_response is not None:
            return early_response


        def generate():
            
            count = 0
            start_time = request_start
            pending = [first_message]
            prompt_eval_time = None
            complete_text = ""
            final_sent = False
            prompt_token_count = 0 
            token_count = 0
            prompt_eval = None
            eval = None
            
            thread_finished = False

            # Tool calls detection
            max_token_to_wait_for_tool_call = 100 if tools else 1 # Max tokens to wait for tool call definition
            tool_calls = False
            tag_index = None # Index in response_tokens of the token that holds the <tool_call> tag
            
            # Thinking: Ollama's think-tag parser splits the text of each token into thinking and answer
            # (None with thinking off: the token is passed on as it is)
            think_parser = new_thinking_parser(enable_thinking, prompt_text)
            response_tokens = [] # What goes to the client: one or two (thinking, answer) pairs for each token that gave text
            final_response_tokens = [] # The answer text of those pairs
            sent = 0 # How many of response_tokens are already sent to the client

            def flush(tool_calls=None, upto=None):
                # Send the tokens not sent yet, each token once (issue #192); with upto only those
                # before response_tokens[upto]
                nonlocal sent
                end = len(response_tokens) if upto is None else upto
                while sent < end:
                    thinking_text, token = response_tokens[sent]
                    sent += 1
                    chunk = cls.format_streaming_chunk(model_name=model_name, token=token, tool_calls=tool_calls, thinking=thinking_text)
                    yield f"{json.dumps(chunk)}\n"

            while not thread_finished or not final_sent:
                if pending:
                    token = pending.pop()
                elif parent_pipe.poll(timeout):  # Timeout in seconds
                    token = EndpointHandler.receive_worker_message(parent_pipe)

                    # Updating expiration date for the model during token generation to prevent expiration
                    variables.worker_manager_rkllm.update_expiration_date_for_model(model_name)

                else:
                    # Abort the current inference
                    parent_pipe.request_abort()
                    trace.set_outcome(TIMED_OUT)
                    logger.error(f"No response received by the Worker of the model {model_name} in {timeout} seconds.")
                    parent_pipe.close()
                    # The stream has started (status 200 is sent): end it with an error line and no final
                    # chunk, so the client cannot take it for a finished answer (Ollama errors.mdx,
                    # "Errors that occur while streaming"), after the tokens it still held back (issue #100):
                    # with a pending tool call only the text before the token that holds the <tool_call>
                    # tag; the tag and what follows are dropped (only when one token holds the whole
                    # tag: a tag split over several tokens is not detected, its tokens go out as text)
                    yield from flush(upto=tag_index)
                    yield f"{json.dumps({'error': worker_timeout_message(model_name, timeout)})}\n"
                    return

                # Worker reported an error (e.g. prompt longer than the context): end the stream with it
                worker_error = worker_error_message(token)
                if worker_error is not None:
                    trace.set_outcome(WORKER_DEAD if getattr(parent_pipe, "worker_gone", False) else ERROR)
                    logger.error(f"Inference failed for model {model_name}: {worker_error}")
                    parent_pipe.close()
                    yield from flush(upto=tag_index)  # the held tokens first, as on a timeout (issue #100)
                    yield f"{json.dumps({'error': worker_error})}\n"
                    return

                # Checking if finished inference
                if isinstance(token, tuple):      
                    thread_finished = True
                    # Get the stats from the inference
                    _, prompt_token_count, token_count, prompt_eval, eval = token
                    trace.set_stats(prompt_token_count, token_count, prompt_eval, eval)
                    outcome = outcome_of_final_stats(options, prompt_token_count, token_count, prompt_eval, eval)
                    trace.set_outcome(outcome)

                    # CLose the parent pipe
                    parent_pipe.close()
            
                if not thread_finished:
                    count += 1
                    trace.tokens = count
                    
                    if count == 1:
                        prompt_eval_time = time.time()

                    if think_parser is None:
                        # A lone </think> token is no answer token (it does not count toward the tool-call hold and is not searched for tool calls)
                        parts = [("", token, token != "</think>")]
                    else:
                        thinking_text, answer_text = think_parser.add_content(token)
                        if tools and thinking_text and answer_text:
                            # The thinking goes out now; the answer enters the hold for a tool call
                            parts = [(thinking_text, "", False), ("", answer_text, True)]
                        else:
                            parts = [(thinking_text, answer_text, bool(answer_text))]

                    for thinking_text, text, is_answer_token in parts:
                        if think_parser is not None and not thinking_text and not text:
                            continue  # The parser holds the text back until it can tell a tag from text

                        complete_text += text
                        response_tokens.append((thinking_text, text))

                        if is_answer_token:
                            final_response_tokens.append(text)

                        if not tool_calls:
                            # A token of the thinking phase (no answer token seen yet) goes out live with tools too
                            # (issue #194): every earlier token was sent then, so sent = len(response_tokens) holds
                            thinking_phase = not is_answer_token and not final_response_tokens
                            if len(final_response_tokens) > max_token_to_wait_for_tool_call or not tools or thinking_phase:
                                chunk = cls.format_streaming_chunk(model_name=model_name, token=text, thinking=thinking_text)
                                sent = len(response_tokens)
                                yield f"{json.dumps(chunk)}\n"
                            elif len(final_response_tokens) == max_token_to_wait_for_tool_call:
                                yield from flush()
                            elif is_answer_token and len(final_response_tokens)  < max_token_to_wait_for_tool_call:
                                # Check if tool call founded in th first tokens in the response (a tag in the thinking is no call)
                                tool_calls = "<tool_call>" in text
                                if tool_calls:
                                    tag_index = len(response_tokens) - 1

                if thread_finished and not final_sent:
                    final_sent = True

                    # Final check for tool calls in the complete response
                    if tools:
                        json_tool_calls = get_tool_calls("".join(final_response_tokens), tools)
                        
                        # Last check for non standard <tool_call> token and tools calls only when finished before the wait token time
                        if len(final_response_tokens) < max_token_to_wait_for_tool_call:
                            if not tool_calls and json_tool_calls:
                                tool_calls = True

                    # A <tool_call> tag was seen, so the answer was held back, but no call could be parsed
                    # from it: send the answer as text instead of an empty tool_calls list without content
                    if tools and tool_calls and not json_tool_calls:
                        logger.info(f"Streamed answer of model {model_name} has a <tool_call> tag but no parsable call; sending it as text")
                        tool_calls = False
                        yield from flush()
                    # If tool calls detected, send them as final response
                    elif tools and tool_calls:
                        chunk_tool_call = cls.format_streaming_chunk(model_name=model_name, token=json_tool_calls, tool_calls=tool_calls)
                        yield f"{json.dumps(chunk_tool_call)}\n"
                    elif len(final_response_tokens)  < max_token_to_wait_for_tool_call: 
                        yield from flush(tool_calls=tool_calls)

                    metrics = cls.calculate_durations(start_time, prompt_eval_time)
                    metrics["prompt_tokens"] = prompt_token_count
                    metrics["token_count"] = token_count
                    metrics["prompt_eval"] = prompt_eval 
                    metrics["eval"] = eval
                    metrics["done_reason"] = done_reason_of(outcome)
                    
                    format_data = None
                    if format_spec and complete_text:
                        success, parsed_data, error, cleaned_json = validate_format_response(complete_text, format_spec)
                        if success and parsed_data:
                            format_type = (
                                format_spec.get("type", "") if isinstance(format_spec, dict) 
                                else "json"
                            )
                            format_data = {
                                "format_type": format_type,
                                "parsed": parsed_data,
                                "cleaned_json": cleaned_json
                            }
                    final_chunk = cls.format_streaming_chunk(model_name=model_name, token="", is_final=True, metrics=metrics, format_data=format_data,tool_calls=tool_calls)
                    yield f"{json.dumps(final_chunk)}\n"
                    
        # The generator ends the trace: when the answer is over, or when the server closes it because the client left
        trace.owned_by_stream = True
        return Response(traced_stream(trace, guarded_stream(abort_on_close(generate(), parent_pipe, model_name, trace), model_name, trace)), content_type='application/x-ndjson')
    

    @classmethod
    def handle_complete(cls, model_name, final_prompt, format_spec, tools, enable_thinking, images=None, prompt_cache_file = None, options = None, _trace=None, *, prompt_text):
        """Handle complete non-streaming chat response. A worker timeout raises the worker
        timeout error (issue #46), never the timeout text as the model's answer. ``prompt_text``
        is the rendered chat prompt, as in handle_streaming."""
        trace = _trace if _trace is not None else NULL_TRACE
        
        start_time = time.time()
        prompt_eval_time = None
        thread_finished = False
        prompt_token_count = 0 
        token_count = 0
        prompt_eval = None 
        eval = None
        
        count = 0
        complete_text = ""  # the answer (with thinking on: without the thinking)
        thinking_text = ""
        # Ollama's think-tag parser splits the text into thinking and answer (None with thinking off)
        think_parser = new_thinking_parser(enable_thinking, prompt_text)
    
        # Check if multimodal or text only
        if not images:
            # Send the task of inference to the model
            parent_pipe = variables.worker_manager_rkllm.inference(model_name, final_prompt, prompt_cache_file, options, request_id=trace.id)
        else:
            # Send the task of multimodal inference to the model
            parent_pipe = variables.worker_manager_rkllm.multimodal(model_name, final_prompt, images, prompt_cache_file, options, request_id=trace.id)

        # Get timeout
        timeout = int(rkllama.config.get("model", "max_seconds_waiting_worker_response"))

        while not thread_finished:
            waited = wait_for_worker_message(parent_pipe, timeout, check_ready=True)  # Timeout in seconds
            if waited == WAIT_CLIENT_GONE:
                raise client_left_nonstream_error(parent_pipe, model_name, trace, count, start_time,
                                                  prompt_tokens_of(final_prompt, images))
            if waited == WAIT_MESSAGE:
                token = EndpointHandler.receive_worker_message(parent_pipe)
            else:
                # Abort the current inference
                parent_pipe.request_abort()
                trace.set_outcome(TIMED_OUT)
                trace.tokens = count  # answer tokens read before the timeout, never the timeout itself (issue #44)
                logger.error(f"No response received by the Worker of the model {model_name} in {timeout} seconds.")
                parent_pipe.close()
                raise worker_timeout_error(model_name, timeout)
 
            # Worker reported an error (e.g. prompt longer than the context)
            worker_error = worker_error_message(token)
            if worker_error is not None:
                trace.set_outcome(WORKER_DEAD if getattr(parent_pipe, "worker_gone", False) else ERROR)
                logger.error(f"Inference failed for model {model_name}: {worker_error}")
                parent_pipe.close()
                raise ApiError(500, worker_error)

            # Checking if finished inference
            if isinstance(token, tuple):    
                thread_finished = True
                # Get the stats from the inference
                _, prompt_token_count, token_count, prompt_eval, eval = token
                trace.set_stats(prompt_token_count, token_count, prompt_eval, eval)
                outcome = outcome_of_final_stats(options, prompt_token_count, token_count, prompt_eval, eval)
                trace.set_outcome(outcome)

                # Close the parent pipe
                parent_pipe.close()

                # Exit the loop    
                continue
            
            count += 1
            trace.tokens = count
            if count == 1:
                prompt_eval_time = time.time()

            if think_parser is None:
                complete_text += token
            else:
                thinking_piece, answer_piece = think_parser.add_content(token)
                thinking_text += thinking_piece
                complete_text += answer_piece
        
        metrics = cls.calculate_durations(start_time, prompt_eval_time)
        metrics["prompt_tokens"] = prompt_token_count
        metrics["token_count"] = token_count
        metrics["prompt_eval"] = prompt_eval 
        metrics["eval"] = eval
        metrics["done_reason"] = done_reason_of(outcome)
        
        format_data = None
        tool_calls = None
        tool_call_content = ""
        if tools:
            # Only the answer is searched: a call the model drafts while thinking is not a call
            tool_calls, content_without_calls, used_xml = extract_tool_calls(complete_text, tools)
            # The XML form (Qwen3.5) keeps the text around the parsed blocks; the JSON form keeps
            # today's empty content
            tool_call_content = content_without_calls if used_xml else ""
        if format_spec and complete_text and not tool_calls:
            success, parsed_data, error, cleaned_json = validate_format_response(complete_text, format_spec)
            if success and parsed_data:
                format_type = (
                    format_spec.get("type", "") if isinstance(format_spec, dict) 
                    else "json"
                )
                format_data = {
                    "format_type": format_type,
                    "parsed": parsed_data,
                    "cleaned_json": cleaned_json
                }
        
        if tool_calls:
           format_data = {
                   "format_type" : "json",
                   "parsed": "",
                   "cleaned_json": tool_call_content,
                   "tool_call": tool_calls
           }

        response = cls.format_complete_response(model_name, complete_text, metrics, format_data, thinking=thinking_text)
        return jsonify(response), 200


class GenerateEndpointHandler(EndpointHandler):
    """Handler for /api/generate endpoint requests"""
    
    @staticmethod
    def format_streaming_chunk(model_name, token, is_final=False, metrics=None, format_data=None, thinking=None):
        """Format a streaming chunk for generate endpoint. ``thinking`` is the thinking text of the
        chunk; the field is left out when it is empty (Ollama api/types.go, GenerateResponse.Thinking omitempty)"""
        chunk = {
            "model": model_name,
            "created_at": datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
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
                    "prompt_eval_duration": metrics.get("prompt_eval", 0) if metrics.get("prompt_eval", 0) is not None else 0,
                    "eval_count": metrics.get("token_count", 0) if metrics.get("token_count", 0) is not None else 0,
                    "eval_duration": metrics.get("eval", 0) if metrics.get("eval", 0) is not None else 0
                })

        return chunk
    
    @staticmethod
    def format_complete_response(model_name, complete_text, metrics, format_data=None, thinking=None):
        """Format a complete non-streaming response for generate endpoint. ``thinking`` is the
        thinking text of the answer, left out when empty (Ollama api/types.go, GenerateResponse.Thinking omitempty)"""
        response = {
            "model": model_name,
            "created_at": datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
            "response": complete_text if not (format_data and "cleaned_json" in format_data) 
                       else format_data["cleaned_json"],
            **({"thinking": thinking} if thinking else {}),
            "done_reason": metrics.get("done_reason", "stop"),
            "done": True,
            "total_duration": metrics.get("total", 0)  if metrics.get("total", 0) is not None else 0,
            "load_duration": metrics.get("load", 0)  if metrics.get("load", 0) is not None else 0,
            "prompt_eval_count": metrics.get("prompt_tokens", 0) if metrics.get("prompt_tokens", 0) is not None else 0,
            "prompt_eval_duration": metrics.get("prompt_eval", 0) if metrics.get("prompt_eval", 0) is not None else 0,
            "eval_count": metrics.get("token_count", 0) if metrics.get("token_count", 0) is not None else 0,
            "eval_duration": metrics.get("eval", 0) if metrics.get("eval", 0) is not None else 0,
            "context": []
        }
        
        return response
    
    @classmethod
    @_with_loaded_model("generate")
    def handle_request(cls, model_name, prompt, system="", stream=True, format_spec=None, options=None,enable_thinking=False, images=None, raw=False, _trace=None):
        """Process a generate request with proper format handling. Answers in Ollama's format; the route
        converts a /v1 answer (format_utils.openai_answer). ``raw``: the model gets the prompt as it is."""
        trace = _trace if _trace is not None else NULL_TRACE

        # As Ollama's GenerateHandler: a request without prompt only loads the model (issue #84)
        if not prompt:
            trace.tokens = 0
            trace.set_outcome(FINISHED)
            return jsonify(ollama_empty_answer(model_name, "load")), 200

        messages = [{"role": "user", "content": prompt}]

        if DEBUG_MODE:
            logger.debug(f"GenerateEndpointHandler: processing request for {model_name}")
            logger.debug(f"Format spec: {format_spec}")

        if format_spec and not raw:
            format_instruction = create_format_instruction(format_spec)
            if format_instruction and messages:
                if DEBUG_MODE:
                    logger.debug(f"Adding format instruction to prompt: {format_instruction}")
                messages[0]["content"] += format_instruction

        
        # If Multimodal request, do not use tokenizer
        final_prompt = None
        if not images:    
            # Create the final prompts for token input requests
            if raw:
                final_prompt, prompt_text = cls.raw_prompt_tokens(model_name, prompt), prompt
            else:
                final_prompt, _, prompt_text = cls.prepare_prompt(model_name=model_name, messages=messages, system=system,enable_thinking=enable_thinking, images=images)

            # Reject an over-long prompt before the response starts: a client gets an HTTP error it
            # can show, while an error line inside an already started 200 stream is dropped by some
            # clients (Open WebUI shows an empty answer)
            context_error = cls.prompt_context_error(final_prompt, options,
                                                     variables.worker_manager_rkllm.loaded_context_length(model_name))
            if context_error:
                logger.error(f"Rejected request for model {model_name}: {context_error}")
                raise ApiError(400, context_error, type="invalid_request_error", param="prompt")
        else:
            if DEBUG_MODE:
                logger.debug(f"Multimodal request detected. Skipping tokenization.")

            # Create the final prompt for text only requests
            if raw:
                final_prompt = prompt
            else:
                _ , _, final_prompt = cls.prepare_prompt(model_name=model_name, messages=messages, system=system,enable_thinking=enable_thinking, images=images)
            prompt_text = final_prompt
            
        # Ollama request handling 
        if stream:
            ollama_chunk = cls.handle_streaming(model_name, final_prompt, 
                                       format_spec, enable_thinking, images, None, options, trace, prompt_text=prompt_text) # No cache for generation (it is not a chat conversation)
            # Return Ollama streaming response, or the (response, status) tuple of a client
            # that left before the stream started
            return ollama_chunk
        else:
            ollama_response, code =  cls.handle_complete(model_name, final_prompt, 
                                      format_spec, enable_thinking, images, None, options, trace, prompt_text=prompt_text, raw=raw) # No cache for generation (it is not a chat conversation)

            # Return Ollama response
            return ollama_response, code
        
    
    @classmethod
    def handle_streaming(cls, model_name, final_prompt, format_spec, enable_thinking, images=None, prompt_cache_file = None, options = None, _trace=None, *, prompt_text):
        """Handle streaming generate response. Returns the stream, or a (response, status) tuple
        if the client left before the stream started; raises the worker timeout error
        (ApiError) if the worker sent nothing before the stream started. ``prompt_text`` is the
        rendered chat prompt or the raw prompt (for a text-only request final_prompt holds its tokens; with images
        final_prompt is this same text), as in the chat handler."""
        trace = _trace if _trace is not None else NULL_TRACE

        # Check if multimodal or text only
        if not images:
            # Send the task of inference to the model
            parent_pipe = variables.worker_manager_rkllm.inference(model_name, final_prompt, prompt_cache_file, options, request_id=trace.id)
        else:
            # Send the task of multimodal inference to the model
            parent_pipe = variables.worker_manager_rkllm.multimodal(model_name, final_prompt, images, prompt_cache_file, options, request_id=trace.id)
        
        timeout = int(rkllama.config.get("model", "max_seconds_waiting_worker_response"))

        # Wait for the worker's first message before the response starts (issue #47): a timeout
        # now can still answer an HTTP error, which every client shows. Once the stream has started,
        # a timeout can only end it with an error line. The response headers went out with the first
        # token before too, so clients see no change in timing. A client that leaves during the
        # wait is noticed here (issue #31).
        request_start = time.time()
        first_message, early_response = wait_for_first_message(parent_pipe, model_name, trace, prompt_tokens_of(final_prompt, images))
        if early_response is not None:
            return early_response


        def generate():
            
            count = 0
            start_time = request_start
            pending = [first_message]
            prompt_eval_time = None
            complete_text = ""
            final_sent = False
            prompt_token_count = 0
            token_count = 0
            prompt_eval = None 
            eval = None

            thread_finished = False

            # Ollama's think-tag parser splits the text of each token into thinking and answer
            # (None with thinking off: the token is passed on as it is)
            think_parser = new_thinking_parser(enable_thinking, prompt_text)
  
            while not thread_finished or not final_sent:
                if pending:
                    token = pending.pop()
                elif parent_pipe.poll(timeout):  # Timeout in seconds
                    token = EndpointHandler.receive_worker_message(parent_pipe)

                    # Updating expiration date for the model during token generation to prevent expiration
                    variables.worker_manager_rkllm.update_expiration_date_for_model(model_name)

                else:
                    # Abort the current inference
                    parent_pipe.request_abort()
                    trace.set_outcome(TIMED_OUT)
                    logger.error(f"No response received by the Worker of the model {model_name} in {timeout} seconds.")
                    parent_pipe.close()
                    # The stream has started (status 200 is sent): end it with an error line and no final
                    # chunk, so the client cannot take it for a finished answer (Ollama errors.mdx,
                    # "Errors that occur while streaming")
                    yield f"{json.dumps({'error': worker_timeout_message(model_name, timeout)})}\n"
                    return
               
                # Worker reported an error (e.g. prompt longer than the context): end the stream with it
                worker_error = worker_error_message(token)
                if worker_error is not None:
                    trace.set_outcome(WORKER_DEAD if getattr(parent_pipe, "worker_gone", False) else ERROR)
                    logger.error(f"Inference failed for model {model_name}: {worker_error}")
                    parent_pipe.close()
                    yield f"{json.dumps({'error': worker_error})}\n"
                    return

                # Checking if finished inference
                if isinstance(token, tuple):      
                    thread_finished = True
                    # Get the stats from the inference
                    _, prompt_token_count, token_count, prompt_eval, eval = token
                    trace.set_stats(prompt_token_count, token_count, prompt_eval, eval)
                    outcome = outcome_of_final_stats(options, prompt_token_count, token_count, prompt_eval, eval)
                    trace.set_outcome(outcome)

                    # Close the parent pipe
                    parent_pipe.close()
                
                if not thread_finished:
                    count += 1
                    trace.tokens = count


                    if count == 1:
                        prompt_eval_time = time.time()

                    thinking_text = ""
                    if think_parser is not None:
                        # A chunk goes out for every token, also while the parser holds its text back
                        # (Ollama server/routes.go GenerateHandler; the chat handler skips those)
                        thinking_text, token = think_parser.add_content(token)

                    complete_text += token
                    
                    chunk = cls.format_streaming_chunk(model_name, token, thinking=thinking_text)
                    yield f"{json.dumps(chunk)}\n"
                
                if thread_finished and not final_sent:
                    final_sent = True
                    
                    metrics = cls.calculate_durations(start_time, prompt_eval_time)
                    metrics["prompt_tokens"] = prompt_token_count
                    metrics["token_count"] = token_count
                    metrics["prompt_eval"] = prompt_eval 
                    metrics["eval"] = eval
                    metrics["done_reason"] = done_reason_of(outcome)
                    
                    format_data = None
                    if format_spec and complete_text:
                        success, parsed_data, error, cleaned_json = validate_format_response(complete_text, format_spec)
                        if success and parsed_data:
                            format_type = (
                                format_spec.get("type", "") if isinstance(format_spec, dict) 
                                else "json"
                            )
                            format_data = {
                                "format_type": format_type,
                                "parsed": parsed_data,
                                "cleaned_json": cleaned_json
                            }
                    
                    final_chunk = cls.format_streaming_chunk(model_name, "", True, metrics, format_data)
                    yield f"{json.dumps(final_chunk)}\n"
                
                    
        # The generator ends the trace: when the answer is over, or when the server closes it because the client left
        trace.owned_by_stream = True
        return Response(traced_stream(trace, guarded_stream(abort_on_close(generate(), parent_pipe, model_name, trace), model_name, trace)), content_type='application/x-ndjson')
    
    @classmethod
    def handle_complete(cls, model_name, final_prompt, format_spec, enable_thinking, images=None, prompt_cache_file = None, options = None, _trace=None, *, prompt_text, raw=False):
        """Handle complete generate response. A worker timeout raises the worker timeout
        error (issue #46), never the timeout text as the model's answer. ``prompt_text`` is the
        rendered chat prompt or the raw prompt, as in handle_streaming."""
        trace = _trace if _trace is not None else NULL_TRACE

        start_time = time.time()
        prompt_eval_time = None
        thread_finished = False
        prompt_token_count = 0
        token_count = 0
        prompt_eval = None 
        eval = None
        
        count = 0
        complete_text = ""  # the answer (with thinking on: without the thinking)
        thinking_text = ""
        # Ollama's think-tag parser splits the text into thinking and answer (None with thinking off)
        think_parser = new_thinking_parser(enable_thinking, prompt_text)
        
        # Check if multimodal or text only
        if not images:
            # Send the task of inference to the model
            parent_pipe = variables.worker_manager_rkllm.inference(model_name, final_prompt, prompt_cache_file, options, request_id=trace.id)
        else:
            # Send the task of multimodal inference to the model
            parent_pipe = variables.worker_manager_rkllm.multimodal(model_name, final_prompt, images, prompt_cache_file, options, request_id=trace.id)
        
        # Get timeout 
        timeout = int(rkllama.config.get("model", "max_seconds_waiting_worker_response"))

        while not thread_finished:
            waited = wait_for_worker_message(parent_pipe, timeout, check_ready=True)  # Timeout in seconds
            if waited == WAIT_CLIENT_GONE:
                raise client_left_nonstream_error(parent_pipe, model_name, trace, count, start_time,
                                                  prompt_tokens_of(final_prompt, images))
            if waited == WAIT_MESSAGE:
                token = EndpointHandler.receive_worker_message(parent_pipe)
            else:
                # Abort the current inference
                parent_pipe.request_abort()
                trace.set_outcome(TIMED_OUT)
                trace.tokens = count  # answer tokens read before the timeout, never the timeout itself (issue #44)
                logger.error(f"No response received by the Worker of the model {model_name} in {timeout} seconds.")
                parent_pipe.close()
                raise worker_timeout_error(model_name, timeout)

            # Worker reported an error (e.g. prompt longer than the context)
            worker_error = worker_error_message(token)
            if worker_error is not None:
                trace.set_outcome(WORKER_DEAD if getattr(parent_pipe, "worker_gone", False) else ERROR)
                logger.error(f"Inference failed for model {model_name}: {worker_error}")
                parent_pipe.close()
                raise ApiError(500, worker_error)

            # Checking if finished inference
            if isinstance(token, tuple):  
                thread_finished = True
                # Get the stats from the inference
                _, prompt_token_count, token_count, prompt_eval, eval = token
                trace.set_stats(prompt_token_count, token_count, prompt_eval, eval)
                outcome = outcome_of_final_stats(options, prompt_token_count, token_count, prompt_eval, eval)
                trace.set_outcome(outcome)

                # Close the parent pipe
                parent_pipe.close()
                
                # Exit the loop
                continue
            
            count += 1
            trace.tokens = count
            if count == 1:
                prompt_eval_time = time.time()

            if think_parser is None:
                complete_text += token
            else:
                thinking_piece, answer_piece = think_parser.add_content(token)
                thinking_text += thinking_piece
                complete_text += answer_piece
        
        metrics = cls.calculate_durations(start_time, prompt_eval_time)
        metrics["prompt_tokens"] = prompt_token_count
        metrics["token_count"] = token_count
        metrics["prompt_eval"] = prompt_eval 
        metrics["eval"] = eval
        metrics["done_reason"] = done_reason_of(outcome)
        
        format_data = None
        if format_spec and complete_text:
            if DEBUG_MODE:
                logger.debug(f"Validating format for complete text: {complete_text[:300]}...")
                if isinstance(format_spec, str):
                    logger.debug(f"Format is string type: {format_spec}")
            
            success, parsed_data, error, cleaned_json = validate_format_response(complete_text, format_spec)
            
            if not success and isinstance(format_spec, str) and format_spec.lower() == 'json':
                if DEBUG_MODE:
                    logger.debug("Simple JSON format validation failed, attempting additional extraction")
                
                json_pattern = r'\{[\s\S]*?\}'
                matches = re.findall(json_pattern, complete_text)
                
                for match in matches:
                    try:
                        fixed = match.replace("'", '"')
                        fixed = re.sub(r'(\w+):', r'"\1":', fixed)
                        test_parsed = json.loads(fixed)
                        success, parsed_data, error, cleaned_json = True, test_parsed, None, fixed
                        if DEBUG_MODE:
                            logger.debug(f"Extracted valid JSON using additional methods: {cleaned_json}")
                        break
                    except:
                        continue
            
            elif not success and isinstance(format_spec, dict) and format_spec.get('type') == 'object':
                if DEBUG_MODE:
                    logger.debug(f"Initial validation failed: {error}. Trying to fix JSON...")
                
                json_pattern = r'\{[\s\S]*?\}'
                matches = re.findall(json_pattern, complete_text)
                
                for match in matches:
                    fixed = match.replace("'", '"')
                    fixed = re.sub(r'(\w+):', r'"\1":', fixed)
                    
                    try:
                        test_parsed = json.loads(fixed)
                        required_fields = format_spec.get('required', [])
                        has_required = all(field in test_parsed for field in required_fields)
                        
                        if has_required:
                            success, parsed_data, error, cleaned_json = validate_format_response(fixed, format_spec)
                            if success:
                                if DEBUG_MODE:
                                    logger.debug(f"Fixed JSON validation succeeded: {cleaned_json}")
                                break
                    except:
                        continue
            
            if DEBUG_MODE:
                logger.debug(f"Format validation result: success={success}, error={error}")
                if cleaned_json and success:
                    logger.debug(f"Cleaned JSON: {cleaned_json}")
                elif not success:
                    logger.debug(f"JSON validation failed, response will not include parsed data")
            
            if success and parsed_data:
                if isinstance(format_spec, str):
                    format_type = format_spec
                else:
                    format_type = format_spec.get("type", "json") if isinstance(format_spec, dict) else "json"
                
                format_data = {
                    "format_type": format_type,
                    "parsed": parsed_data,
                    "cleaned_json": cleaned_json
                }

        response = cls.format_complete_response(model_name, complete_text, metrics, format_data, thinking=thinking_text)
        if raw:
            del response["context"]     # as Ollama's raw mode (docs/api.md)
        
        if DEBUG_MODE and format_data:
            logger.debug(f"Created formatted response with JSON content")
            
        return jsonify(response), 200



class EmbedEndpointHandler(EndpointHandler):
    """Handler for /api/embed endpoint requests"""
    
    @staticmethod
    def format_complete_response(model_name, complete_embedding, metrics, format_data=None):
        """Format a complete non-streaming response for generate endpoint"""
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
    def handle_request(cls, model_name, input_text, truncate=True, keep_alive=None, options=None, dimensions=0, _trace=None):
        """Process a generate request with proper format handling. Answers in the format of
        /api/embed; the route converts the answer for /v1 (format_utils.handle_ollama_embedding_response)
        and for the legacy /api/embeddings (to_legacy in server.py)."""
        trace = _trace if _trace is not None else NULL_TRACE

        if DEBUG_MODE:
            logger.debug(f"EmbedEndpointHandler: processing request for {model_name}")

        # Ollama request handling
        ollama_response, code =  cls.handle_complete(model_name, input_text, options, trace, truncate, dimensions)

        # Return Ollama response
        return ollama_response, code
    
    
    @classmethod
    def handle_complete(cls, model_name, input_text, options, _trace=None, truncate=True, dimensions=0):
        """Handle complete embedding response. A timeout on any input fails the whole
        request with the worker timeout error (issue #43): no empty or partial list of
        vectors, and the inputs after it are not sent. The same holds for an input that is
        too long with truncate off, for a worker error (issue #48), and for more
        ``dimensions`` than the vector has (issue #113). Each failure is raised as ApiError.

        ``dimensions`` above 0 and below the length of the vector cuts each vector to its first
        ``dimensions`` values and scales the result to an L2 norm of 1. Any other accepted value
        keeps the full vector unscaled."""
        trace = _trace if _trace is not None else NULL_TRACE

        # As Ollama's EmbedHandler: a request without text only loads the model (issue #89)
        if not input_text:
            trace.tokens = 0
            trace.set_outcome(FINISHED)
            return jsonify({"model": model_name, "embeddings": []}), 200

        start_time = time.time()
        prompt_eval_time = None
        
        # Define a list of inputs to manage request for input text and list of inputs texts to embedd
        all_inputs = []
        all_embeddings = []

        # Check the type of input
        if isinstance(input_text, list):
            all_inputs.extend(input_text)
        else:
            all_inputs.append(input_text)   

        # Fit every input to the context before the first one is sent (issue #48): an input the
        # runtime rejects must never get a vector, and truncate off fails the whole request
        context_length = variables.worker_manager_rkllm.loaded_context_length(model_name)
        tokenizer = None
        if context_length is not None:
            try:
                tokenizer = cls.get_tokenizer(model_name)
            except Exception as e:
                logger.warning(f"No tokenizer for model {model_name} ({e}): embedding inputs are sent without a length check")
        fitted_inputs = []
        for text in all_inputs:
            text, too_long = fit_embed_input(text, tokenizer, context_length, truncate)
            if too_long:
                trace.set_outcome(ERROR)
                logger.error(f"Rejected embedding request for model {model_name}: {too_long}")
                raise ApiError(400, too_long, type="invalid_request_error", param="input")
            fitted_inputs.append(text)
        all_inputs = fitted_inputs

        # Initialize metricts
        total_tokens=0

        # Loop over each input
        for input in all_inputs:
            
            # Send the task of embedding to the model
            parent_pipe = variables.worker_manager_rkllm.embedding(model_name, input, None, options, request_id=trace.id)

            # Get timeout
            timeout = int(rkllama.config.get("model", "max_seconds_waiting_worker_response"))

            # Wait for the last_embedding hidden layer return
            if parent_pipe.poll(timeout):  # Timeout in seconds
                try:
                    last_embeddings = parent_pipe.recv()
                except (EOFError, OSError) as e:
                    trace.set_outcome(WORKER_DEAD)
                    raise ApiError(500, str(e)) from e
            else:
                # Abort the current inference
                parent_pipe.request_abort()
                trace.set_outcome(TIMED_OUT)
                trace.tokens = total_tokens  # input tokens of the entries embedded before the timeout, never the timeout itself (issue #44)
                logger.error(f"No response received by the Worker of the model {model_name} in {timeout} seconds.")
                parent_pipe.close()
                raise worker_timeout_error(model_name, timeout)

            # Close the parent pipe
            parent_pipe.close()

            # The worker produced no vector for this input (issue #48): fail the whole request
            worker_error = worker_error_message(last_embeddings)
            if worker_error is not None:
                trace.set_outcome(ERROR)
                logger.error(f"Embedding failed for model {model_name}: {worker_error}")
                raise ApiError(500, worker_error)

            embedding = last_embeddings["embedding"].tolist()
            # As Ollama's EmbedHandler, but without its check of the sizes a model was trained for, and a full
            # vector stays unscaled (issue #113)
            if dimensions > len(embedding):
                too_many = f"dimensions {dimensions} exceeds embedding length {len(embedding)}"
                trace.set_outcome(ERROR)
                logger.error(f"Rejected embedding request for model {model_name}: {too_many}")
                raise ApiError(400, too_many, type="invalid_request_error", param="dimensions")
            if 0 < dimensions < len(embedding):
                embedding = embedding[:dimensions]
                # The floor is that of Ollama's normalize (server/routes.go)
                norm = max(sum(value * value for value in embedding) ** 0.5, 1e-12)
                embedding = [value / norm for value in embedding]

            # Add the embedding to the list of result
            all_embeddings.append(embedding)
        
            # Increase the number of tokens
            total_tokens= total_tokens + last_embeddings["num_tokens"]
            
        trace.tokens = total_tokens
        trace.set_outcome(FINISHED)

        # Calculate metrics
        metrics = cls.calculate_durations(start_time, prompt_eval_time)
        metrics["prompt_tokens"] = total_tokens
            
        # Format response
        response = cls.format_complete_response(model_name, all_embeddings, metrics, None)
        
        # Return response
        return jsonify(response), 200
    

class GenerateImageEndpointHandler(EndpointHandler):
    """Handler for v1/images/generations endpoint requests"""
    
    @staticmethod
    def format_complete_response(image_list, model_name, model_dir, output_format, response_format, metrics):
        """Format a complete non-streaming response for generate endpoint"""

        # Construct the default base64 response format
        data = [{"b64_json": get_base64_image_from_pil(img, output_format)} for img in image_list]

        if response_format == "url":
            # Construct the output dir for images
            output_dir = f"{model_dir}/images"

            # Construct the url response format
            data = [{"url": get_url_image_from_pil(img, model_name, output_dir, output_format)} for img in image_list]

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
    def handle_request(cls,  model_name, prompt, stream, size, response_format, output_format, num_images, seed, num_inference_steps, guidance_scale):
        """Process a generate request with proper format handling"""

        if DEBUG_MODE:
            logger.debug(f"GenerateImageEndpointHandler: processing request for {model_name}")
        
        # Check if streaming or not
        if not stream:
            # Ollama request handling 
            ollama_response, code =  cls.handle_complete(model_name, prompt, size, response_format, output_format, num_images, seed, num_inference_steps, guidance_scale)
        
            # Return Ollama response
            return ollama_response, code
        else:
            # Streaming not supported for image generation
            return Response("Streaming not supported yet for image generation", status=400)
        
    
    @classmethod
    def handle_complete(cls, model_name, prompt, size, response_format, output_format, num_images, seed, num_inference_steps, guidance_scale):
        """Handle complete generate image response"""


        start_time = time.time()
        prompt_eval_time = None
        
        # Use config for models path
        model_dir = os.path.join(rkllama.config.get_path("models"), model_name)

        # Send the task of generate image to the model
        image_list = variables.worker_manager_rkllm.generate_image(model_name, model_dir, prompt, size, num_images, seed, num_inference_steps, guidance_scale)
        
        # Calculate metrics
        metrics = cls.calculate_durations(start_time, prompt_eval_time)
        
        # Format response
        response = cls.format_complete_response(image_list, model_name, model_dir, output_format, response_format, metrics)

        # Return response
        return jsonify(response), 200
    


class GenerateSpeechEndpointHandler(EndpointHandler):
    """Handler for v1/audio/speech endpoint requests"""
    
    @staticmethod
    def format_complete_response(audio, model_name, model_dir, output_format, response_format, metrics):
        """Format a complete non-streaming response for generate endpoint"""

        # Construct the default base64 response format
        data = [{"b64_json": get_base64_image_from_pil(img, output_format)} for img in image_list]

        if response_format == "url":
            # Construct the output dir for images
            output_dir = f"{model_dir}/images"

            # Construct the url response format
            data = [{"url": get_url_image_from_pil(img, model_name, output_dir, output_format)} for img in image_list]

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
    def handle_request(cls, model_name,input,voice,response_format,stream_format,speed):
        """Process a generate request with proper format handling"""
        
        def stream_bytes(data: bytes, chunk_size: int = 1024): # 1024 CHunk sizes
            for i in range(0, len(data), chunk_size):
                yield data[i:i + chunk_size]

        if DEBUG_MODE:
            logger.debug(f"GenerateSpeechEndpointHandler: processing request for {model_name}")
        
        # Check if streaming or not
        if stream_format == "sse":

            # Streaming not supported yet for audio generation
            return Response("Streaming not supported yet for audio generation", status=400)
        

        else:
            # Audio output 
            audio_bytes, media_type =  cls.handle_complete(model_name,input,voice,response_format,stream_format,speed)
        
            # COnstruct the response
            response = Response(
                response=stream_bytes(audio_bytes),
                mimetype=media_type
            )

            # Set the headers
            response.headers["Content-Length"] = str(len(audio_bytes))
            response.headers["Accept-Ranges"] = "bytes"
            
            # Return response
            return response
    
    @classmethod
    def handle_complete(cls, model_name,input,voice,response_format,stream_format,speed):
        """Handle complete generate speech response"""

        # Use config for models path
        model_dir = os.path.join(rkllama.config.get_path("models"), model_name)

        # Send the task of generate speech to the model
        audio = rknn_task_result(model_name, lambda: variables.worker_manager_rkllm.generate_speech(
            model_name, model_dir, input,voice,response_format,stream_format,speed))
        
        # Return the audio
        return audio
    


class GenerateTranscriptionsEndpointHandler(EndpointHandler):
    """Handler for v1/audio/transcriptions endpoint requests"""
    
    @staticmethod
    def format_complete_response(text, response_format):
        """Format a complete non-streaming response for generate endpoint"""

        response ={
            "text": text,
            "usage": {
                "type": "tokens",
                "input_tokens": 0,
                "input_token_details": {
                "text_tokens": 0,
                "audio_tokens": 0
                },
                "output_tokens": 0,
                "total_tokens": 0
            }
        }
        
        return response
    
    @classmethod
    def handle_request(cls, model_name,file, language, response_format, stream):
        """Process a generate request with proper format handling"""
        
        if DEBUG_MODE:
            logger.debug(f"GenerateTranscriptionsEndpointHandler: processing request for {model_name}")
        
        # Check if streaming or not
        if stream:

            # Streaming not supported yet for audio generation
            return Response("Streaming not supported yet for audio transcription", status=400)
        

        else:
            # Transcription output 
            transcription_text =  cls.handle_complete(model_name,file, language, response_format)
        
            # Return response
            return cls.format_complete_response(transcription_text, response_format)
    
    @classmethod
    def handle_complete(cls, model_name,file, language, response_format):
        """Handle complete generate transcription response"""

        # Use config for models path
        model_dir = os.path.join(rkllama.config.get_path("models"), model_name)

        # Send the task of generate transcription to the model
        transcription_text = rknn_task_result(model_name, lambda: variables.worker_manager_rkllm.generate_transcription(
            model_name, model_dir, file, language, response_format))

        # Return the transcription text
        return transcription_text
    

class GenerateTranslationsEndpointHandler(EndpointHandler):
    """Handler for v1/audio/translations endpoint requests"""
    
    @staticmethod
    def format_complete_response(text, response_format):
        """Format a complete non-streaming response for generate endpoint"""

        response ={
            "text": text,
        }
        
        return response
    
    @classmethod
    def handle_request(cls, model_name,file, language, response_format):
        """Process a generate request with proper format handling"""
        
        if DEBUG_MODE:
            logger.debug(f"GenerateTranslationsEndpointHandler: processing request for {model_name}")
        
        # Translation output 
        translation_text =  cls.handle_complete(model_name,file, language, response_format)
    
        # Return response
        return cls.format_complete_response(translation_text, response_format)
    
    @classmethod
    def handle_complete(cls, model_name,file, language, response_format):
        """Handle complete generate translation response"""

        # Use config for models path
        model_dir = os.path.join(rkllama.config.get_path("models"), model_name)

        # Send the task of generate translation to the model
        translation_text = rknn_task_result(model_name, lambda: variables.worker_manager_rkllm.generate_translation(
            model_name, model_dir, file, language, response_format))
        
        # Return the translation text
        return translation_text
