import contextvars
import functools
import json
import time
import datetime
import logging
import hashlib
import base64
import os
import shutil
import socket
import tempfile
import rkllama.api.variables as variables
from .worker import worker_error_message, WORKER_TASK_ERROR
from transformers import AutoTokenizer, PreTrainedTokenizerFast
from transformers.utils import cached_file
from flask import jsonify, Response
from .format_utils import create_format_instruction, validate_format_response, get_tool_calls, extract_tool_calls, get_base64_image_from_pil, get_url_image_from_pil, new_thinking_parser, ollama_empty_answer
from .model_utils import get_property_modelfile, context_length_from_options, prompt_too_long_message
from .worker import ModelSlotsBusy
from .parsers import new_answer_parser, log_parser_selection, ParserError
from .errors import ApiError, OLLAMA, INTERNAL_ERROR_MESSAGE
from .request_log import (RequestTrace, NULL_TRACE, traced_stream, outcome_of_final_stats, done_reason_of,
                          TIMED_OUT, WORKER_DEAD, ERROR, FINISHED, CLIENT_GONE)
import rkllama.config

DEBUG_MODE = rkllama.config.is_debug_mode()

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


def worker_timeout_error(model_name, timeout):
    """Returns the error, and the caller raises it.

    ``x-should-retry: false`` stops the automatic retries of the OpenAI Python SDK, which retries each
    5xx (openai-python 3.76.1, _base_client.py, _should_retry). The worker can still be busy with the
    run after the timeout, so a retry waits behind it: with RKLLM runtime 1.3.1 on RK3588,
    rkllm_abort does not cut a prefill short."""
    return ApiError(WORKER_TIMEOUT_STATUS, worker_timeout_message(model_name, timeout),
                    code="timeout", headers={"x-should-retry": "false"})


def rknn_task_result(model_name, run):
    """Call ``run``, which raises like WorkerManager._run_rknn_task or run_rknn_process, and raise its
    failures as ApiError: a timeout as worker_timeout_error, the others as a 500."""
    try:
        return run()
    except TimeoutError as e:
        raise worker_timeout_error(model_name, int(rkllama.config.get("model", "max_seconds_waiting_worker_response"))) from e
    except RuntimeError as e:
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


# The longest time in seconds between two checks of the client socket in wait_for_worker_message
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


PREFILL_DROP_UNLOAD_REASON = "prefill drop"

# The prefill drop of the current request: _with_loaded_model sets an empty dict, note_prefill_drop
# fills it. A context variable, because parallel requests run in threads of one process
_prefill_drop = contextvars.ContextVar("prefill_drop", default=None)


def prompt_tokens_of(final_prompt, images):
    """The token count of a chat or generate prompt. None for a request with images, because its
    final_prompt is a text and not a list of tokens."""
    return None if images else len(final_prompt)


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
    if isinstance(system, list):
        system = "\n\n".join(str(part["text"]) for part in system if isinstance(part, dict) and part.get("text"))
    if not messages:
        return [{"role": "user", "content": system or ""}]
    if not system:
        return messages
    content = messages[0].get("content") or ""
    if isinstance(content, list):
        content = [{"type": "text", "text": f"{system}\n"}] + content
    else:
        content = f"{system}\n{content}"
    return [{**messages[0], "content": content}] + messages[1:]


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

    The wrapper takes three more keyword arguments from the route. The handler does not get them:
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


class RequestWrapper:
    def __init__(self, json_data, path="/"):
        self.json = json_data
        self.path = path


class EndpointHandler:
    @staticmethod
    def prompt_context_error(prompt_tokens, options, loaded_context_length=None):
        """The error text if the prompt has more tokens than the context length, else None. RKLLM.run
        makes the same check, but only when the task runs.

        rkllm_init fixes the context length when the model loads, so ``loaded_context_length`` wins
        over a larger or smaller num_ctx of ``options``. None means that the length is not known. Then
        the num_ctx of ``options`` counts, or its default."""
        max_context = loaded_context_length
        if max_context is None:
            try:
                max_context = context_length_from_options(options)
            except (TypeError, ValueError):
                return None
        if len(prompt_tokens) <= max_context:
            return None
        return prompt_too_long_message(len(prompt_tokens), max_context)

    @staticmethod
    def limit_to_free_context(options, prompt_tokens, loaded_context_length=None):
        """``options`` with a max_new_tokens that is at most the context length minus the tokens of the
        prompt. A negative value means no limit and gives the same value (Ollama llm/llama_server.go,
        noShiftNumPredict). 0 does the same, because the runtime has no limit of 0: for 0 or less it
        uses the limit of the model load (rkllm.h, RKLLMInferParam). For this reason, the result is at
        least 1, also for a prompt that fills the context.

        ``prompt_tokens`` is None for a request with images (prompt_tokens_of), and then the limit is
        the whole context. For ``loaded_context_length`` see prompt_context_error."""
        options = dict(options or {})
        context_length = loaded_context_length if loaded_context_length is not None else context_length_from_options(options)
        free = max(context_length - (prompt_tokens or 0), 1)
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
    def prepare_prompt(model_name, messages, system="", tools=None, enable_thinking=False, images= None):
        """Returns (token ids, name of the prompt cache file, rendered text). Raises ApiError 500 with the
        text of the chat template if the template refuses the messages."""

        tokenizer = EndpointHandler.get_tokenizer(model_name)
        render = functools.partial(tokenizer.apply_chat_template, tools=tools, tokenize=False,
                                   add_generation_prompt=True, enable_thinking=enable_thinking)

        if images:
            messages = EndpointHandler.add_image_tag_to_last_user_message(messages, len(images))

        chat = prompt_messages = messages
        # The route takes the system messages out of the list. If `system` is empty too, the chat has only
        # an empty system message
        if system or not messages:
            chat = prompt_messages = [{"role": "system", "content": system or ""}] + messages
            if refuses_system_role(render):
                logger.debug(f"The chat template of model {model_name} refuses the system role. The system "
                             f"prompt goes in front of the next message")
                prompt_messages = system_in_next_message(system, messages)

        # A client sends the reasoning of an earlier answer back as thinking (Ollama api/types.go,
        # Message). The chat template of Qwen3.5 reads it as reasoning_content (chat_template.jinja)
        prompt_messages = [{**message, "reasoning_content": message["thinking"]}
                           if message.get("role") == "assistant" and message.get("thinking")
                           and not message.get("reasoning_content") else message
                           for message in prompt_messages]

        try:
            final_prompt = render(prompt_messages)
        except Exception as e:
            if not is_template_refusal(e):
                raise
            message = f"The chat template of model '{model_name}' refused the request: {e}"
            logger.error(message)
            raise ApiError(500, message) from e
        logger.debug(f"Chat Template generated:\n{final_prompt}")

        tokenized = tokenizer(
            final_prompt,
            add_special_tokens=False,
        )["input_ids"]

        # Not from prompt_messages: the name does not cover the text of an assistant message, and the system
        # prompt can be in one
        prompt_cache_file = EndpointHandler.build_prompt_chat_session_file_id(chat)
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
    def add_image_tag_to_last_user_message(messages, num_images = 1):
        for msg in reversed(messages):
            if msg.get("role") == "user":
                msg["content"] = f"{'<image>'*num_images}{msg['content']}"
                return messages
        return messages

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
                    os.rename(complete, local_tokenizer_path)
            except Exception as e:
                logger.warning(f"The tokenizer of model {model_name} could not be saved: {e}")

        else:     
            logger.debug("Local Tokenizer found! Using it...")
            tokenizer = load_tokenizer_as_data(model_name, local_tokenizer_path)

        log_parser_selection(model_name)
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

        base_string = "|".join(parts)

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


def _set_id_and_index(tool_calls):
    """Gives each call of an answer an ``id`` and its ``function.index`` in place (Ollama
    server/routes.go, toolCallId, and tools/tools.go, Parser). ``function`` can hold an index that the
    model wrote."""
    for index, call in enumerate(tool_calls):
        call["id"] = f"call_{os.urandom(4).hex()}"
        call["function"]["index"] = index


class ChatEndpointHandler(EndpointHandler):
    @staticmethod
    def format_streaming_chunk(model_name, token, is_final=False, metrics=None, tool_calls=None, thinking=None):
        """One line of a streamed answer. With ``tool_calls``, ``token`` is the list of the calls and
        not a text, except in the final chunk, which ignores ``token``. ``thinking`` is left out if it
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
            chunk["message"]["content"] = ""
            if not is_final:
               chunk["message"]["tool_calls"] = token
            
        
        if is_final:
            # Also after a tool call (Ollama server/routes.go, ChatHandler). Only /v1 turns stop into
            # tool_calls (_finish_reason_after_tool_call)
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
        """If ``format_data`` has cleaned_json, it replaces ``complete_text`` as the content: the text
        beside the tool calls, which is empty if all calls have the JSON form. ``thinking`` is left out
        if it is empty (Ollama api/types.go, Message.Thinking, omitempty)."""
        response = {
            "model": model_name,
            "created_at": _utc_now(),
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
        """If ``messages`` is None, only load the model (Ollama server/routes.go, ChatHandler). An
        empty list is a normal request: the route takes the system messages out of the list, so a
        request with only system messages gives one."""
        trace = _trace if _trace is not None else NULL_TRACE

        if messages is None:
            trace.tokens = 0
            trace.set_outcome(FINISHED)
            return jsonify(ollama_empty_answer(model_name, "load", is_chat=True)), 200

        if format_spec:
            format_instruction = create_format_instruction(format_spec)
            if format_instruction:
                for i in range(len(messages) - 1, -1, -1):
                    if messages[i]["role"] == "user":
                        if isinstance(messages[i]["content"], list):
                            messages[i]["content"].append({"type": "text", "text": format_instruction})
                        else:
                            messages[i]["content"] += format_instruction
                        break
        
        
        final_prompt = None
        prompt_cache_file = None
        if not images:    
            final_prompt, prompt_cache_file, prompt_text = cls.prepare_prompt(model_name, messages, system, tools, enable_thinking, images)

            # Before the response starts, so the client gets an HTTP 400. For an error line in a
            # started stream, Open WebUI 0.13.3 shows an empty answer
            context_error = cls.prompt_context_error(final_prompt, options,
                                                     variables.worker_manager_rkllm.loaded_context_length(model_name))
            if context_error:
                logger.error(f"Rejected request for model {model_name}: {context_error}")
                raise ApiError(400, context_error, type="invalid_request_error", param="messages")
        
        else:
            if DEBUG_MODE:
                logger.debug("Multimodal request: the prompt goes to the runtime as text, without a context length check.")
            
            # The runtime gets a prompt with images as text. Neither this handler nor RKLLM.run
            # compares its length with the context length
            _ , prompt_cache_file , final_prompt = cls.prepare_prompt(model_name, messages, system, tools, enable_thinking, images)
            prompt_text = final_prompt

        options = cls.limit_to_free_context(options, prompt_tokens_of(final_prompt, images),
                                            variables.worker_manager_rkllm.loaded_context_length(model_name))
        
        if stream:
            ollama_chunk = cls.handle_streaming(model_name, final_prompt, 
                                      tools, enable_thinking, images, prompt_cache_file, options, trace, prompt_text=prompt_text)
            return ollama_chunk
        else:
            ollama_response, code =  cls.handle_complete(model_name, final_prompt, 
                                     format_spec, tools, enable_thinking,images, prompt_cache_file, options, trace, prompt_text=prompt_text)

            return ollama_response, code

            
    @classmethod
    def handle_streaming(cls, model_name, final_prompt, tools, enable_thinking, images=None, prompt_cache_file = None, options = None, _trace=None, *, prompt_text):
        """Returns the streamed Response, or a (response, status) tuple if the client left before the
        first message of the worker. Raises the worker timeout error if that message does not come in
        time, and ApiError 500 if it is a worker error. For a model with an answer parser (parsers.py),
        each error before the first line raises, also a tool call that cannot be parsed.

        ``prompt_text`` is the rendered prompt. ``final_prompt`` holds its tokens, or the same text for
        a request with images. With thinking on and without an answer parser, the end of ``prompt_text``
        decides whether the answer starts as thinking (new_thinking_parser)."""
        trace = _trace if _trace is not None else NULL_TRACE
        answer_parser = new_answer_parser(model_name, tools, enable_thinking)

        if not images:
            parent_pipe = variables.worker_manager_rkllm.inference(model_name, final_prompt, prompt_cache_file, options, request_id=trace.id)
        else:
            parent_pipe = variables.worker_manager_rkllm.multimodal(model_name, final_prompt, images, prompt_cache_file, options, request_id=trace.id)
        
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

            # With tools, the answer tokens before this count are held back and searched for a
            # <tool_call> tag. If the count is reached without one, the answer goes out as text, also
            # with a later tag
            max_token_to_wait_for_tool_call = 100 if tools else 1
            tool_calls = False
            tag_index = None
            
            # Only the stream of a model with a parser runs to its first line before the response starts
            status_open = answer_parser is not None
            think_parser = new_thinking_parser(enable_thinking, prompt_text)
            response_tokens = [] # (thinking, answer) pairs for the client
            final_response_tokens = [] # The answer texts. They count for the hold
            sent = 0 # How many of response_tokens are sent

            def flush(tool_calls=None, upto=None):
                # Send each pair that is not sent yet. With ``upto``, only those before that index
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
                elif parent_pipe.poll(timeout):
                    token = EndpointHandler.receive_worker_message(parent_pipe)

                    variables.worker_manager_rkllm.update_expiration_date_for_model(model_name)

                else:
                    parent_pipe.request_abort()
                    trace.set_outcome(TIMED_OUT)
                    logger.error(f"No response received by the Worker of the model {model_name} in {timeout} seconds.")
                    parent_pipe.close()
                    # After the first line, the status 200 can no longer change, so the stream ends with an error line and no
                    # final chunk (Ollama docs/api/errors.mdx, "Errors that occur while streaming").
                    # The held pairs go out first, but not the one with the <tool_call> tag and those
                    # after it
                    yield from flush(upto=tag_index)
                    yield error_line(worker_timeout_error(model_name, timeout), status_open)
                    return

                worker_error = worker_error_message(token)
                if worker_error is not None:
                    trace.set_outcome(WORKER_DEAD if getattr(parent_pipe, "worker_gone", False) else ERROR)
                    logger.error(f"Inference failed for model {model_name}: {worker_error}")
                    parent_pipe.close()
                    yield from flush(upto=tag_index)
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

                    if answer_parser is not None:
                        try:
                            text, thinking_text, calls = parse_piece(answer_parser, token, parent_pipe, model_name, trace)
                        except ApiError as e:
                            yield error_line(e, status_open)
                            return
                        if text or thinking_text or calls:
                            chunk = cls.format_streaming_chunk(model_name=model_name, token=text, thinking=thinking_text)
                            if calls:
                                # Also without tools in the request (Ollama server/routes.go, ChatHandler)
                                chunk["message"]["tool_calls"] = calls
                            status_open = False
                            yield f"{json.dumps(chunk)}\n"
                        continue

                    if think_parser is None:
                        # A lone </think> does not count for the hold, and is not searched for calls
                        parts = [("", token, token != "</think>")]
                    else:
                        thinking_text, answer_text = think_parser.add_content(token)
                        if tools and thinking_text and answer_text:
                            # The thinking goes out now, and the answer enters the hold
                            parts = [(thinking_text, "", False), ("", answer_text, True)]
                        else:
                            parts = [(thinking_text, answer_text, bool(answer_text))]

                    for thinking_text, text, is_answer_token in parts:
                        if think_parser is not None and not thinking_text and not text:
                            # For example a think tag, the whitespace after it, or a possible part of a
                            # tag. Ollama sends no chunk either (server/routes.go, ChatHandler)
                            continue

                        response_tokens.append((thinking_text, text))

                        if is_answer_token:
                            final_response_tokens.append(text)

                        if not tool_calls:
                            # The thinking is not held back, also with tools: it can be long, and in a
                            # started stream the server notices a client that left only at a write
                            thinking_phase = not is_answer_token and not final_response_tokens
                            if len(final_response_tokens) > max_token_to_wait_for_tool_call or not tools or thinking_phase:
                                chunk = cls.format_streaming_chunk(model_name=model_name, token=text, thinking=thinking_text)
                                # Each earlier pair is already sent here
                                sent = len(response_tokens)
                                yield f"{json.dumps(chunk)}\n"
                            elif len(final_response_tokens) == max_token_to_wait_for_tool_call:
                                yield from flush()
                            elif is_answer_token and len(final_response_tokens)  < max_token_to_wait_for_tool_call:
                                # Finds the tag only if one answer text holds all of it. The think-tag parser
                                # can join tokens
                                tool_calls = "<tool_call>" in text
                                if tool_calls:
                                    tag_index = len(response_tokens) - 1

                if thread_finished and not final_sent:
                    final_sent = True

                    log_unsent(answer_parser, model_name, trace)
                    if tools and answer_parser is None:
                        json_tool_calls = get_tool_calls("".join(final_response_tokens), tools)
                        
                        # If the whole answer is still held, it can become a call without a tag, or
                        # with a tag that was split over several tokens
                        if len(final_response_tokens) < max_token_to_wait_for_tool_call:
                            if not tool_calls and json_tool_calls:
                                tool_calls = True

                    if tools and tool_calls and not json_tool_calls:
                        logger.info(f"Streamed answer of model {model_name} has a <tool_call> tag but no parsable call; sending it as text")
                        tool_calls = False
                        yield from flush()
                    elif tools and tool_calls:
                        _set_id_and_index(json_tool_calls)
                        # The held text beside the calls is dropped
                        chunk_tool_call = cls.format_streaming_chunk(model_name=model_name, token=json_tool_calls, tool_calls=tool_calls)
                        yield f"{json.dumps(chunk_tool_call)}\n"
                    elif len(final_response_tokens)  < max_token_to_wait_for_tool_call: 
                        yield from flush(tool_calls=tool_calls)

                    metrics = cls.calculate_durations(trace)
                    metrics["prompt_tokens"] = prompt_token_count
                    metrics["token_count"] = token_count
                    metrics["prompt_eval"] = prompt_eval 
                    metrics["eval"] = eval
                    metrics["done_reason"] = done_reason_of(outcome)
                    
                    final_chunk = cls.format_streaming_chunk(model_name=model_name, token="", is_final=True, metrics=metrics, tool_calls=tool_calls)
                    yield f"{json.dumps(final_chunk)}\n"
                    
        stream = abort_on_close(generate(), parent_pipe, model_name, trace)
        if answer_parser is not None:
            stream = started(stream)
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
        think_parser = new_thinking_parser(enable_thinking, prompt_text)
        answer_parser = new_answer_parser(model_name, tools, enable_thinking)
        parsed_calls = []
    
        if not images:
            parent_pipe = variables.worker_manager_rkllm.inference(model_name, final_prompt, prompt_cache_file, options, request_id=trace.id)
        else:
            parent_pipe = variables.worker_manager_rkllm.multimodal(model_name, final_prompt, images, prompt_cache_file, options, request_id=trace.id)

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
                text, thinking_piece, calls = parse_piece(answer_parser, token, parent_pipe, model_name, trace)
                complete_text += text
                thinking_text += thinking_piece
                parsed_calls += calls
            elif think_parser is None:
                complete_text += token
            else:
                thinking_piece, answer_piece = think_parser.add_content(token)
                thinking_text += thinking_piece
                complete_text += answer_piece
        
        log_unsent(answer_parser, model_name, trace)
        metrics = cls.calculate_durations(trace)
        metrics["prompt_tokens"] = prompt_token_count
        metrics["token_count"] = token_count
        metrics["prompt_eval"] = prompt_eval 
        metrics["eval"] = eval
        metrics["done_reason"] = done_reason_of(outcome)
        
        format_data = None
        tool_calls = None
        tool_call_content = ""
        if answer_parser is not None:
            # As Ollama (server/routes.go, writeChatResponse): without tools in the request, the calls are
            # removed from the content and not reported
            tool_calls, tool_call_content = parsed_calls if tools else None, complete_text
        elif tools:
            # The answer without the thinking: a call that the model drafts there is not a call
            tool_calls, content_without_calls, used_xml = extract_tool_calls(complete_text, tools)
            # If at least one call has the XML form (Qwen3.5), the text beside the calls stays as the
            # content. With only JSON calls, the content is empty
            tool_call_content = content_without_calls if used_xml else ""
        if format_spec and not tool_calls:
            complete_text = json_or_unchanged(model_name, complete_text, format_spec)
        
        if tool_calls:
           if answer_parser is None:
               _set_id_and_index(tool_calls)
           format_data = {
                   "format_type" : "json",
                   "parsed": "",
                   "cleaned_json": tool_call_content,
                   "tool_call": tool_calls
           }

        response = cls.format_complete_response(model_name, complete_text, metrics, format_data, thinking=thinking_text)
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

        
        final_prompt = None
        if not images:    
            if raw:
                final_prompt, prompt_text = cls.raw_prompt_tokens(model_name, prompt), prompt
            else:
                final_prompt, _, prompt_text = cls.prepare_prompt(model_name=model_name, messages=messages, system=system,enable_thinking=enable_thinking, images=images)

            # Before the response starts, so the client gets an HTTP 400
            context_error = cls.prompt_context_error(final_prompt, options,
                                                     variables.worker_manager_rkllm.loaded_context_length(model_name))
            if context_error:
                logger.error(f"Rejected request for model {model_name}: {context_error}")
                raise ApiError(400, context_error, type="invalid_request_error", param="prompt")
        else:
            if DEBUG_MODE:
                logger.debug("Multimodal request: the prompt goes to the runtime as text, without a context length check.")

            # The runtime gets a prompt with images as text. Neither this handler nor RKLLM.run
            # compares its length with the context length
            if raw:
                final_prompt = prompt
            else:
                _ , _, final_prompt = cls.prepare_prompt(model_name=model_name, messages=messages, system=system,enable_thinking=enable_thinking, images=images)
            prompt_text = final_prompt

        options = cls.limit_to_free_context(options, prompt_tokens_of(final_prompt, images),
                                            variables.worker_manager_rkllm.loaded_context_length(model_name))
            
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

        if not images:
            parent_pipe = variables.worker_manager_rkllm.inference(model_name, final_prompt, prompt_cache_file, options, request_id=trace.id)
        else:
            parent_pipe = variables.worker_manager_rkllm.multimodal(model_name, final_prompt, images, prompt_cache_file, options, request_id=trace.id)
        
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
                    metrics["prompt_tokens"] = prompt_token_count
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
        
        if not images:
            parent_pipe = variables.worker_manager_rkllm.inference(model_name, final_prompt, prompt_cache_file, options, request_id=trace.id)
        else:
            parent_pipe = variables.worker_manager_rkllm.multimodal(model_name, final_prompt, images, prompt_cache_file, options, request_id=trace.id)
        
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
        metrics["prompt_tokens"] = prompt_token_count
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
    def handle_request(cls, model_name, input_text, truncate=True, keep_alive=None, options=None, dimensions=0, normalize=False, _trace=None):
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

        image_list = rknn_task_result(model_name, lambda: variables.worker_manager_rkllm.generate_image(
            model_name, model_dir, prompt, size, num_images, seed, num_inference_steps, guidance_scale))
        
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
    


class GenerateTranscriptionsEndpointHandler(EndpointHandler):
    @staticmethod
    def format_complete_response(text, response_format):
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
    def handle_request(cls, model_name,file, language, response_format):
        if DEBUG_MODE:
            logger.debug(f"GenerateTranscriptionsEndpointHandler: processing request for {model_name}")
        
        transcription_text =  cls.handle_complete(model_name,file, language, response_format)

        return cls.format_complete_response(transcription_text, response_format)
    
    @classmethod
    def handle_complete(cls, model_name,file, language, response_format):
        model_dir = os.path.join(rkllama.config.get_path("models"), model_name)

        transcription_text = rknn_task_result(model_name, lambda: variables.worker_manager_rkllm.generate_transcription(
            model_name, model_dir, file, language, response_format))

        return transcription_text
    

class GenerateTranslationsEndpointHandler(EndpointHandler):
    @staticmethod
    def format_complete_response(text, response_format):
        response ={
            "text": text,
        }
        
        return response
    
    @classmethod
    def handle_request(cls, model_name,file, language, response_format):
        if DEBUG_MODE:
            logger.debug(f"GenerateTranslationsEndpointHandler: processing request for {model_name}")
        
        translation_text =  cls.handle_complete(model_name,file, language, response_format)
    
        return cls.format_complete_response(translation_text, response_format)
    
    @classmethod
    def handle_complete(cls, model_name,file, language, response_format):
        model_dir = os.path.join(rkllama.config.get_path("models"), model_name)

        translation_text = rknn_task_result(model_name, lambda: variables.worker_manager_rkllm.generate_translation(
            model_name, model_dir, file, language, response_format))
        
        return translation_text
