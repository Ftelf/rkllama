import logging
import psutil
import rkllama.config
from .model_utils import wait_for_service 
import time
from datetime import datetime, timedelta
import os
import signal
import sys
import threading
import ctypes
import io
import atexit
import subprocess
import configparser
from multiprocessing import Process, Queue, Pipe, parent_process
from multiprocessing.connection import wait
from queue import Empty



PR_SET_PDEATHSIG = 1
PR_SET_NAME = 15

# The kernel cuts a name after 15 bytes
SERVER_PROCESS_NAME = "rkllama_server"
WORKER_PROCESS_NAME = "rkllama-worker"

# Marks a llama-server that rkllama started. Only the presence counts, not the value
LLAMA_SERVER_MARK = "LLAMA_SERVER_OF_RKLLAMA"

# Limit of the wait for a process that is certain to end: a killed orphan, or a worker that already
# closed its sentinel. For a worker, the wait holds _load_lock, so it also delays the loads and unloads
# of other models. Measured on RK3588 for killed workers: 0.9 s for a 2B model, 2.1 s for a 4B model.
ORPHAN_EXIT_WAIT_SECONDS = 15

KILL_EXIT_WAIT_SECONDS = 5

# Limit of the wait for an image process after SIGTERM. Measured on RK3588 with an LCM Stable Diffusion 1.5
# model in its UNet phase: 3.8 to 4.6 s.
IMAGE_EXIT_WAIT_SECONDS = 15


def _is_process_ending(process) -> bool:
    """True if the sentinel of the process is ready. The process can still run then: is_alive() of a
    killed worker can stay true for some time after that. False for a process without a sentinel
    (llama-server)."""
    sentinel = getattr(process, "sentinel", None)
    return sentinel is not None and bool(wait([sentinel], 0))


def _wait_for_exit(is_alive, timeout) -> bool:
    """Poll is_alive() until it is false, for at most `timeout` seconds. Returns False if the process
    still runs. Process.join(timeout) does not keep its limit for a process that closed its sentinel but
    did not exit."""
    deadline = time.monotonic() + timeout
    while is_alive():
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.05)
    return True


def _set_parent_death_signal():
    """Does nothing, on purpose. The kernel ties PR_SET_PDEATHSIG to the thread that forked the
    worker, not to its process (man 2 prctl). That thread is usually a Flask request thread, so
    the worker would get the signal at the end of the request that loaded it."""
    return


def _set_process_name(name):
    """Set the name that ps and psutil show for this process. A forked child keeps the command line of
    its server, so only the name tells them apart. Call it in the main thread: the kernel sets the name
    of the calling thread, and the name of the main thread is the name of the process."""
    if sys.platform == "linux":
        ctypes.CDLL(None).prctl(PR_SET_NAME, name.encode(), 0, 0, 0)


def _kill_orphaned_workers():
    """Kill the workers that a server left behind when it ended without a shutdown (SIGKILL,
    crash). They keep their NPU memory and the listening socket that they inherited, and a
    ``llama-server`` keeps its own port. The caller runs before the server binds, so this function
    waits until they are gone, at most ORPHAN_EXIT_WAIT_SECONDS.

    The match is each process with parent PID 1 that has the name WORKER_PROCESS_NAME or, for a
    ``llama-server``, LLAMA_SERVER_MARK in its environment. In a container, the server itself can be
    process 1. Its living workers match too, so nothing is killed then."""
    processes = list(psutil.process_iter(["pid", "ppid", "name", "status", "cmdline", "environ"]))
    if any(proc.info["pid"] == 1 and proc.info["name"] == SERVER_PROCESS_NAME for proc in processes):
        return
    killed = []
    for proc in processes:
        try:
            info = proc.info
            # A kill does not end a zombie, and a process 1 that does not reap its children keeps it
            if info["ppid"] != 1 or info["status"] == psutil.STATUS_ZOMBIE:
                continue
            # A user can set the mark for the server too
            if info["name"] == SERVER_PROCESS_NAME:
                continue
            if info["name"] != WORKER_PROCESS_NAME and LLAMA_SERVER_MARK not in (info["environ"] or {}):
                continue
            cmd = info.get("cmdline") or []
            logger.warning(
                "Killing orphaned rkllama worker pid=%s (cmd=%s)",
                info["pid"], " ".join(cmd[:3]),
            )
            proc.kill()
            killed.append(proc)
        except psutil.NoSuchProcess:
            continue
        except psutil.AccessDenied:
            logger.warning(
                "Could not kill the orphaned worker pid=%s: access denied. It keeps its NPU memory, and the port may still be bound",
                proc.pid,
            )
    if not killed:
        return
    gone, alive = psutil.wait_procs(killed, timeout=ORPHAN_EXIT_WAIT_SECONDS)
    if alive:
        logger.warning(
            "Orphaned worker(s) pid=%s still alive %d s after SIGKILL; the port may still be bound",
            ", ".join(str(p.pid) for p in alive), ORPHAN_EXIT_WAIT_SECONDS,
        )
    logger.info("Reaped %d orphaned worker(s) from previous run", len(gone))


def _kill_child_processes():
    """Kill all processes that this server started and wait until they are gone, at most
    KILL_EXIT_WAIT_SECONDS. A load that runs in another thread can start a new process in this time, so
    the search repeats until it finds none. Returns the processes that are still alive."""
    deadline = time.monotonic() + KILL_EXIT_WAIT_SECONDS
    alive = set()
    # children() does not find a process whose parent is already gone, so `alive` stays in the set
    while alive := alive.union(psutil.Process().children(recursive=True)):
        for process in alive:
            try:
                process.kill()
            except psutil.Error:
                pass  # it is gone, or it stays in `alive`
        alive = set(psutil.wait_procs(alive, timeout=0.1)[1])
        if time.monotonic() >= deadline:
            break
    return alive

from datetime import datetime, timedelta
from.model_utils import context_length_from_options, get_model_size, vision_encoder_settings, is_rkllm_model, is_gguf_model, get_rknn_onnx_files_from_model, GGUF_FILE_ARGS
from .classes import *
from .callback import *
from .errors import ApiError, WorkerDeadError
from .request_log import clean
    
from operator import attrgetter


logger = logging.getLogger("rkllama.worker")


def _log_request(request_id, what, model_name):
    """Log a step in the life of a request. Without a ``request_id`` nothing is logged: RKNN tasks
    and the vision encoder task have none, although they come from requests. An RKLLM worker runs
    one task at a time, so its lines between ``run started`` and ``run ended`` belong to that
    request, also those without an id."""
    if request_id is not None:
        logger.info("request %s %s model=%s", request_id, what, clean(model_name))

WORKER_TASK_UNLOAD_MODEL = "UNLOAD"
WORKER_TASK_EMBEDDING = "EMBEDDING"
WORKER_TASK_INFERENCE = "INFERENCE"
WORKER_TASK_VISION_ENCODER = "VISION_ENCODER"
WORKER_BAD_IMAGE = "<RKLLM_BAD_IMAGE>"
WORKER_TASK_FINISHED = "<RKLLM_TASK_FINISHED>"
WORKER_TASK_ERROR = "<RKLLM_TASK_ERROR>"
# Sent on the pipe of a request, not on the task queue: aborts the task of that request only
WORKER_TASK_ABORT_REQUEST = "ABORT_REQUEST"
WORKER_TASK_CLEAR_CACHE = "CLEAR_CACHE"
WORKER_TASK_GENERATE_IMAGE = "GENERATE_IMAGE"
WORKER_TASK_GENERATE_SPEECH = "GENERATE_SPEECH"
WORKER_TASK_GENERATE_TRANSCRIPTION = "GENERATE_TRANSCRIPTION"
WORKER_TASK_GENERATE_TRANSLATION = "GENERATE_TRANSLATION"


# The replaced streams of a forked worker, kept alive on purpose: the finalizer of a stream
# flushes it, and that waits for the lock that the stream can have inherited locked.
_inherited_streams = []


def _fresh_text_stream(old):
    """A new text stream with the settings of ``old`` on the same file descriptor, or None if
    ``old`` has none (a StringIO). Closing the new stream leaves the descriptor open."""
    try:
        fd = old.fileno()
    except (AttributeError, OSError, ValueError):
        return None
    return io.TextIOWrapper(
        io.open(fd, "wb", closefd=False),
        encoding=getattr(old, "encoding", None) or "utf-8",
        errors=getattr(old, "errors", None) or "backslashreplace",
        line_buffering=getattr(old, "line_buffering", False),
        write_through=getattr(old, "write_through", False))


def _reopen_inherited_streams():
    """Give a forked worker its own stdout, stderr and log handler streams.

    The server is multi-threaded. If another thread writes to a stream at the moment of the
    fork, the buffer lock of that stream stays locked in the child forever, because the thread
    that holds it does not exist there. ``logging`` renews the locks of its handlers after a
    fork, but not the locks of their streams. The worker then hangs without a message in its
    first log line or ``print``.

    A new stream uses the file descriptor of the old one, but a log file is opened again by
    name. The old streams are not flushed or closed, because that waits for their lock.

    Call it first in a forked process, before anything writes. In a process that is not a
    multiprocessing child (tests) it does nothing."""
    if parent_process() is None:
        return
    new_streams = {}

    def replace(old, make):
        if id(old) not in new_streams:
            new = make(old)
            if new is None:
                return None
            _inherited_streams.append(old)
            new_streams[id(old)] = new
        return new_streams[id(old)]

    for name in ("stdout", "stderr"):
        old = getattr(sys, name)
        if old is not None:
            new = replace(old, _fresh_text_stream)
            if new is not None:
                setattr(sys, name, new)

    loggers = [logging.getLogger()] + [
        lg for lg in logging.Logger.manager.loggerDict.values() if isinstance(lg, logging.Logger)]
    for handler in {h for lg in loggers for h in lg.handlers}:
        if not isinstance(handler, logging.StreamHandler) or handler.stream is None:
            continue  # a FileHandler with delay=True opens its own stream on first use
        if isinstance(handler, logging.FileHandler):
            make = lambda old, h=handler: open(h.baseFilename, "a", encoding=h.encoding,
                                              errors=getattr(h, "errors", None))
        else:
            make = _fresh_text_stream
        new = replace(handler.stream, make)
        if new is not None:
            # Not setStream(): it flushes the old stream
            handler.stream = new


def _reset_inherited_signal_handlers():
    """Replace the SIGTERM and SIGINT handlers that a worker inherits from WorkerManager, and give the
    worker its process name, which _kill_orphaned_workers looks for.

    The inherited handler shuts down a server, and Python runs it only after a native call, for
    example a model load, returns. The parent sends SIGTERM to a child after a failed model load or
    an image generation, and the child must exit at once. SIGINT is ignored, because Ctrl+C also
    reaches the child, and the parent kills its workers itself.

    In a process that is not a multiprocessing child (tests) it does nothing."""
    if parent_process() is None:
        return
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _set_process_name(WORKER_PROCESS_NAME)


def _safe_send(conn, value, context):
    """Send the last message of a task. The reader can close its end at any time, for example
    after its own timeout, and that must not end the worker process."""
    try:
        conn.send(value)
    except (BrokenPipeError, OSError):
        logger.warning(f"Could not deliver {context}: the requesting client already disconnected")


def _send_to_client(conn, value, name):
    """Send one message of a running answer. Returns False if the reader closed its end: the
    caller must then stop the run, because the model thread can still run without a reader."""
    try:
        conn.send(value)
        return True
    except (BrokenPipeError, OSError) as e:
        logger.info(f"The client of model {name} disconnected during the answer ({e}): stopping the run")
        return False


REQUESTER_ABORTED = "aborted"
REQUESTER_GONE = "gone"


def _requester_signal(conn):
    """What the reader of a task signalled on the pipe of its request, without blocking:
    REQUESTER_ABORTED (it sent WORKER_TASK_ABORT_REQUEST), REQUESTER_GONE (its end is closed)
    or None.

    A closed reader does not always show as REQUESTER_GONE: a worker that was forked while the
    request was open holds a copy of the reader's end. A reader that wants to stop its run must
    send the abort message."""
    if conn is None:
        return None
    try:
        if not conn.poll(0):
            return None
        message = conn.recv()
    except (EOFError, OSError):
        return REQUESTER_GONE
    if message == WORKER_TASK_ABORT_REQUEST:
        return REQUESTER_ABORTED
    logger.warning("Ignoring an unexpected message from the reader of a task")
    return None


def _skip_task(conn, request_id, requester_signal, name, final_message=None):
    """End a queued task without a run, because its reader aborted it or left.
    ``final_message`` is what an aborted run of this task type reports."""
    outcome = "aborted" if requester_signal == REQUESTER_ABORTED else "client gone"
    logger.info(f"Skipping a queued task of model {name}: its request was {outcome} before the task started")
    if requester_signal == REQUESTER_ABORTED and final_message is not None:
        _safe_send(conn, final_message, f"skipped task result for model {name}")
    conn.close()
    _log_request(request_id, f"run skipped outcome={outcome}", name)


# Token count of an embedding run that returned no vector or failed
EMBEDDING_TOKENS_UNKNOWN = -1


def _needs_reset_after_embedding(embedding_tokens, model_input_type, model_input):
    """True if this inference must not directly follow the last run, an embedding of
    ``embedding_tokens`` tokens (None: the last run was not an embedding).

    With RKLLM runtime 1.3.1 on RK3588, an inference whose prompt has exactly as many tokens as
    the embedding directly before it fails ``RKLLM_ASSERT(lctx.inp_out_ids ...)`` in the runtime,
    and the worker dies (SIGABRT). The text does not matter, and a cleared KV cache does not
    help. A run of another length in between does. The length of a multimodal prompt is not known
    here, so it always counts as equal."""
    if embedding_tokens is None:
        return False
    if model_input_type != RKLLMInputType.RKLLM_INPUT_TOKEN:
        return True
    return embedding_tokens in (EMBEDDING_TOKENS_UNKNOWN, len(model_input[0]))


def _warn_if_failed(function, result, name):
    if result:
        logger.warning(f"{function} returned {result} for model {name}")


def _run_failure_reason(model_rkllm, callback_error, unknown):
    """What the callback and RKLLM.run know about a failed run, or ``unknown``."""
    return " ".join(filter(None, (callback_error, getattr(model_rkllm, "last_run_error", None)))) or unknown


def _reset_after_embedding(model_rkllm, name, prompt_tokens, last_embeddings):
    """Run a short embedding between an embedding and an inference whose lengths are equal or not
    known, see _needs_reset_after_embedding. ``prompt_tokens`` is the length of the inference
    prompt, None if it is not known. The short embedding must not have that length."""
    started = time.monotonic()
    reset_tokens = [0] * (3 if prompt_tokens == 2 else 2)
    embeddings_before = len(last_embeddings)
    _warn_if_failed("rkllm_clear_kv_cache", model_rkllm.clear_cache(), name)
    model_rkllm.run(RKLLMInferMode.RKLLM_INFER_GET_LAST_HIDDEN_LAYER, RKLLMInputType.RKLLM_INPUT_TOKEN,
                    (reset_tokens, None), None)
    del last_embeddings[embeddings_before:]
    logger.info(f"Reset run of model {name} after an embedding of the same length: "
                f"{len(reset_tokens)} tokens, {int((time.monotonic() - started) * 1000)} ms")


def _complete_open_character(model_rkllm, callback_module, name):
    """Generate one token after a run that ended inside a character.

    RKLLM runtime 1.3.1 keeps the first bytes of that character, also over rkllm_clear_kv_cache, and
    the next run gives no text until one of its tokens holds whole characters by itself. There is one
    try for each run, also if it fails."""
    started = time.monotonic()
    callback_module.run_error = None
    try:
        # The run before it can have filled the context
        _warn_if_failed("rkllm_clear_kv_cache", model_rkllm.clear_cache(), name)
        model_rkllm.run(RKLLMInferMode.RKLLM_INFER_GENERATE, RKLLMInputType.RKLLM_INPUT_TOKEN, ([0, 0], None),
                        {"max_new_tokens": 1, "top_k": 1})
        if callback_module.character_open:
            reason = _run_failure_reason(model_rkllm, callback_module.run_error, "the extra run gave no whole character")
            logger.warning(f"Model {name} still holds a part of a character, so the next answer can lose its start: {reason}")
        else:
            logger.info(f"Extra run of model {name} after an answer that ended inside a character: "
                        f"{(time.monotonic() - started) * 1000:.0f} ms")
    finally:
        callback_module.character_open = False


def _stop_rkllm_run(model_rkllm, thread_model, name):
    """Stop the run of ``thread_model`` and wait for its end, because two runs, or a run and a
    cache clear, must not use the runtime handle at the same time.

    The join has no timeout on purpose: a busy worker is still correct, a second run on the
    handle is not. With RKLLM runtime 1.3.1 on RK3588, rkllm_abort does not cut a prefill short,
    so the wait can last until the prefill ends. If rkllm_run never returns, the worker takes no
    more tasks, and the dead-worker detection does not see it because the process is alive."""
    started = time.monotonic()
    # rkllm.h, rkllm_abort, defines only the abort of an ongoing task
    aborted = thread_model.is_alive()
    if aborted:
        logger.info(f"Aborting inference for model {name}...")
        _warn_if_failed("rkllm_abort", model_rkllm.abort(), name)
    thread_model.join()
    joined = time.monotonic()
    _warn_if_failed("rkllm_clear_kv_cache", model_rkllm.clear_cache(), name)
    logger.info(f"Run of model {name} stopped after {(time.monotonic() - started) * 1000:.0f} ms "
                f"(aborted={aborted}, abort+join {(joined - started) * 1000:.0f} ms)")


def worker_error_message(message):
    """The error text if ``message`` is an error report of a worker, else None. A report is the
    bare WORKER_TASK_ERROR, or ``(WORKER_TASK_ERROR, reason)`` if the worker knows the reason."""
    if isinstance(message, str) and message == WORKER_TASK_ERROR:
        return "The model worker failed to execute the task. Check the rkllama server log."
    if isinstance(message, tuple) and len(message) == 2 and message[0] == WORKER_TASK_ERROR:
        return str(message[1])
    return None


class _KeepLogLevelNames:
    """Put this around the first import of rknnlite in a process. That import replaces the level name
    tables of ``logging`` with tables that know only C, E, W, I and D (rknn-toolkit-lite2 2.3.2)."""

    def __enter__(self):
        self.tables = logging._levelToName, logging._nameToLevel

    def __exit__(self, *exc_info):
        logging._levelToName, logging._nameToLevel = self.tables


def run_encoder(model_input):
    """Returns the embeddings, or (WORKER_BAD_IMAGE, message) if an image of the request cannot be used."""
    with _KeepLogLevelNames():
        from .rknnlite import run_vision_encoder, BadImage

    model_encoder_path, images_source, image_width, image_height = model_input

    try:
        return run_vision_encoder(model_encoder_path, images_source, image_width, image_height)
    except BadImage as e:
        cause = f" ({type(e.__cause__).__module__}.{type(e.__cause__).__name__})" if e.__cause__ else ""
        logger.warning(f"An image of the request cannot be used: {e}{cause}")
        return WORKER_BAD_IMAGE, str(e)



def run_image_generator(model_input, child_conn):
    _reopen_inherited_streams()
    _reset_inherited_signal_handlers()

    try:
        with _KeepLogLevelNames():
            from .image_generator import generate_image

        model_name, prompt, size, seed, num_inference_steps, guidance_scale = model_input

        image = generate_image(model_name, prompt, size, seed, num_inference_steps, guidance_scale)
    except Exception as e:
        # multiprocessing prints the traceback only to stderr, not to the log file
        logger.error(f"The image process failed: {type(e).__name__}: {clean(e)}")
        raise
    
    child_conn.send(image)

    child_conn.close()
    
    

def run_speech_generator(model_runtime, model_input):
    from .tts import generate_speech

    model_path,input,voice,response_format,stream_format,speed = model_input

    audio = generate_speech(model_runtime, model_path,input,voice,response_format,stream_format,speed)
    
    return audio


def run_transcription_generator(model_runtime, model_input):
    from .stt import generate_transcription

    model_stt_path,file,language = model_input

    text = generate_transcription(model_runtime,model_stt_path,file,language)
    
    return text



def run_translation_generator(model_runtime, model_input):
    from .stt import generate_translation

    model_stt_path,file,language = model_input

    text = generate_translation(model_runtime, model_stt_path,file,language)
    
    return text

    

def run_rkllm_worker(name, task_queue, result_queue, model_path, model_dir, options=None, base_domain_id = 0):
    _reopen_inherited_streams()
    _reset_inherited_signal_handlers()

    _set_parent_death_signal()

    from .callback import callback_impl, global_text, last_embeddings, global_metrics
    # callback_impl rebinds run_error, so it is reset on the module
    from . import callback as callback_module
    from .rkllm import RKLLM

    callback = LLMResultCallback_type(callback_impl)

    try:
        model_rkllm = RKLLM(callback, model_path, model_dir, options, base_domain_id=base_domain_id)
    
        result_queue.put(WORKER_TASK_FINISHED)


    except Exception as e:
        logger.error(f"Failed creating the worker for model '{name}': {str(e)}")
        result_queue.put(WORKER_TASK_ERROR)
        return

    # Token count of the last embedding, and runs_started directly after it, for
    # _needs_reset_after_embedding
    embedding_tokens = None
    embedding_run = None

    while True:

        # The thread of this task's run, for the error handler below
        thread_model = None
        request_id = None
        # True between the log lines ``run started`` and ``run ended``
        run_open = False
        child_conn = task = None

        try:
            # Before the next task, so that the last run is never an embedding: see _needs_reset_after_embedding
            if callback_module.character_open:
                _complete_open_character(model_rkllm, callback_module, name)

            # The error handler below needs the pipe and the name also for a task with a wrong length
            child_conn, task, *fields = task_queue.get()
            inference_mode, model_input_type, model_input, options, *rest = fields
            request_id = rest[0] if rest else None

            if task == WORKER_TASK_UNLOAD_MODEL:
                logger.info(f"Unloading model {name}...")
                _warn_if_failed("rkllm_destroy", model_rkllm.release(), name)

                break
            
            elif task == WORKER_TASK_CLEAR_CACHE:
                logger.info(f"Clearing KV cache for model {name}...")
                _warn_if_failed("rkllm_clear_kv_cache", model_rkllm.clear_cache(), name)

            elif task == WORKER_TASK_INFERENCE:
                requester_signal = _requester_signal(child_conn)
                if requester_signal is not None:
                    _skip_task(child_conn, request_id, requester_signal, name,
                               final_message=(WORKER_TASK_FINISHED, 0, 0, 0, 0))
                    continue
                logger.info(f"Running inference for model {name}...")
                _log_request(request_id, "run started task=inference", name)
                run_open = True
                # runs_started counts the calls of rkllm_run, also failed ones. A prompt that was rejected before
                # rkllm_run is not counted, so the embedding is then still the last run
                if embedding_tokens is not None and model_rkllm.runs_started != embedding_run:
                    embedding_tokens = None
                if _needs_reset_after_embedding(embedding_tokens, model_input_type, model_input):
                    prompt_tokens = len(model_input[0]) if model_input_type == RKLLMInputType.RKLLM_INPUT_TOKEN else None
                    callback_module.run_error = None
                    _reset_after_embedding(model_rkllm, name, prompt_tokens, last_embeddings)
                    embedding_tokens = None
                # Only the RKLLM_RUN_FINISH callback fills the metrics: if the list is empty after the run,
                # the run had no result
                global_metrics.clear()
                # Tokens that an aborted or failed run left behind do not belong to this answer
                global_text.clear()
                # The same for the bytes of a character that the end of an earlier run cut
                callback_module.utf8_decoder.reset()
                callback_module.run_error = None
                # Embeddings and reset runs remove their own vectors, so a vector here is a fault
                if last_embeddings:
                    logger.warning(f"Dropped {len(last_embeddings)} embedding vector(s) that an earlier run of model {name} left behind")
                    last_embeddings.clear()
                # A run can reuse the KV cache of the run before it. An embedding queues no CLEAR_CACHE task, and
                # that of an earlier inference can still wait behind this task. RKLLM.run loads the prompt cache
                # file after this clear
                clear_result = model_rkllm.clear_cache()
                if clear_result:
                    logger.warning(f"KV cache of model {name} not cleared before an inference (rkllm_clear_kv_cache returned {clear_result}): the answer can depend on earlier requests")
                thread_model = threading.Thread(target=model_rkllm.run, args=(inference_mode, model_input_type, model_input, options))
                thread_model.start()
                
                thread_finished = False
                client_gone = False
                aborted_run = False
                while not thread_finished:

                    requester_signal = _requester_signal(child_conn)
                    if requester_signal == REQUESTER_ABORTED:
                        aborted_run = True
                        break
                    if requester_signal == REQUESTER_GONE:
                        logger.info(f"The client of model {name} disconnected during the answer (its end of the request pipe is closed): stopping the run")
                        client_gone = True
                        break

                    tokens_processed = False
                    while len(global_text) > 0:
                        token = global_text.pop(0)
                        if not _send_to_client(child_conn, token, name):
                            client_gone = True
                            break
                        tokens_processed = True
                    if client_gone:
                        break

                    thread_model.join(timeout=0.001)
                    thread_finished = not thread_model.is_alive()
                    
                    if not tokens_processed and not thread_finished:
                        time.sleep(0.001)

                # The model thread can append its last token between the drain above and join()
                if not aborted_run and not client_gone:
                    while len(global_text) > 0:
                        if not _send_to_client(child_conn, global_text.pop(0), name):
                            client_gone = True
                            break

                if client_gone:
                    _stop_rkllm_run(model_rkllm, thread_model, name)
                    child_conn.close()
                    _log_request(request_id, "run ended outcome=client gone", name)
                    run_open = False
                    continue

                if aborted_run:
                    _stop_rkllm_run(model_rkllm, thread_model, name)
                    prompt_token_count=0
                    token_count=0
                    prompt_eval=0
                    eval=0
                elif callback_module.run_error or not global_metrics:
                    reason = _run_failure_reason(
                        model_rkllm, callback_module.run_error,
                        "The RKLLM runtime finished without a result. Check the 'E rkllm:' lines in the rkllama server log."
                    )
                    logger.error(f"Inference failed for model {name}: {reason}")
                    _safe_send(child_conn, (WORKER_TASK_ERROR, reason), f"error report for model {name}")
                    child_conn.close()
                    _log_request(request_id, "run ended outcome=error", name)
                    run_open = False
                    continue
                else:
                    prompt_token_count = global_metrics[0]
                    token_count = global_metrics[1]
                    prompt_eval = global_metrics[2] * 1000000  if global_metrics[2] is not None else 0
                    eval = global_metrics[3] * 1000000 if global_metrics[3] is not None else 0
                
                _safe_send(child_conn, (WORKER_TASK_FINISHED,prompt_token_count, token_count, prompt_eval, eval), f"inference result for model {name}")

                child_conn.close()
                _log_request(request_id, f"run ended outcome={'aborted' if aborted_run else 'finished'} tokens={token_count}", name)
                run_open = False
        
                
            elif task == WORKER_TASK_EMBEDDING:
                requester_signal = _requester_signal(child_conn)
                if requester_signal is not None:
                    _skip_task(child_conn, request_id, requester_signal, name)
                    continue
                logger.info(f"Running embedding for model {name}...")
                _log_request(request_id, "run started task=embedding", name)
                run_open = True
                # With RKLLM runtime 1.3.1 on RK3588, a run can reuse the KV cache of the run before it, and on
                # some models the vector then differs from the vector with an empty cache. The CLEAR_CACHE task of
                # an earlier inference can still wait behind this task, so the embedding clears the cache itself
                clear_result = model_rkllm.clear_cache()
                if clear_result:
                    logger.warning(f"KV cache of model {name} not cleared before an embedding (rkllm_clear_kv_cache returned {clear_result}): the vector can depend on earlier requests")
                embeddings_before = len(last_embeddings)
                callback_module.run_error = None
                thread_model = threading.Thread(target=model_rkllm.run, args=(inference_mode, model_input_type, model_input, options))
                thread_model.start()

                thread_finished = False
                while not thread_finished:
                    thread_model.join(timeout=0.005)
                    thread_finished = not thread_model.is_alive()

                # A run that the runtime rejects appends no vector, and an older vector in the list belongs
                # to another request. The vector of a run that reported an error is not valid
                produced = len(last_embeddings) > embeddings_before and not callback_module.run_error
                vector = last_embeddings[-1] if produced else None
                last_embeddings.clear()
                embedding_tokens = vector["num_tokens"] if produced else EMBEDDING_TOKENS_UNKNOWN
                embedding_run = model_rkllm.runs_started

                # The reader can abort or leave during the run. The run is not stopped for that: an embedding
                # is only a prefill, and with RKLLM runtime 1.3.1 on RK3588 rkllm_abort does not cut a prefill
                # short
                requester_signal = _requester_signal(child_conn)
                if requester_signal is None and produced:
                    try:
                        child_conn.send(vector)
                    except (BrokenPipeError, OSError):
                        requester_signal = REQUESTER_GONE
                if requester_signal is not None:
                    outcome = "aborted" if requester_signal == REQUESTER_ABORTED else "client gone"
                    logger.info(f"Embedding of model {name} not delivered: its request was {outcome} during the run")
                    child_conn.close()
                    _log_request(request_id, f"run ended outcome={outcome}", name)
                    run_open = False
                    continue

                if not produced:
                    reason = _run_failure_reason(
                        model_rkllm, callback_module.run_error,
                        "The RKLLM runtime returned no embedding. Check the 'E rkllm:' lines in the rkllama server log."
                    )
                    logger.error(f"Embedding failed for model {name}: {reason}")
                    _safe_send(child_conn, (WORKER_TASK_ERROR, reason), f"error report for model {name}")
                child_conn.close()
                _log_request(request_id, f"run ended outcome={'finished' if produced else 'error'}", name)
                run_open = False
            
            elif task == WORKER_TASK_VISION_ENCODER:
                logger.info(f"Running vision encoder for model {name}...")
                img_encoded = run_encoder(model_input)

                _safe_send(child_conn, img_encoded, f"vision encoder result for model {name}")

                child_conn.close()

            else:
                logger.error(f"Unknown task for the worker of model '{name}': {task}")
                _safe_send(child_conn, WORKER_TASK_ERROR, f"error report for model {name}")

                child_conn.close()

        except Exception as e:
            logger.error(f"Failed executing task the worker for model '{name}': {str(e)}")
            if run_open:
                _log_request(request_id, "run ended outcome=error", name)
            # The next task uses the same runtime handle
            if thread_model is not None and thread_model.is_alive():
                _stop_rkllm_run(model_rkllm, thread_model, name)
            # The unload waits for the exit of this process
            if task == WORKER_TASK_UNLOAD_MODEL:
                break
            if child_conn is not None:
                _safe_send(child_conn, WORKER_TASK_ERROR, f"error report for model {name}")
                child_conn.close()


class LlamaServerOutput(threading.Thread):
    """Reads the output of a llama-server until the process ends. llama-server hangs, with no error,
    when the pipe is full."""

    # Text of rk-llama.cpp, ggml/src/ggml-rknpu2/ggml-rknpu2.cpp, assign_domain_memory
    MEMORY_ERROR = "RKNPU ERROR: Out of memory in allowed IOMMU domains"

    def __init__(self, stream):
        super().__init__(name="llama-server-output", daemon=True)
        self.stream = stream
        # A flag, because more lines than last_lines keeps can follow the error
        self.has_memory_error = False
        self.last_lines = []

    def run(self):
        with self.stream:
            for line in self.stream:
                # Only DEBUG, because the line can contain text of a request
                logger.debug("llama-server: %s", line.rstrip("\n"))
                if self.MEMORY_ERROR in line:
                    self.has_memory_error = True
                self.last_lines = [*self.last_lines[-49:], line]


def run_llama_cpp_model_server(model_name, gguf_model_dir, gguf_model_path, port, base_domain_id):
    """Start llama-server for a .gguf model and wait until it answers. Returns its Popen object,
    or -1 if the weights do not fit the NPU domains. Raises if it does not start for another reason.

    ``base_domain_id`` is the list of NPU domains that llama-server can use. rk-llama.cpp sorts them
    and fills the lowest one first."""

    server_process = None
    try:

        logger.debug(f"Executing llama.cpp on port {port} for model {gguf_model_path} in domain {base_domain_id}")
        
        config_file = os.path.join(gguf_model_dir, "config.ini")
        configuration = configparser.ConfigParser(interpolation=None)
        configuration.read(config_file)

        # Format of RKNPU_DOMAINS: rk-llama.cpp, ggml/src/ggml-rknpu2/ggml-rknpu2.cpp, parse_domain_list
        rk_llama_cpp_env = {
            "RKNPU_DOMAINS": ",".join(str(domain) for domain in base_domain_id),
            # With more than one slot, rk-llama.cpp at commit e1862168d can answer overlapping
            # requests to a Qwen3.5 model with wrong text and no error
            "LLAMA_ARG_N_PARALLEL": "1",
            # rk-llama.cpp at commit e1862168d reads past the end of an NPU buffer when it copies a
            # weight to the CPU (ggml/src/ggml-rknpu2/ggml-rknpu2.cpp,
            # ggml_backend_rknpu_buffer_get_tensor). If a glibc arena lies directly behind the
            # buffer, llama-server dies with SIGSEGV. One arena makes that layout unlikely
            "MALLOC_ARENA_MAX": "1",
            LLAMA_SERVER_MARK: "1",
        }
        if configuration is not None and "ENV" in configuration.keys():
            for var in configuration["ENV"].keys():
                var = var.upper()
                var_value = configuration["ENV"][var]
                if var not in ["RKNPU_DOMAINS", "LLAMA_ARG_ALIAS"]:
                    logger.debug(f"Setting custom environment var to llama.cpp {var}")
                    rk_llama_cpp_env[var] = var_value

        processor = rkllama.config.get("platform", "processor", None)
        cpu = "4-7" if processor.lower() in ["rk3576", "rk3588"] else "1-3"

        cmd = ["taskset" ,"--cpu-list", cpu , os.path.join(rkllama.config.get_path("llamacpp"), "llama-server"), 
              "--model" , gguf_model_path, 
              "--port" , str(port), 
              "--threads" , "4",
              # The ``model`` of the /v1 chat and completion answers (rk-llama.cpp, tools/server/server-context.cpp, oaicompat_model)
              "--alias" , model_name]

        # Each value of config.ini can be a credential, so this line does not have them
        logger.debug(f"Subprocess to initiate, without the arguments of config.ini: {' '.join(cmd)}")
        
        if configuration is not None and "ARGS" in configuration.keys():
            for arg in configuration["ARGS"].keys():
                arg_value = configuration["ARGS"][arg]
                
                if not arg.startswith("--"):
                    logger.debug(f"Adding -- to the start of the argument '{arg}'")
                    arg = f"--{arg}"

                if arg not in ["--port", "--model", "--cpu-list", "--alias"]:

                    if arg in ["--log-file", *GGUF_FILE_ARGS] and not arg_value.startswith("/"):
                        logger.debug(f"Adding model directory to argument '{arg}' because its path is relative")
                        arg_value = os.path.join(gguf_model_dir, arg_value)

                    logger.debug(f"Adding custom argument to llama.cpp '{arg}'")
                    cmd.append(arg)
                    if arg_value is not None and arg_value:
                        cmd.append(arg_value)

        server_process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=rk_llama_cpp_env,
            text=True,
            errors="replace",
        )
        output = LlamaServerOutput(server_process.stdout)
        output.start()

        logger.debug(f"Waiting to warmup subprocess Popen for llama-server...")
        time.sleep(3)
        
        logger.debug(f"Waiting for model {gguf_model_path} Up and running...")
        initialized, need_more_iommu_domains = wait_for_service(server_process, output, f"http://localhost:{port}/v1/models", max_wait = int(rkllama.config.get('model', 'max_seconds_waiting_worker_response')))
        if not initialized:
            if need_more_iommu_domains:
                logger.info(f"Failed to run llama-server for model {model_name} for iommu domains {base_domain_id}. Memory insufficient.")
                return -1
            raise Exception(f"Llama.cpp worker not initialized.")

        logger.info(f"Llama.cpp started (PID: {server_process.pid})")
        return server_process

    except Exception:
        if server_process is not None:
            server_process.kill()
            try:
                server_process.wait(timeout=KILL_EXIT_WAIT_SECONDS)
            except subprocess.TimeoutExpired:
                logger.error(f"llama-server (pid {server_process.pid}) is still alive {KILL_EXIT_WAIT_SECONDS} s after SIGKILL. It keeps its memory and its NPU domains.")
        raise

def run_rknn_worker(name, task_queue, result_queue, model_dir, options=None):
    _reopen_inherited_streams()
    _reset_inherited_signal_handlers()

    _set_parent_death_signal()

    try:
        # The audio models import torch, and that import calls setLevel('WARNING'). Inside this block,
        # the call raises ValueError after the import of rknnlite (seen on RK3588 with
        # rknn-toolkit-lite2 2.3.2 and torch 2.8.0). So the audio package comes first: its first module,
        # whisper, imports torch before rknnlite.
        # A failed import here ends the load at once with WORKER_TASK_ERROR.
        with _KeepLogLevelNames():
            from .models import audio  # noqa: F401
            from rknnlite.api.rknn_lite import RKNNLite
        from .rknn_load import load_rknn_file
        import onnxruntime

        rknn_onnx_models_path = get_rknn_onnx_files_from_model(model_dir)

        models_runtimes = {}
        for model in rknn_onnx_models_path:
            if model.endswith(".rknn"):
                runtime = RKNNLite(verbose=False)
                load_rknn_file(runtime, model)
            else:
                runtime = onnxruntime.InferenceSession(
                            model,
                            sess_options=onnxruntime.SessionOptions(),
                            providers=["CPUExecutionProvider"],
                        )

            models_runtimes[model] = runtime
             
        result_queue.put(WORKER_TASK_FINISHED)

    except Exception as e:
        logger.error(f"Failed creating the worker for model '{name}': {str(e)}")
        result_queue.put(WORKER_TASK_ERROR)
        return

    while True:

        child_conn = task = None

        try:

            # The error handler below needs the pipe and the name also for a task with a wrong length
            child_conn, task, *fields = task_queue.get()
            (model_input,) = fields

            if task == WORKER_TASK_UNLOAD_MODEL:
                logger.info(f"Unloading model {name}...")
                for model in models_runtimes.keys():
                    if model.endswith(".rknn"):
                        models_runtimes[model].release()
                    
                models_runtimes.clear()
                    
                break
            
            elif task in [WORKER_TASK_GENERATE_SPEECH, WORKER_TASK_GENERATE_TRANSCRIPTION, WORKER_TASK_GENERATE_TRANSLATION]:
                
                logger.info(f"Checking the task to execute for model {name}...")
                if task == WORKER_TASK_GENERATE_SPEECH:
                    logger.info(f"Running speech generator for model {name}...")
                    response = run_speech_generator(models_runtimes,model_input)
                elif task == WORKER_TASK_GENERATE_TRANSCRIPTION:
                    logger.info(f"Running transcription generator for model {name}...")
                    response = run_transcription_generator(models_runtimes,model_input)
                elif task == WORKER_TASK_GENERATE_TRANSLATION:
                    logger.info(f"Running translation generator for model {name}...")
                    response = run_translation_generator(models_runtimes,model_input)
                    
                _safe_send(child_conn, response, f"audio result for model {name}")

                child_conn.close()
                
            else:
                logger.error(f"Unknown task for the worker of model '{name}': {task}")
                _safe_send(child_conn, WORKER_TASK_ERROR, f"error report for model {name}")

                child_conn.close()

        except Exception as e:
            logger.error(f"Failed executing task the worker for model '{name}': {str(e)}")
            # The unload waits for the exit of this process
            if task == WORKER_TASK_UNLOAD_MODEL:
                break
            if child_conn is not None:
                _safe_send(child_conn, WORKER_TASK_ERROR, f"error report for model {name}")
                child_conn.close()


def run_rknn_process(name, task, model_input):
    """Run the task in a new process and return its result. Raises TimeoutError if no result comes
    within max_seconds_waiting_worker_response, and WorkerDeadError if the process exits without a
    result."""
    if task != WORKER_TASK_GENERATE_IMAGE:
        raise RuntimeError(f"Unknown task: {task}")

    logger.info(f"Running image generator for model {name}...")
    timeout = int(rkllama.config.get('model', 'max_seconds_waiting_worker_response'))
    parent_pipe, child_pipe = Pipe()
    rknn_process = Process(target=run_image_generator, args=(model_input,child_pipe,))
    rknn_process.start()

    child_pipe.close()

    try:
        # The sentinel, because a process that another thread forked before the close() above holds a
        # copy of child_pipe, and the pipe then does not show that the image process died
        if not wait([parent_pipe, rknn_process.sentinel], timeout):
            logger.error(f"No image received from the process of the model {name} in {timeout} seconds.")
            raise TimeoutError(f"The image generation of model '{name}' did not finish within {timeout} seconds.")
        try:
            if not parent_pipe.poll():
                raise EOFError
            return parent_pipe.recv()
        except (EOFError, OSError) as e:
            _wait_for_exit(rknn_process.is_alive, DEAD_WORKER_EXIT_WAIT_SECONDS)
            logger.error(f"The image generation of model {name} failed: its process exited "
                         f"(exitcode={rknn_process.exitcode}) without an image.")
            raise WorkerDeadError(f"The image generation of model '{name}' failed. Check the rkllama server log.") from e
    finally:
        parent_pipe.close()
        rknn_process.terminate()
        if not _wait_for_exit(rknn_process.is_alive, IMAGE_EXIT_WAIT_SECONDS):
            logger.warning("The image process of model %s (pid %s) is still alive %s s after SIGTERM. "
                           "It keeps its memory and its NPU domain.",
                           clean(name), rknn_process.pid, IMAGE_EXIT_WAIT_SECONDS)


# Limit of the wait for a worker process to exit after its request pipe closed without a result, after a
# failed connection to its llama-server, and after the SIGTERM of a failed load. For a loaded worker and a
# failed load, the wait holds _load_lock, so it also delays the loads and unloads of other models. Measured
# on RK3588 only with a killed RKLLM worker (2.9 GB model): it exited about 1 s after its pipe closed.
DEAD_WORKER_EXIT_WAIT_SECONDS = 3


class TrackedConnection:
    """The reader's end of a request pipe. ``release`` ends the busy mark of the model (None: this
    pipe holds no mark). It runs at close(), or when this object is garbage collected, so a lost
    request does not keep the model busy.

    It also watches the process of the worker. If a worker dies with the task still in its queue,
    the pipe never reaches EOF, because the queue holds a duplicate of the worker's end until a
    process unpickles the task. So poll() also waits on the process and reports a dead worker as
    ready. recv() then returns what the worker sent before it died, and after that raises EOFError.

    A dead worker, or a pipe that closed without a result, sets pipe_closed_without_result on the
    Worker object. The next request then loads the model again, unless the process still runs after
    a limited wait, see _drop_dead_worker_locked.
    """

    def __init__(self, conn, release, worker, request_id=None):
        self._conn = conn
        self.request_id = request_id
        self._release = release
        self._worker = worker
        self._sentinel = getattr(worker.process, "sentinel", None)
        self._worker_died = False
        self._pipe_at_eof = False

    @property
    def worker(self):
        """The Worker object that this request went to, also after the model was unloaded or replaced."""
        return self._worker

    @property
    def worker_gone(self):
        """True once this request saw its worker exit or close the pipe without a result."""
        return self._worker_died or self._pipe_at_eof

    def __getattr__(self, name):
        return getattr(self._conn, name)

    def poll(self, timeout=0.0):
        if self._worker_died:
            return True
        if self._sentinel is None:
            return self._conn.poll(timeout)
        ready = wait([self._conn, self._sentinel], timeout)
        if self._conn in ready:
            return True
        if self._sentinel in ready:
            self._worker_died = True
            self._worker.pipe_closed_without_result = True
            logger.error(f"Worker of model {self._worker.worker_model_info.model} exited "
                         f"(exitcode={self._worker.process.exitcode}) without finishing the request.")
            _log_request(self.request_id, f"worker exited exitcode={self._worker.process.exitcode}", self._worker.worker_model_info.model)
            return True
        return False

    def recv(self):
        if self._worker_died and not self._conn.poll():
            raise EOFError(f"The worker of model '{self._worker.worker_model_info.model}' exited "
                           f"(exitcode={self._worker.process.exitcode}) without finishing the request.")
        try:
            return self._conn.recv()
        except EOFError:
            # A killed worker can close its pipes before its process ends, so the process can still
            # look alive here
            self._worker.pipe_closed_without_result = True
            self._pipe_at_eof = True
            raise

    def request_abort(self):
        """Ask the worker to abort the task of this request and of no other. The message goes on the
        pipe of the request, so it reaches the worker that has the task, also after the model was
        unloaded or replaced. A task that is still queued is skipped when its turn comes."""
        try:
            self._conn.send(WORKER_TASK_ABORT_REQUEST)
        except (BrokenPipeError, OSError) as e:
            # The worker closes its end after the run, or it died: there is nothing left to abort
            logger.debug(f"Could not send the abort of request {self.request_id}: {e}")

    def _release_once(self):
        # The release calls datetime.now(). While Python 3.13.5 exits, this call ends the process with
        # SIGSEGV
        if sys.is_finalizing():
            return
        release, self._release = self._release, None
        if release is not None:
            release()

    def close(self):
        try:
            self._conn.close()
        finally:
            self._release_once()

    def __del__(self):
        try:
            self._release_once()
        except Exception:
            pass


class ModelSlotsBusy(RuntimeError):
    """A load must wait for running requests, and they did not end in time: each loaded .rkllm or .gguf
    model has some and no NPU domain is free, or the model itself has some and must be reloaded."""


def _not_loaded_error(model_name):
    message = f"Model '{model_name}' is not loaded (it may have been unloaded for another model). Try again."
    logger.error(message)
    return ApiError(500, message)


class WorkerManager:
    def __init__(self):
        self.workers = {}  # model name -> Worker

        # Two locks, always taken in this order: _load_lock, then _workers_cond.
        #
        # _load_lock serializes the slow changes of the set of workers: loads, unloads and the
        # removal of dead workers. So parallel requests do not load a model that is already loaded,
        # two .rkllm or .gguf loads do not take the same NPU domain, and no worker is replaced in
        # self.workers while its process still holds NPU memory. The lock is re-entrant, because a
        # load unloads other models to make room.
        #
        # _workers_cond guards self.workers, self._busy and self._loading. It is not held while a process starts or
        # stops. To mark a loaded model busy takes only this lock, so it does not wait for the load
        # or unload of another model. Loads that wait for an NPU domain, unloads that wait for an
        # idle model and the models monitor sleep on it, without _load_lock.
        self._load_lock = threading.RLock()
        self._workers_cond = threading.Condition()
        # Counts the calls of _state_changed_locked, so a load that found each domain busy does not
        # miss a change that comes before its wait
        self._state_generation = 0

        # Model name -> number of running requests. The idle expiry, a memory eviction and a slot swap
        # do not unload a busy model. An API unload waits for it, up to a limit (unload_when_idle).
        # Shutdown and the removal of dead workers do not look at it.
        self._busy = {}

        # Model name of each running load, once per call, so a name can be in it twice. An API unload
        # waits for these loads. self._busy cannot show a load: /load_model sets no busy mark, and a
        # busy mark can outlive the worker.
        self._loading = []

        # Held for a whole image request, so only one image process runs at a time. Always taken
        # before _load_lock
        self.image_lock = threading.Lock()

        self._shutting_down = False

        self._model_loader = None

        _set_process_name(SERVER_PROCESS_NAME)
        _kill_orphaned_workers()

        atexit.register(self.stop_all)
        try:
            signal.signal(signal.SIGTERM, self._handle_shutdown_signal)
            signal.signal(signal.SIGINT, self._handle_shutdown_signal)
        except (ValueError, OSError):
            # Not in the main thread. The atexit handler stops the workers at a normal exit, but it
            # does not run on SIGTERM
            pass

        self.start_models_monitor()

    def _handle_shutdown_signal(self, signum, frame):
        logger.info("Received signal %s, killing all child processes...", signum)
        try:
            self.stop_all()
        except Exception:
            logger.exception("The kill of the child processes failed")
        finally:
            # Not sys.exit(): the exit hook of multiprocessing waits without a limit for a process that
            # a load just started, and for a task that nobody reads from the queue of a dead worker
            os._exit(0)

    def start_models_monitor(self, interval=60):
        """Unload each expired model as soon as it is idle, and every `interval` seconds remove dead
        workers and old prompt-cache files."""
        def execute():
            next_round = time.monotonic() + interval
            while True:
                try:
                    self._wait_for_expired_model(next_round - time.monotonic())

                    self.unload_expired_models()

                    if time.monotonic() >= next_round:
                        next_round = time.monotonic() + interval

                        self.reap_dead_workers()

                        self.clear_old_cache_prompts()

                except Exception as e:
                    logger.error(f"Exception in monitor models: {e}")
 
        thread = threading.Thread(target=execute, daemon=True)
        thread.start()
        logger.info("Models Monitor running.")


    def is_process_alive(self, process):

        if isinstance(process, subprocess.Popen):
            poll = process.poll()
            if poll is None:
                return True
            else:
                return False
        
        else:
            return process.is_alive()


    def kill_process(self, process):

        process.kill()

        self.join_process(process, timeout=KILL_EXIT_WAIT_SECONDS)


    def get_process_exitcode(self, process):
        
        exitcode = process.returncode if isinstance(process, subprocess.Popen) else process.exitcode

        if isinstance(process, subprocess.Popen):
            exitcode = process.returncode
        else:
            exitcode = process.exitcode

        return exitcode


    def join_process(self, process, timeout = None):
        """Wait for the exit of the process. After `timeout` seconds this returns without an exception,
        and the process can still be alive. Exception: Process.join waits without a limit for a process
        that closed its file descriptors but did not exit."""
        if isinstance(process, subprocess.Popen):
            try:
                process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                pass
        else:
            process.join(timeout=timeout)

    def reap_dead_workers(self) -> None:
        """Remove the workers whose process died while the server runs (a crash of the runtime, the
        OOM killer)."""
        with self._load_lock:
            with self._workers_cond:
                candidates = list(self.workers.items())
            for model_name, worker in candidates:
                if self._is_worker_dead(worker):
                    self._drop_dead_worker_locked(model_name, worker)

    def _is_worker_dead(self, worker) -> bool:
        """True if the process of the worker exited or is about to, or if a request flagged the worker
        because its pipe closed without a result (TrackedConnection) or its connection to llama-server
        failed (server.py, _llama_server_failure), also when the process still looks alive. An int
        process is the -1 of a .gguf load that did not fit the NPU domains. _create_worker does not
        register such a worker, so the check is only a guard."""
        proc = worker.process
        if proc is None:
            return False
        if isinstance(proc, int):
            return True
        if worker.pipe_closed_without_result or _is_process_ending(proc):
            return True
        return not self.is_process_alive(proc) and self.get_process_exitcode(proc) is not None

    def _drop_dead_worker_locked(self, model_name, worker) -> None:
        """Remove a dead worker, but only if this Worker object is still the one registered under
        model_name. Caller must hold self._load_lock and not self._workers_cond, because this can
        wait for the process.

        A process that still runs gets ORPHAN_EXIT_WAIT_SECONDS to exit if its sentinel is ready, and
        DEAD_WORKER_EXIT_WAIT_SECONDS if only a request flagged the worker. If it still runs
        after that, the worker stays registered, because only a registered worker can be unloaded
        later. The flag is cleared, so the next request does not wait for a worker that was only
        flagged. If the sentinel is ready, the next request waits again."""
        proc = worker.process
        if not isinstance(proc, int):
            timeout = ORPHAN_EXIT_WAIT_SECONDS if _is_process_ending(proc) else DEAD_WORKER_EXIT_WAIT_SECONDS
            if not _wait_for_exit(lambda: self.is_process_alive(proc), timeout):
                logger.error(
                    f"Worker of model {model_name} (pid {proc.pid}) closed a connection to the server "
                    f"but is still running after {timeout} s: keeping it loaded."
                )
                worker.pipe_closed_without_result = False
                return
        if isinstance(worker.process, int):
            logger.warning(
                "Worker for model '%s' has no process (process=%s, its load started none); "
                "cleaning up stale entry.",
                model_name, worker.process,
            )
        else:
            logger.warning(
                "Worker for model '%s' died unexpectedly (exitcode=%s); "
                "cleaning up stale entry.",
                model_name, self.get_process_exitcode(worker.process),
            )
            try:
                self.join_process(worker.process, timeout=1)
            except Exception as e:
                logger.warning(f"Could not join the dead worker of model {model_name}: {e}")
        try:
            worker.task_queue.close()
        except Exception as e:
            logger.warning(f"Could not close the task queue of the dead worker of model {model_name}: {e}")
        with self._workers_cond:
            if self.workers.get(model_name) is worker:
                logger.info("Unloading model %s (reason: dead worker)", clean(model_name))
                del self.workers[model_name]
                self._state_changed_locked()

    def _wait_for_expired_model(self, limit) -> None:
        """Sleep until the time of the next idle model ends or until something changed
        (_state_changed_locked), at most `limit` seconds. Caller must hold neither lock."""
        with self._workers_cond:
            expiry_dates = [worker.worker_model_info.expires_at for name, worker in self.workers.items()
                            if not self.is_busy(name)]
            if expiry_dates:
                limit = min(limit, (min(expiry_dates) - datetime.now()).total_seconds())
            if limit > 0:
                self._workers_cond.wait(timeout=limit)

    def unload_expired_models(self) -> int | None:
        """Unload the models that were idle for too long. The idle time starts at the end of the last
        request, because end_request renews expires_at, or at the start of the load if no request
        came since."""
        # Worker objects and not only names, to notice an entry that was replaced since
        with self._workers_cond:
            now = datetime.now()
            expired_models = [
                (model, worker) for model, worker in self.workers.items()
                if now > worker.worker_model_info.expires_at and not self.is_busy(model)
            ]

        for model_name, worker in expired_models:
            logger.info(f"Detected expired model: {model_name}")
            try:
                with self._load_lock:
                    if self.workers.get(model_name) is worker and self._is_worker_dead(worker):
                        self._drop_dead_worker_locked(model_name, worker)
                # Does nothing if the worker is gone, became busy, was used or was replaced since the snapshot
                self._stop_if_idle(model_name, reason="idle", expected=worker, only_if=self._is_expired)
            except Exception as e:
                logger.error(f"Failed to stop expired worker {model_name}: {e}")

    @staticmethod
    def _is_expired(worker) -> bool:
        return datetime.now() > worker.worker_model_info.expires_at


    def clear_old_cache_prompts(self) -> int | None:

        files_to_delete = []

        for model in os.listdir(rkllama.config.get_path("models")):

            model_cache_dir = os.path.join(rkllama.config.get_path("models"), model, "cache")

            if os.path.exists(model_cache_dir) and os.path.isdir(model_cache_dir):

                for filename in os.listdir(model_cache_dir):

                    file_path = os.path.join(model_cache_dir, filename)
                    
                    if os.path.isfile(file_path):

                        last_modified = os.path.getmtime(file_path)
                            
                        if (time.time() - last_modified) > int(rkllama.config.get('model', 'max_days_prompt_cache')) * 86400:
                            logger.info(f"Prompt Cache file {filename} from model {model} is older than {int(rkllama.config.get('model', 'max_days_prompt_cache'))} days.")
                            files_to_delete.append(file_path)

        for prompt_file in files_to_delete:
            logger.info(f"Deleting Prompt Cache file {prompt_file}...")
            os.remove(prompt_file)


    def free_base_domain_ids(self, highest_first=False) -> list:
        """The NPU domains from 1 to max_number_models_loaded_in_memory that no worker uses. Domain 0
        belongs to the RKNN models."""
        used_base_domain_ids = [domain for model in self.workers.keys() for domain in self.workers[model].worker_model_info.base_domain_id]

        max_domain_id = int(rkllama.config.get("model", "max_number_models_loaded_in_memory"))

        if highest_first:
            candidates_range = range(max_domain_id, 0, -1)
        else:
            candidates_range = range(1, max_domain_id + 1)
        
        available_domains = []
        for candidate in candidates_range:
            if candidate not in used_base_domain_ids:
                available_domains.append(candidate)
        return available_domains


    def tokenizer(self, model_name, load):
        """The tokenizer of a loaded model. ``load()`` runs once for each Worker object, also with
        parallel first requests, and an exception is not cached. No manager lock is held during
        ``load()``, so requests to other loaded models do not wait for it.

        If the model was unloaded in spite of the busy mark of the request (see self._busy),
        ``load()`` runs without a cache."""
        with self._workers_cond:
            worker = self.workers.get(model_name)
        if worker is None:
            return load()
        with worker.tokenizer_lock:
            if worker.tokenizer is None:
                worker.tokenizer = load()
            return worker.tokenizer

    def loaded_context_length(self, model_name):
        """The context length that a loaded .rkllm model was initialized with. None if the model is
        not loaded or is not an .rkllm model."""
        worker = self.workers.get(model_name)
        return worker.worker_model_info.num_ctx if worker else None

    def exists_model_loaded(self, model_name: str) -> bool:
        return model_name in self.workers.keys()


    def add_worker(self, model_name, model_path, model_dir, options=None, loaded_by=None) -> bool:
        """Load a model. Returns True if it is loaded, also by a parallel call, and False if the load
        failed. Raises ModelSlotsBusy if busy models hold each NPU domain for
        max_seconds_waiting_worker_response.

        Args:
            model_path (str): The .rkllm or .gguf file, None for an RKNN model
            options (dict): Only the .rkllm worker reads them
            loaded_by (str): The client that caused the load"""
        deadline = time.monotonic() + self._domain_wait_timeout()
        with self._workers_cond:
            self._loading.append(model_name)
        try:
            while True:
                with self._load_lock:
                    with self._workers_cond:
                        if model_name in self.workers:
                            return True
                    if is_rkllm_model(model_name) or is_gguf_model(model_name):
                        base_domain_ids, generation = self._make_room_for(model_name)
                    else:
                        # All RKNN models share domain 0
                        base_domain_ids, generation = [0], None
                    if base_domain_ids:
                        return self._create_worker(model_name, base_domain_ids, model_path, model_dir, options, loaded_by)
                # Wait without the load lock, so unloads, the removal of dead workers and loads of RKNN
                # models can run
                self._wait_for_free_domain(model_name, generation, deadline)
        finally:
            self._end_loading(model_name)

    def _end_loading(self, model_name) -> None:
        with self._workers_cond:
            self._loading.remove(model_name)
            self._state_changed_locked()

    def _state_changed_locked(self) -> None:
        """Wake the loads that wait for an NPU domain, the unloads that wait for an idle model and the
        models monitor, which then looks for the next model that expires.
        Call it when a request or a load ended, or when a worker was registered or removed. Caller must
        hold self._workers_cond."""
        self._state_generation += 1
        self._workers_cond.notify_all()

    def begin_request(self, model_name) -> bool:
        """Mark a model busy for one request. Returns False if the model is not loaded."""
        with self._workers_cond:
            if model_name not in self.workers:
                return False
            self._busy[model_name] = self._busy.get(model_name, 0) + 1
            return True

    def set_model_loader(self, loader) -> None:
        """Register how load_and_begin_request() loads a model: loader(model_name, options) returns
        None on success or an error message. An exception that it raises passes through."""
        self._model_loader = loader

    def load_and_begin_request(self, model_name, options=None, request_id=None):
        """Mark a model busy for one request, and load it first if it is not loaded, if its process
        died or if its process does not fit the model folder (_unload_if_type_changed). Returns None if
        the caller must call end_request, or an error message if the model is not marked busy. Raises
        ModelSlotsBusy like add_worker and _unload_if_type_changed.

        The busy mark comes before the load, so a parallel load of another model cannot unload the
        new model before this request uses it. For a loaded model whose process fits the folder, this
        call takes only self._workers_cond, so it does not wait for the load or unload of another
        model."""
        self._unload_if_type_changed(model_name)
        with self._workers_cond:
            worker = self.workers.get(model_name)
            dead = worker is not None and self._is_worker_dead(worker)
            if worker is not None and not dead:
                _log_request(request_id, "model reused", model_name)
                self._busy[model_name] = self._busy.get(model_name, 0) + 1
                return None
            self._busy[model_name] = self._busy.get(model_name, 0) + 1
            # Also here and not only in add_worker: the removal of a dead worker wakes an unload before
            # add_worker starts
            self._loading.append(model_name)
        marked = False
        try:
            reloaded_after_death = False
            if dead:
                with self._load_lock:
                    self._drop_dead_worker_locked(model_name, worker)
                reloaded_after_death = model_name not in self.workers
            if model_name not in self.workers:
                if self._model_loader is None:
                    return f"Model '{model_name}' is not loaded."
                _log_request(request_id, "loading (reload after a dead worker)" if reloaded_after_death else "loading (not loaded)", model_name)
                error = self._model_loader(model_name, options)
                if error:
                    return error
                if model_name not in self.workers:
                    return f"Model '{model_name}' could not be loaded."
            marked = True
            return None
        finally:
            if not marked:
                self.end_request(model_name)
            self._end_loading(model_name)

    def _unload_if_type_changed(self, model_name) -> None:
        """Unload a model after its running requests end, if it runs in llama-server but its folder has
        no .gguf model any more, or if it runs in an .rkllm worker but its folder has a .gguf model.
        Raises ModelSlotsBusy, and the model stays loaded, if the requests do not end in
        max_seconds_waiting_worker_response. Caller must hold neither lock and have no running request
        of its own on this model, because the wait includes it."""
        worker = self.workers.get(model_name)
        if (worker is None or isinstance(worker.process, subprocess.Popen) == is_gguf_model(model_name)
                or self._is_rknn_worker(worker.worker_model_info)):
            return
        deadline = time.monotonic() + self._domain_wait_timeout()
        logged = False
        while not self._stop_if_idle(model_name, reason="file type", expected=worker):
            with self._workers_cond:
                # A parallel request already unloaded it
                if self.workers.get(model_name) is not worker:
                    return
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ModelSlotsBusy(
                        f"Cannot load the new file of model '{model_name}': the old file still has running "
                        f"requests, waited {self._domain_wait_timeout()} seconds. Try again later.")
                if self.is_busy(model_name):
                    if not logged:
                        logger.info(f"The file type of model {model_name} changed: a request waits for the running requests before the reload")
                        logged = True
                    self._workers_cond.wait(timeout=remaining)

    def end_request(self, model_name) -> None:
        """Undo one begin_request, restart the idle time of the model (Ollama docs/api.md, keep_alive:
        it counts from the end of the request) and wake the loads and unloads that wait. The end also
        counts as the last use, because a request without text sends no task to the worker."""
        with self._workers_cond:
            count = self._busy.get(model_name, 0) - 1
            if count > 0:
                self._busy[model_name] = count
            else:
                self._busy.pop(model_name, None)
            # In the same hold of the lock as the count, so the idle expiry does not see an idle model
            # with the old expiry date
            self.update_last_call_for_model(model_name)
            self._state_changed_locked()

    def is_busy(self, model_name) -> bool:
        return self._busy.get(model_name, 0) > 0

    def set_keep_alive(self, model_name, seconds) -> None:
        """Set how long a loaded model stays loaded after its last request, until a later call or the
        unload (Ollama server/sched.go, useLoadedRunner). Caller must hold a busy mark on the model, so
        that the end of its request starts the new time."""
        with self._workers_cond:
            worker = self.workers.get(model_name)
            if worker is not None:
                worker.worker_model_info.keep_alive = seconds

    @staticmethod
    def _keep_alive_of(worker_model_info) -> timedelta:
        if worker_model_info.keep_alive is not None:
            return timedelta(seconds=worker_model_info.keep_alive)
        return timedelta(minutes=int(rkllama.config.get("model", "max_minutes_loaded_in_memory")))

    def _eviction_order(self, worker_model_info):
        """Sort key: the model with the shortest keep_alive first, as in Ollama (server/sched.go,
        ByDurationAndName), and the least recently used one first if the times are equal."""
        return self._keep_alive_of(worker_model_info), worker_model_info.last_call

    def _domain_wait_timeout(self) -> int:
        return int(rkllama.config.get("model", "max_seconds_waiting_worker_response"))

    def _next_idle_llm_to_unload(self):
        """Name of the first .rkllm or .gguf model in _eviction_order without a running request, or None.
        RKNN models are left out, because they hold only domain 0."""
        candidates = [
            worker.worker_model_info for name, worker in self.workers.items()
            if any(domain != 0 for domain in worker.worker_model_info.base_domain_id) and not self.is_busy(name)
        ]
        if not candidates:
            return None
        return min(candidates, key=self._eviction_order).model

    def _make_room_for(self, model_name):
        """Find NPU domains for a new .rkllm or .gguf worker. If all are taken, unload the first
        idle model of these types in _eviction_order. Returns (free domains, None), or (None, generation)
        if all models of these types are busy: the caller waits for a change after that generation
        (_wait_for_free_domain). Caller must hold self._load_lock and not self._workers_cond.

        The victim is chosen and removed from self.workers under one hold of self._workers_cond, so
        no request can mark it busy in between. Its process stops after that, still under
        self._load_lock, so no load takes its domain during the stop."""
        while True:
            with self._workers_cond:
                free_domains = self.free_base_domain_ids(highest_first=True)
                if free_domains:
                    return free_domains, None
                victim = self._next_idle_llm_to_unload()
                if victim is None:
                    return None, self._state_generation
                victim_worker = self.workers.pop(victim)
            logger.info(f"All NPU domains in use: unloading idle model {victim} to load {model_name}")
            self._stop_worker_locked(victim, reason="slot", worker=victim_worker)

    def _wait_for_free_domain(self, model_name, generation, deadline) -> None:
        """Sleep until something changed after `generation` (_state_changed_locked), at most until
        `deadline`. Raises ModelSlotsBusy if the deadline has already passed. Caller must hold
        neither lock."""
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            limit = rkllama.config.get("model", "max_number_models_loaded_in_memory")
            raise ModelSlotsBusy(
                f"Cannot load model '{model_name}': all {limit} model slots (max_number_models_loaded_in_memory) "
                f"are taken by models with running requests, waited {self._domain_wait_timeout()} seconds. Try again later."
            )
        logger.info(f"All NPU domains in use by busy models: model {model_name} waits for one to finish")
        with self._workers_cond:
            if self._state_generation == generation:
                self._workers_cond.wait(timeout=remaining)

    def _create_worker(self, model_name, base_domain_ids, model_path, model_dir, options, loaded_by) -> bool:
        """Start and register the worker of a model. Returns False if the load failed. Caller must hold
        self._load_lock and not self._workers_cond, because the start can take long."""
        worker_model = Worker(model_name,base_domain_ids[0],loaded_by=loaded_by)

        if not self.is_memory_available_for_model(worker_model.worker_model_info.size):
            self.unload_oldest_models_from_memory(worker_model.worker_model_info.size)

        if not is_rkllm_model(model_name) and not is_gguf_model(model_name) and not self.is_memory_available_for_rknn_model(worker_model.worker_model_info.size):
            self.unload_oldest_rknn_models_from_memory(worker_model.worker_model_info.size)

        # Read before the start, so an error here leaves no process behind
        file_format = "rkllm" if is_rkllm_model(model_name) else "gguf" if is_gguf_model(model_name) else "rknn"
        files = sorted(get_rknn_onnx_files_from_model(model_dir)) if file_format == "rknn" else [model_path]
        file_names = ",".join(os.path.relpath(file, model_dir) for file in files if file)
        file_fact = f" file={clean(file_names)}" if file_names else ""

        started = time.monotonic()
        model_loaded = worker_model.create_worker_process(base_domain_ids, model_path, model_dir, options)
        duration_ms = round((time.monotonic() - started) * 1000)
        facts = (f"{clean(model_name)}: format={file_format}{file_fact} "
                 f"{self._memory_facts(worker_model.worker_model_info)} duration_ms={duration_ms}")

        if not model_loaded:
            with self._workers_cond:
                others = [f"{clean(name)} ({self._memory_facts(worker.worker_model_info)})"
                          for name, worker in self.workers.items()]
            # The runtime returns only -1, also if the other models leave too little NPU address space
            logger.error(f"Could not load model {facts}. Other loaded models: {', '.join(others) or 'none'}")
            return False
        else:    
            with self._workers_cond:
                self.workers[model_name] = worker_model
                self._state_changed_locked()
            logger.info(f"Worker for model {model_name} created and running...")
            logger.info(f"Loaded model {facts}")
            return True

    @staticmethod
    def _memory_facts(info) -> str:
        num_ctx = "" if info.num_ctx is None else f" num_ctx={info.num_ctx}"
        return f"size={info.size}{num_ctx} domains={','.join(map(str, info.base_domain_id))}"

    def unload_oldest_rknn_models_from_memory(self, memory_required):
        """Unload idle RKNN models, least recently used first, until memory_required bytes fit into
        the budget of domain 0. Busy models stay, so it can end without enough memory. The caller goes
        on in that case."""
        with self._workers_cond:
            worker_rknn_models_info = [ self.workers[model].worker_model_info for model in self.workers.keys() if self._is_rknn_worker(self.workers[model].worker_model_info) and not self.is_busy(model)]

        for worker_rknn_model_info in sorted(worker_rknn_models_info, key=attrgetter('last_call')):
            logger.info(f"Unloading RKNN model {worker_rknn_model_info.model} to gain free memory (at least {memory_required})")
            if not self._stop_if_idle(worker_rknn_model_info.model, reason="memory"):
                logger.info(f"RKNN model {worker_rknn_model_info.model} is busy or already unloaded: not unloaded for memory")
                continue

            time.sleep(1)

            if self.is_memory_available_for_rknn_model(memory_required):
                break

    def unload_oldest_models_from_memory(self, memory_required):
        """Unload idle models in _eviction_order until memory_required bytes fit into the RAM
        with the margin of is_memory_available_for_model. Busy models stay, so it can end without
        enough memory. The caller goes on in that case."""
        with self._workers_cond:
            worker_models_info = [ self.workers[model].worker_model_info for model in self.workers.keys() if not self.is_busy(model) ]

        for worker_model_info in sorted(worker_models_info, key=self._eviction_order):
            logger.info(f"Unloading model {worker_model_info.model} to gain free memory (at least {memory_required})")
            if not self._stop_if_idle(worker_model_info.model, reason="memory"):
                logger.info(f"Model {worker_model_info.model} is busy or already unloaded: not unloaded for memory")
                continue

            # The next check reads the available RAM of the system: give it time to change
            time.sleep(1)

            if self.is_memory_available_for_model(memory_required):
                break


    def unload_all_rknn_models_from_memory(self):
        """Unload all idle RKNN models. Busy ones stay."""

        with self._workers_cond:
            rknn_worker_models = [ model for model in self.workers.keys() if self._is_rknn_worker(self.workers[model].worker_model_info) and not self.is_busy(model) ]

        for model_name in rknn_worker_models:
            
            logger.info(f"Unloading RKNN model {model_name} to gain free memory in RKNN domain")
            if not self._stop_if_idle(model_name, reason="memory"):
                logger.info(f"RKNN model {model_name} is busy or already unloaded: not unloaded for memory")
                continue

            time.sleep(1)


    def is_memory_available_for_model(self, model_size) -> bool:
        # "available" already contains the free memory
        return psutil.virtual_memory().available > (model_size * 1.20)
    

    @staticmethod
    def _is_rknn_worker(worker_model_info) -> bool:
        """True for a worker on NPU domain 0, which all RKNN models share. The .rkllm and .gguf workers
        get domains from 1 up (free_base_domain_ids), so the size of their model does not count
        against domain 0."""
        return worker_model_info.base_domain_id == [0]


    def is_memory_available_for_rknn_model(self, model_size) -> bool:
        """True if a model of model_size bytes fits next to the loaded RKNN models into NPU domain 0.
        The check assumes that the domain has 4 GB."""
        with self._workers_cond:
            rknn_worker_models_info = [ self.workers[model].worker_model_info for model in self.workers.keys() if self._is_rknn_worker(self.workers[model].worker_model_info) ]

        current_used_memory_by_rknn = 0
        for rknn_model_info in rknn_worker_models_info:
            current_used_memory_by_rknn = current_used_memory_by_rknn + rknn_model_info.size

        logger.debug(f"Current memory used by RKNN models loaded: {current_used_memory_by_rknn}")
        if  model_size >  (4000000000 - current_used_memory_by_rknn):
            return False
        else:
            return True


    def _send_task_to(self, worker, model_name, task, request_id=None):
        """Send a task to this Worker object and return the pipe for the answer. Pass a request_id only
        for an .rkllm worker: run_rkllm_worker takes it as an optional last element of the task
        tuple, and the tuple of run_rknn_worker has a fixed length."""
        parent_conn, child_conn = Pipe()

        worker.task_queue.put((child_conn,) + task + ((request_id,) if request_id is not None else ()))
        _log_request(request_id, "queued", model_name)

        self.update_last_call_for_model(model_name)

        return parent_conn

    
    def _send_tracked_task(self, model_name, task, before_send=None, request_id=None):
        """Send a task and return its pipe as a TrackedConnection. The model is busy until that pipe
        is closed. Raises ApiError 500 if the model is not loaded.

        ``before_send`` runs first, with the model already busy. If ``task`` is callable, it builds
        the task from the result of ``before_send``."""
        if not self.begin_request(model_name):
            raise _not_loaded_error(model_name)
        try:
            prepared = before_send() if before_send is not None else None
            # The reader watches the process of the Worker object that got the task, also if the model
            # is unloaded or loaded again later
            worker = self.workers.get(model_name)
            if worker is None:
                raise _not_loaded_error(model_name)
            parent_conn = self._send_task_to(worker, model_name, task(prepared) if callable(task) else task, request_id)
        except BaseException:
            self.end_request(model_name)
            raise
        return TrackedConnection(parent_conn, lambda: self.end_request(model_name), worker, request_id)

    def update_last_call_for_model(self, model_name):
        worker = self.workers.get(model_name)
        if worker is None:
            logger.debug(f"Model {model_name} is not loaded: last call not updated")
            return

        worker.worker_model_info.last_call = datetime.now()

        self.update_expiration_date_for_model(model_name)


    def update_expiration_date_for_model(self, model_name):
        worker = self.workers.get(model_name)
        if worker is None:
            logger.debug(f"Model {model_name} is not loaded: expiration not updated")
            return

        worker.worker_model_info.expires_at = datetime.now() + self._keep_alive_of(worker.worker_model_info)


    def stop_worker(self, model_name, timeout=30, reason=None):
        """Unload a model, also if it is busy (_stop_worker_locked)."""
        with self._load_lock:
            self._stop_worker_locked(model_name, timeout, reason)

    def _stop_if_idle(self, model_name, reason, expected=None, only_if=None, timeout=None) -> bool:
        """Unload a model only if it has no running request. Returns False if it is busy, not loaded,
        not the `expected` worker or refused by `only_if`. Caller must not hold self._workers_cond.

        The idle check and the removal from self.workers happen in one hold of self._workers_cond,
        so no request can mark the model busy in between.

        Args:
            reason, timeout: See _stop_worker_locked. A timeout of None means its default
            expected (Worker): Unload only this Worker object, not a later one of the same model
            only_if: Called with the Worker while both locks are held. If it returns False, the model
                stays loaded"""
        with self._load_lock:
            with self._workers_cond:
                worker = self.workers.get(model_name)
                if worker is None or self.is_busy(model_name):
                    return False
                if expected is not None and worker is not expected:
                    return False
                if only_if is not None and not only_if(worker):
                    return False
                del self.workers[model_name]
            if timeout is None:
                self._stop_worker_locked(model_name, reason=reason, worker=worker)
            else:
                self._stop_worker_locked(model_name, timeout, reason=reason, worker=worker)
            return True

    def unload_when_idle(self, model_name, reason="api", timeout=None) -> None:
        """Unload a model after its running loads and requests end, also those that start during the
        wait. If it still loads or is still busy after `timeout` seconds (default
        max_seconds_waiting_worker_response), stop it anyway (stop_worker). That stop needs
        self._load_lock, so it waits for a load that holds the lock. A load that still waits for the
        lock or for an NPU domain has no worker to stop, so its model can be loaded afterwards.

        Caller must hold neither lock. The wait does not release self._load_lock, which other loads
        and unloads need. After the wait, this method takes self._load_lock, which must come before
        self._workers_cond. The caller must have no running request of its own on this model, because
        the wait includes it."""
        if timeout is None:
            timeout = self._domain_wait_timeout()
        deadline = time.monotonic() + timeout
        while True:
            with self._workers_cond:
                while model_name in self._loading or (model_name in self.workers and self.is_busy(model_name)):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    self._workers_cond.wait(timeout=remaining)
                still_loading = model_name in self._loading
                if model_name not in self.workers and not still_loading:
                    return
                still_busy = self.is_busy(model_name)
            if still_loading or still_busy:
                if still_loading:
                    logger.warning(
                        "Model %s still loads after %s seconds, the limit of the wait (unload reason: %s). "
                        "An 'Unloading model' line follows only if it is stopped.",
                        clean(model_name), timeout, reason)
                else:
                    logger.warning(
                        "Model %s still has running requests after %s seconds (unload reason: %s): stopping it anyway.",
                        clean(model_name), timeout, reason)
                self.stop_worker(model_name, reason=reason)
                return
            # False if a request started or the model was unloaded since the wait: look again
            if self._stop_if_idle(model_name, reason=reason):
                return

    def _stop_worker_locked(self, model_name, timeout=30, reason=None, worker=None):
        """Unload a model, also if it is busy. Caller must hold self._load_lock and not
        self._workers_cond. The worker leaves self.workers first, so a new request loads the model
        again and does not go to the queue of a worker that stops.

        Args:
            timeout (int): Seconds to wait for the exit of the process before the kill. Running and
                queued tasks can end in this time. 0 kills at once. A .gguf worker is always killed
                at once
            reason (str): For the log line of the unload
            worker (Worker): The worker, if the caller already removed it from self.workers"""
        if worker is None:
            with self._workers_cond:
                worker = self.workers.pop(model_name, None)
            if worker is None:
                return
        try:
            self._shut_down_worker(model_name, worker, timeout, reason)
        finally:
            with self._workers_cond:
                self._state_changed_locked()

    def _shut_down_worker(self, model_name, worker, timeout, reason):
        """Stop the process of a worker that is no longer in self.workers."""
        logger.info("Unloading model %s (reason: %s)", clean(model_name), reason or "unspecified")
        process = worker.process
        task_queue = worker.task_queue
        
        # The type comes from the worker and not from the model folder, which can be gone by now
        is_llama_server = isinstance(process, subprocess.Popen)

        # llama-server does not read the task queue
        if not is_llama_server:
            try:
                if self._is_rknn_worker(worker.worker_model_info):
                    task_queue.put((None, WORKER_TASK_UNLOAD_MODEL, None))
                else:
                    task_queue.put((None, WORKER_TASK_UNLOAD_MODEL, None, None, None, None))
            except Exception as e:
                logger.warning(f"Could not send unload command to worker {model_name}: {e}")

            try:
                if process is not None and self.is_process_alive(process):
                    self.join_process(process,timeout=timeout)
            except Exception as e:
                logger.error(f"Could not wait for the exit of worker {model_name}: {e}")

        if process is not None and self.is_process_alive(process):
            if timeout == 0:
                logger.info(f"Killing worker {model_name} without waiting (reason: {reason}).")
            elif not is_llama_server:
                logger.warning(
                    f"Worker {model_name} did not exit within {timeout}s, "
                    "sending SIGKILL to reclaim resources."
                )
            try:
                self.kill_process(process)
            except Exception as e:
                logger.error(f"Failed to kill worker {model_name}: {e}")

        if process is not None and self.is_process_alive(process):
            logger.error(
                f"Worker {model_name} (pid {process.pid}) is still alive {KILL_EXIT_WAIT_SECONDS} s after SIGKILL. "
                "It keeps its memory and its NPU domain."
            )
        else:
            logger.info(f"Worker {model_name} stopped.")

        try:
            task_queue.close()
        except Exception:
            pass

    def stop_all(self, reason="shutdown"):
        """Unload all models. For the reason "api", also the models that still load, and wait for the
        running loads and requests of each model before its stop (unload_when_idle). All these waits share one deadline,
        max_seconds_waiting_worker_response after the call. The stops also use up this time, but a
        stop can run past the deadline.

        For a shutdown, kill all child processes at once, as Ollama does (server/sched.go,
        unloadAllRunners, and llm/llama_server.go, stopProcess). This takes no lock, because a running
        load holds self._load_lock until its end."""
        if reason == "api":
            deadline = time.monotonic() + self._domain_wait_timeout()
            with self._workers_cond:
                model_names = list(dict.fromkeys([*self.workers, *self._loading]))
            for model_name in model_names:
                self.unload_when_idle(model_name, reason=reason, timeout=max(0.0, deadline - time.monotonic()))
            return
        self._shutting_down = True
        for model_name in list(self.workers.keys()):
            logger.info("Unloading model %s (reason: %s)", clean(model_name), reason)
        alive = _kill_child_processes()
        if alive:
            logger.warning(
                "Child process(es) pid=%s still alive %d s after SIGKILL. They keep their memory and their NPU domain.",
                ", ".join(str(process.pid) for process in alive), KILL_EXIT_WAIT_SECONDS,
            )
        else:
            logger.info("All child processes are gone.")


    def clear_cache_worker(self, model_name):
        if model_name in self.workers.keys():
            self.workers[model_name].task_queue.put((None, WORKER_TASK_CLEAR_CACHE,None,None,None,None))
            


    def inference(self, model_name, prompt_input, prompt_cache_file, options, request_id=None):
        """Queue an inference and return its pipe (_send_tracked_task). prompt_input is a list of token
        ids. Raises ApiError 500 if the model is not loaded."""
        if model_name in self.workers.keys():
            model_input = (prompt_input, prompt_cache_file)
            
            parent_conn = self._send_tracked_task(model_name, (WORKER_TASK_INFERENCE,RKLLMInferMode.RKLLM_INFER_GENERATE, RKLLMInputType.RKLLM_INPUT_TOKEN, model_input, options), request_id=request_id)
            
            # Queued behind the inference, so the worker clears the KV cache after this answer. With a
            # prompt_cache_file, the next turn of the chat can load the cache from the saved file
            self.clear_cache_worker(model_name)

            return parent_conn

        raise _not_loaded_error(model_name)


    def embedding(self, model_name, text_input, prompt_cache_file = None, options = None, request_id=None):
        """Queue an embedding of a text and return its pipe (_send_tracked_task). Raises ApiError 500
        if the model is not loaded."""
        if model_name in self.workers.keys():
            model_input = (text_input, prompt_cache_file)

            parent_conn = self._send_tracked_task(model_name, (WORKER_TASK_EMBEDDING,RKLLMInferMode.RKLLM_INFER_GET_LAST_HIDDEN_LAYER, RKLLMInputType.RKLLM_INPUT_PROMPT, model_input, options), request_id=request_id)
            
            return parent_conn

        raise _not_loaded_error(model_name)

    def multimodal(self, model_name, prompt_input, images, prompt_cache_file, options, request_id=None):
        """inference() for a text prompt with images. Runs the vision encoder first and waits for it.
        Raises like vision_encoder_settings, like get_images_embed if the encoder fails, and ApiError 500
        if the model is not loaded or N_IMAGE_TOKENS does not match the encoder."""

        if model_name in self.workers.keys():

            model_encoder_path, image_width, image_height, n_image_tokens = vision_encoder_settings(model_name)
            num_images = len(images)

            def encode_images():
                try:
                    image_embed = self.get_images_embed(model_name, model_encoder_path, images, image_width, image_height)
                except RuntimeError as e:
                    if model_name not in self.workers:
                        raise _not_loaded_error(model_name) from e
                    raise

                # The runtime gets the counts but no buffer size, so it cannot detect missing tokens
                tokens = image_embed.size // image_embed.shape[-1]
                if tokens != n_image_tokens * num_images:
                    message = (f"The vision encoder of model '{model_name}' gave {tokens} image tokens for {num_images} "
                               f"image(s), but N_IMAGE_TOKENS={n_image_tokens} in the Modelfile needs "
                               f"{n_image_tokens * num_images}")
                    logger.error(message)
                    raise ApiError(500, message)

                return (prompt_input, image_embed, n_image_tokens, image_width, image_height, num_images, prompt_cache_file)

            parent_conn = self._send_tracked_task(
                model_name,
                lambda model_input: (WORKER_TASK_INFERENCE,RKLLMInferMode.RKLLM_INFER_GENERATE, RKLLMInputType.RKLLM_INPUT_MULTIMODAL, model_input, options),
                before_send=encode_images,
                request_id=request_id,
            )
            
            # Queued behind the inference, see inference()
            self.clear_cache_worker(model_name)
            
            return parent_conn

        raise _not_loaded_error(model_name)


    def get_images_embed(self, model_name, model_encoder_path, images, image_width, image_height):
        """Run the vision encoder in the worker of the model and return the image embedding. Raises
        ApiError 400 for an image that cannot be used, else like _run_rknn_task. The caller must hold the
        busy mark of the model, because the unload for memory in this method skips only busy models."""
        model_encoder_size = os.path.getsize(model_encoder_path)
        if not self.is_memory_available_for_model(model_encoder_size):
            self.unload_oldest_models_from_memory(model_encoder_size)
        # The encoder runs in NPU domain 0, as the RKNN models do
        if not self.is_memory_available_for_rknn_model(model_encoder_size):
            self.unload_oldest_rknn_models_from_memory(model_encoder_size)

        model_input = (model_encoder_path, images, image_width, image_height)
        answer = self._run_rknn_task(model_name, (WORKER_TASK_VISION_ENCODER, None, None, model_input, None), "vision encoder")
        if isinstance(answer, tuple) and answer[0] == WORKER_BAD_IMAGE:
            raise ApiError(400, answer[1], type="invalid_request_error")
        return answer


    def generate_image(self, model_name,model_dir, prompt, size, num_images, seed, num_inference_steps, guidance_scale):
        """Generate the images one after the other, each in a new process. Raises like
        run_rknn_process if one of them fails. Caller must hold self.image_lock."""

        image_list = []

        # Make room in NPU domain 0, which the image models share with the RKNN workers
        self.unload_all_rknn_models_from_memory()

        for image in range(num_images):
            # The kill of the running image process frees the lock for a request that waits, and a process
            # that starts after the last search of _kill_child_processes outlives the server
            if self._shutting_down:
                raise RuntimeError("The server is shutting down.")

            image_seed = (seed + image) % 2**32

            model_input = (model_dir, prompt, size, image_seed, num_inference_steps, guidance_scale)

            image_list.append(run_rknn_process(model_name, WORKER_TASK_GENERATE_IMAGE,model_input))
    
        return image_list


    def _run_rknn_task(self, model_name, task, what):
        """Send an RKNN task and return the answer of the worker. The busy mark of this task ends when
        the method returns or raises, also after a timeout, when the worker can still run the task.
        Raises TimeoutError if no answer comes within max_seconds_waiting_worker_response, ApiError 500
        if the model is not loaded, and RuntimeError if the worker reports an error or exits without a
        result."""
        timeout = int(rkllama.config.get('model', 'max_seconds_waiting_worker_response'))
        parent_pipe = self._send_tracked_task(model_name, task)
        try:
            if not parent_pipe.poll(timeout):
                logger.error(f"No response received by the Worker of the model {model_name} in {timeout} seconds.")
                raise TimeoutError(f"The worker of model '{model_name}' did not answer the {what} task within {timeout} seconds.")
            try:
                answer = parent_pipe.recv()
            except (EOFError, OSError) as e:
                logger.error(f"The {what} task of model {model_name} failed: {e}")
                raise WorkerDeadError(f"The worker of model '{model_name}' failed the {what} task. Check the rkllama server log.") from e
        finally:
            parent_pipe.close()

        if isinstance(answer, str) and answer == WORKER_TASK_ERROR:
            logger.error(f"The worker of model {model_name} reported an error for the {what} task.")
            raise RuntimeError(f"The worker of model '{model_name}' failed the {what} task. Check the rkllama server log.")
        return answer

    def generate_speech(self, model_name, model_dir, input,voice,response_format,stream_format,speed):
        """Returns the audio bytes and their media type. Raises like _run_rknn_task."""
        model_input = (model_dir, input,voice,response_format,stream_format,speed)
        return self._run_rknn_task(model_name, (WORKER_TASK_GENERATE_SPEECH, model_input), "speech")

    def generate_transcription(self, model_name, model_dir, file, language, response_format):
        """Returns the text. Raises like _run_rknn_task."""
        model_input = (model_dir, file, language)
        return self._run_rknn_task(model_name, (WORKER_TASK_GENERATE_TRANSCRIPTION, model_input), "transcription")

    def generate_translation(self, model_name, model_dir, file, language, response_format):
        """Returns the text. Raises like _run_rknn_task."""
        model_input = (model_dir, file, language)
        return self._run_rknn_task(model_name, (WORKER_TASK_GENERATE_TRANSLATION, model_input), "translation")
                


class WorkerModelInfo:
    def __init__(self, model_name, base_domain_id, loaded_by=None):
        self.model = model_name
        self.size = get_model_size(model_name)
        self.expires_at = datetime.now() + timedelta(minutes=int(rkllama.config.get("model", "max_minutes_loaded_in_memory")))
        # In seconds, set by set_keep_alive. None: max_minutes_loaded_in_memory counts
        self.keep_alive = None
        self.loaded_at = datetime.now()
        self.base_domain_id = [base_domain_id]
        self.last_call = datetime.now()
        self.loaded_by = loaded_by or "unknown"
        self.llama_cpp_port = (19990 + base_domain_id) if is_gguf_model(model_name) else None 
        # The context length that an .rkllm model was loaded with, None for other models. A later
        # request cannot change it
        self.num_ctx = None
                        
      
class Worker:
    def __init__(self, model_name, base_domain_id, loaded_by=None):
        self.worker_model_info = WorkerModelInfo(model_name=model_name, base_domain_id=base_domain_id, loaded_by=loaded_by)
        self.process = None
        self.task_queue = Queue()
        # Set by TrackedConnection, and for llama-server by _llama_server_failure (server.py), also if
        # the process still runs. Cleared by _drop_dead_worker_locked
        self.pipe_closed_without_result = False
        # Loaded by the first request that needs it (WorkerManager.tokenizer)
        self.tokenizer = None
        self.tokenizer_lock = threading.Lock()


    def create_worker_process(self, base_domain_ids, model_path, model_dir, options=None) -> bool:
            """Start the process of the model and wait for the result of the load. Returns False if the
            load failed or gave no result in time."""
            result_queue = Queue()

            if is_gguf_model(self.worker_model_info.model):
                
                try:
                    # No other .rkllm or .gguf model can use a domain that this model gets, so each try
                    # adds only one, and only if the weights did not fit (-1)
                    domains_assigned = []
                    for domain in base_domain_ids:
                        domains_assigned.append(domain)
                        self.worker_model_info.base_domain_id = domains_assigned
                        logger.debug(f"Trying to create the process for the worker for model {self.worker_model_info.model} with IOMMU domains {domains_assigned}")
                        self.process = run_llama_cpp_model_server(self.worker_model_info.model, model_dir,model_path,self.worker_model_info.llama_cpp_port,domains_assigned)
                        if isinstance(self.process, int) and self.process == -1:
                            continue

                        break
                    else:
                        logger.error(f"Cannot load the GGUF model {self.worker_model_info.model}: its weights do not fit the NPU domains {domains_assigned} (each holds about 2 GiB). Free NPU domains (max_number_models_loaded_in_memory) and load it again.")
                        return False

                    return True

                except Exception:
                    logger.exception(f"Cannot load the GGUF model {self.worker_model_info.model}")
                    return False
                
            if is_rkllm_model(self.worker_model_info.model): 
                self.worker_model_info.num_ctx = context_length_from_options(options)
                self.process = Process(target=run_rkllm_worker, args=(self.worker_model_info.model, self.task_queue, result_queue, model_path, model_dir, options, base_domain_ids[0]))
            
            else:
                self.process = Process(target=run_rknn_worker, args=(self.worker_model_info.model, self.task_queue, result_queue, model_dir, options))
                
            self.process.start() 

            creation_status = self._wait_for_load_result(result_queue)
            result_queue.close()

            if creation_status == WORKER_TASK_ERROR:
                self.process.terminate()
                if not _wait_for_exit(self.process.is_alive, DEAD_WORKER_EXIT_WAIT_SECONDS):
                    self.process.kill()
                    if not _wait_for_exit(self.process.is_alive, KILL_EXIT_WAIT_SECONDS):
                        logger.error(
                            f"The worker process of the model {self.worker_model_info.model} (pid {self.process.pid}) is still "
                            f"alive {KILL_EXIT_WAIT_SECONDS} s after SIGKILL. It keeps its memory and its NPU domain."
                        )
                return False
            
            return True

    def _wait_for_load_result(self, result_queue):
        """Return what the worker process reports about its load, or WORKER_TASK_ERROR if it ends
        without a report or sends none within max_seconds_waiting_worker_response."""
        model_name = self.worker_model_info.model
        timeout = int(rkllama.config.get('model', 'max_seconds_waiting_worker_response'))
        deadline = time.monotonic() + timeout
        while True:
            # Checked before the read, because a process that ended can have sent its result
            ending = _is_process_ending(self.process) or not self.process.is_alive()
            try:
                return result_queue.get(timeout=min(0.25, max(0, deadline - time.monotonic())))
            except Empty:
                if ending:
                    if _wait_for_exit(self.process.is_alive, ORPHAN_EXIT_WAIT_SECONDS):
                        logger.error(f"The worker process of the model {model_name} exited (exitcode={self.process.exitcode}) during the load.")
                    else:
                        logger.error(f"The worker process of the model {model_name} (pid {self.process.pid}) closed its files during the load "
                                     f"but is still running after {ORPHAN_EXIT_WAIT_SECONDS} s.")
                    return WORKER_TASK_ERROR
                if time.monotonic() >= deadline:
                    logger.error(f"No response received creating the Worker of the model {model_name} in {timeout} seconds.")
                    return WORKER_TASK_ERROR
