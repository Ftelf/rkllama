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
import random
import ctypes
import io
import atexit
import subprocess
import configparser
from multiprocessing import Process, Queue, Pipe, parent_process
from multiprocessing.connection import wait



# --- Orphan-safe worker helpers -------------------------------------------
#
# Worker processes are multiprocessing.Process children. If the parent dies
# uncleanly (SIGKILL, crash, power loss), these children survive as orphans
# owned by init (PID 1) and keep holding NPU memory until manually killed.
# Three mitigations run together to prevent this:
#
#   1. Each worker calls prctl(PR_SET_PDEATHSIG, SIGTERM) on Linux so the
#      kernel sends it SIGTERM the moment its parent dies.
#   2. The parent installs signal handlers + atexit to tear down all workers
#      on clean shutdown.
#   3. On startup, the parent scans for rkllama_server processes whose PPID
#      is 1 (orphaned from a previous run) and kills them.

PR_SET_PDEATHSIG = 1

# How long _kill_orphaned_workers waits for the killed orphans to exit. The reap runs at
# the import of server.py, shortly before the server binds. Without the wait, a restarted
# server failed with "Address already in use" (rk-sbox record C-178). The cause is probably
# that the orphan, forked from the old server, still holds the inherited listening socket
# until its last thread exits (board data, rk-sbox C-178 and C-179, fit this; not proven).
# Measured on RK3588: 0.9 s for a 2B worker, about 2.1 s for a 4B worker. 15 s leaves room
# for larger models.
ORPHAN_EXIT_WAIT_SECONDS = 15


def _set_parent_death_signal():
    """No-op: PR_SET_PDEATHSIG is bound to the forking *thread*, not the
    process (see ``man 2 prctl``). Flask runs with ``threaded=True``, so
    enabling it kills the worker as soon as its request-thread exits
    (upstream issue ``#117``, commit ``3b99350``). Orphan cleanup is handled by
    ``_kill_orphaned_workers``.
    """
    return


def _kill_orphaned_workers():
    """Find and kill any rkllama_server worker processes orphaned by a
    previous run (adopted by init, PID 1).

    Only matches processes whose cmdline contains ``rkllama_server``, so
    unrelated python processes are left alone. Called once at parent
    startup. Returns only when the killed orphans are gone or
    ORPHAN_EXIT_WAIT_SECONDS has passed, so that the orphans are gone
    before the server binds (they probably still hold the old listening
    socket they inherited).
    """
    my_pid = os.getpid()
    killed = []
    for proc in psutil.process_iter(["pid", "ppid", "cmdline"]):
        try:
            info = proc.info
            if info["pid"] == my_pid:
                continue
            if info["ppid"] != 1:  # only orphans
                continue
            cmd = info.get("cmdline") or []
            if not any("rkllama_server" in (a or "") for a in cmd):
                continue
            logger.warning(
                "Killing orphaned rkllama worker pid=%s (cmd=%s)",
                info["pid"], " ".join(cmd[:3]),
            )
            proc.kill()
            killed.append(proc)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    if not killed:
        return
    # kill() only sends SIGKILL. A process that is no longer there counts as gone.
    gone, alive = psutil.wait_procs(killed, timeout=ORPHAN_EXIT_WAIT_SECONDS)
    if alive:
        logger.warning(
            "Orphaned worker(s) pid=%s still alive %d s after SIGKILL; the port may still be bound",
            ", ".join(str(p.pid) for p in alive), ORPHAN_EXIT_WAIT_SECONDS,
        )
    logger.info("Reaped %d orphaned worker(s) from previous run", len(gone))

from datetime import datetime, timedelta
from.model_utils import context_length_from_options, get_model_size, get_encoder_model_path, get_property_modelfile, is_rkllm_model, is_gguf_model, get_rknn_onnx_files_from_model
from .classes import *
from .callback import *
from .request_log import clean
    
from operator import attrgetter


logger = logging.getLogger("rkllama.worker")


def _log_request(request_id, what, model_name):
    """A line of the request lifecycle (issue #29) in the worker or manager log, tagged with the
    id of the request. A worker handles one task at a time, so the worker lines between
    ``run started`` and ``run ended`` of an id belong to that request. No id (a task that
    does not come from a request): nothing is logged."""
    if request_id is not None:
        logger.info("request %s %s model=%s", request_id, what, clean(model_name))

# Worker variables
WORKER_TASK_UNLOAD_MODEL = "UNLOAD"
WORKER_TASK_EMBEDDING = "EMBEDDING"
WORKER_TASK_INFERENCE = "INFERENCE"
WORKER_TASK_VISION_ENCODER = "VISION_ENCODER"
WORKER_TASK_FINISHED = "<RKLLM_TASK_FINISHED>"
WORKER_TASK_ERROR = "<RKLLM_TASK_ERROR>"
WORKER_TASK_ABORT_INFERENCE = "ABORT"
# Sent by a request's reader on its own request pipe (TrackedConnection.request_abort): abort
# the task of this request and of no other (issue #37)
WORKER_TASK_ABORT_REQUEST = "ABORT_REQUEST"
WORKER_TASK_CLEAR_CACHE = "CLEAR_CACHE"
WORKER_TASK_GENERATE_IMAGE = "GENERATE_IMAGE"
WORKER_TASK_GENERATE_SPEECH = "GENERATE_SPEECH"
WORKER_TASK_GENERATE_TRANSCRIPTION = "GENERATE_TRANSCRIPTION"
WORKER_TASK_GENERATE_TRANSLATION = "GENERATE_TRANSLATION"


# The stream objects a forked worker replaced (issue #41). Kept alive on purpose: finalizing
# one flushes it, and that waits on the very lock it may have inherited locked.
_inherited_streams = []


def _fresh_text_stream(old):
    """A new text stream on the file descriptor of ``old`` with its settings, or None if
    ``old`` has no file descriptor (e.g. a StringIO). The descriptor stays open when the
    new stream is closed: it still belongs to ``old``."""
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
    """Give a forked worker its own stdout, stderr and log handler streams (issue #41).

    Workers are forked from the multi-threaded server. A stream that another server
    thread was writing at the moment of the fork (a log line of a parallel request)
    stays locked in the child forever: its buffer lock belongs to a thread that does
    not exist there. ``logging`` re-creates its handler locks after a fork, but not
    the locks of the streams below them. The worker then hangs in its first log line
    (or ``print``) and never takes a task again; on RK3588 py-spy showed it waiting in
    ``StreamHandler.emit`` -> ``stream.write``.

    New stream objects on the same file descriptors (log files: reopened by name in
    append mode) have fresh locks. The old objects are never flushed or closed (that
    would wait on their lock) and are kept alive in ``_inherited_streams``.

    Call it first in a forked process, before anything writes. No-op unless running
    as a multiprocessing child, so calling a worker function in-process (tests) never
    changes the caller's streams.
    """
    if parent_process() is None:
        return
    new_streams = {}  # id(old stream) -> its replacement, so a shared stream gets one replacement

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
    """Restore default signal handling in a forked child process.

    Workers are forked from the server process and inherit the SIGTERM/SIGINT
    handler that WorkerManager installs there. When the parent terminate()s a
    child (failed model load, finished image generation), that inherited
    handler would run stop_all() on the child's stale copy of the workers dict
    and send ABORT/UNLOAD to the shared task queues of every other loaded
    model. A child must just die on SIGTERM. SIGINT is ignored: on Ctrl+C the
    parent stops the workers itself through the normal unload path.

    No-op unless running as a multiprocessing child, so calling a worker
    function in-process (tests) never changes the caller's signal handling.
    """
    if parent_process() is None:
        return
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def _safe_send(conn, value, context):
    """Send a worker's abort/error-report signal without crashing the
    worker process if the requesting client already gave up and closed
    its end (e.g. after its own read timeout). That peer can disappear
    at any point once the client stops waiting, and every task's abort
    or exception path funnels its outcome through one of these sends.
    """
    try:
        conn.send(value)
    except (BrokenPipeError, OSError):
        logger.warning(f"Could not deliver {context}: the requesting client already disconnected")


def _send_to_client(conn, value, name):
    """Send one message of a running answer. Returns False instead of raising
    when the requesting client already closed its end (e.g. a "stop" click in
    a chat UI), so the worker can stop the run rather than fail the task while
    the model thread keeps running (issue #24).
    """
    try:
        conn.send(value)
        return True
    except (BrokenPipeError, OSError) as e:
        logger.info(f"The client of model {name} disconnected during the answer ({e}): stopping the run")
        return False


# What _requester_signal finds on a request pipe
REQUESTER_ABORTED = "aborted"
REQUESTER_GONE = "gone"


def _requester_signal(conn):
    """What the reader of this task signalled on its request pipe, without blocking:
    REQUESTER_ABORTED (it sent WORKER_TASK_ABORT_REQUEST), REQUESTER_GONE (its end is
    closed) or None. The abort travels on the request's own pipe, so it reaches only
    this request's task, whether that task is running or still queued (issue #37).

    EOF is only a hint: a worker forked while this request was open holds a copy of the
    reader's end, so a closed reader does not always show as EOF. A reader that wants
    its run stopped sends the abort message first."""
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
    # A reader sends nothing else on its request pipe
    logger.warning("Ignoring an unexpected message from the reader of a task")
    return None


def _skip_task(conn, request_id, requester_signal, name, final_message=None):
    """Do not run a task whose reader aborted it or left while it was still queued: the
    run would only make the requests behind it wait (issue #37). ``final_message`` is
    what an aborted run of this task type would report."""
    outcome = "aborted" if requester_signal == REQUESTER_ABORTED else "client gone"
    logger.info(f"Skipping a queued task of model {name}: its request was {outcome} before the task started")
    if requester_signal == REQUESTER_ABORTED and final_message is not None:
        _safe_send(conn, final_message, f"skipped task result for model {name}")
    conn.close()
    _log_request(request_id, f"run skipped outcome={outcome}", name)


# Token count of an embedding whose vector did not come back: its length is not known
EMBEDDING_TOKENS_UNKNOWN = -1


def _needs_reset_after_embedding(embedding_tokens, model_input_type, model_input):
    """True if this inference must not be the next run after the embedding of
    ``embedding_tokens`` tokens (None: the last run was not an embedding).

    On RK3588 (RKLLM runtime 1.3.1, issue #39) a generate whose prompt has exactly as
    many tokens as the embedding run right before it fails the runtime's assertion
    ``RKLLM_ASSERT(lctx.inp_out_ids ...)`` and the worker dies (SIGABRT). The text and
    the KV cache do not matter; any run of another length in between prevents it.
    A multimodal prompt's length is not known here, so it always counts as a match."""
    if embedding_tokens is None:
        return False
    if model_input_type != RKLLMInputType.RKLLM_INPUT_TOKEN:
        return True
    return embedding_tokens in (EMBEDDING_TOKENS_UNKNOWN, len(model_input[0]))


def _reset_after_embedding(model_rkllm, name, prompt_tokens, last_embeddings):
    """Put a short hidden-layer run of another length between the embedding and the
    inference (issue #39), with an empty KV cache before and after it. Its result
    is dropped. ``prompt_tokens`` is the length of the inference's prompt (None if
    unknown); the reset run never has that length."""
    started = time.monotonic()
    reset_tokens = [0] * (3 if prompt_tokens == 2 else 2)  # token id 0 exists in every vocabulary
    embeddings_before = len(last_embeddings)
    model_rkllm.clear_cache()
    model_rkllm.run(RKLLMInferMode.RKLLM_INFER_GET_LAST_HIDDEN_LAYER, RKLLMInputType.RKLLM_INPUT_TOKEN,
                    (reset_tokens, None), None)
    del last_embeddings[embeddings_before:]
    model_rkllm.clear_cache()
    logger.info(f"Reset run of model {name} after an embedding of the same length: "
                f"{len(reset_tokens)} tokens, {int((time.monotonic() - started) * 1000)} ms")


def _stop_rkllm_run(model_rkllm, thread_model, name):
    """Stop the run of ``thread_model`` and wait until it has ended, so the next
    task (CLEAR_CACHE, the next INFERENCE) never uses the runtime handle while a
    run still does (issue #24).

    join() has no timeout on purpose: a busy worker is still correct, a second
    run on the same handle is not. It is bounded only if rkllm_run returns after
    rkllm_abort (decoding by max_new_tokens, prefill by the context length); if it
    never returns, the model stays busy for good and the dead-worker detection
    (#23) does not see it (no EOF, the process is alive).
    """
    started = time.monotonic()
    # Only a running run is aborted: what rkllm_abort does to an idle handle is unknown
    aborted = thread_model.is_alive()
    if aborted:
        logger.info(f"Aborting inference for model {name}...")
        model_rkllm.abort()
    thread_model.join()
    joined = time.monotonic()
    model_rkllm.clear_cache()
    # Evidence of how long rkllm_abort takes to end a run on the board
    logger.info(f"Run of model {name} stopped after {(time.monotonic() - started) * 1000:.0f} ms "
                f"(aborted={aborted}, abort+join {(joined - started) * 1000:.0f} ms)")


def worker_error_message(message):
    """Return the error text if ``message`` is a worker error report, else None.

    A worker reports an error either as the bare ``WORKER_TASK_ERROR`` sentinel
    or, when it knows why the task failed, as ``(WORKER_TASK_ERROR, reason)``.
    """
    if isinstance(message, str) and message == WORKER_TASK_ERROR:
        return "The model worker failed to execute the task. Check the rkllama server log."
    if isinstance(message, tuple) and len(message) == 2 and message[0] == WORKER_TASK_ERROR:
        return str(message[1])
    return None


def run_encoder(model_input):
    """
    Run the vision encoder to get the image embedding
    Args:
        model_input (tuple): (model_encoder_path, image_path)
        rknn_pipe (Pipe): Pipe to return the image embedding
    Returns:
        np.ndarray: Image embedding
    """

    from .rknnlite import run_vision_encoder

    # Get the arguments for the call
    model_encoder_path, images_source, image_width, image_height = model_input

    # Run the visionencder to get the image embedding
    image_embeddings = run_vision_encoder(model_encoder_path, images_source, image_width, image_height)
    
    # Send the encoded image to the main process
    return image_embeddings



def run_image_generator(model_input, child_conn):
    """
    Run the image generator model to get the image
    Args:
        model_input (tuple): (model_encoder_path, image_path)
        child_conn (Pipe): Pipe to return the image embedding
    Returns:
        str: Image
    """

    # First, before anything writes: a stream inherited locked would hang this process (issue #41)
    _reopen_inherited_streams()
    _reset_inherited_signal_handlers()

    from .image_generator import generate_image

    # Get the arguments for the call
    model_name, prompt, size, seed, num_inference_steps, guidance_scale = model_input

    # Run the visionencder to get the image embedding
    image = generate_image(model_name, prompt, size, seed, num_inference_steps, guidance_scale)
    
    # Send the encoded image to the main process
    child_conn.send(image)

    # Close the pipe
    child_conn.close()
    
    

def run_speech_generator(model_runtime, model_input):
    """
    Run tts generator model to get the audio
    Args:
        model_runtime (list): RUntime of the RKNN/ONNX models
        model_input (tuple): (model_path,input,voice,response_format,stream_format,volume,length_scale,noise_scale,noise_w_scale,normalize_audio)
    Returns:
        str: Audio
    """

    from .tts import generate_speech

    # Get the arguments for the call
    model_path,input,voice,response_format,stream_format,speed = model_input

    # Run the TTS
    audio = generate_speech(model_runtime, model_path,input,voice,response_format,stream_format,speed)
    
    # Return the audio bytes to the main process
    return audio


def run_transcription_generator(model_runtime, model_input):
    """
    Run stt generator model to get the transcription
    Args:
        model_runtime (list): RUntime of the RKNN/ONNX models
        model_input (tuple): (model_stt_path,file,language)
    Returns:
        str: Transcription
    """

    from .stt import generate_transcription

    # Get the arguments for the call
    model_stt_path,file,language = model_input

    # Run the stt
    text = generate_transcription(model_runtime,model_stt_path,file,language)
    
    # Send the text transcription to the main process
    return text



def run_translation_generator(model_runtime, model_input):
    """
    Run stt generator model to get the translation
    Args:
        model_runtime (list): RUntime of the RKNN/ONNX models
        model_input (tuple): (model_stt_path,file,language
    Returns:
        str: Translation
    """

    from .stt import generate_translation

    # Get the arguments for the call
    model_stt_path,file,language = model_input

    # Run the stt
    text = generate_translation(model_runtime, model_stt_path,file,language)
    
    # Send the text translation to the main process
    return text

    

# RKLLM Worker 
def run_rkllm_worker(name, task_queue, result_queue, model_path, model_dir, options=None, base_domain_id = 0):
    # First, before anything writes: a stream inherited locked would hang this process (issue #41)
    _reopen_inherited_streams()
    _reset_inherited_signal_handlers()

    # Die with the parent to prevent NPU memory leaks on parent crash
    _set_parent_death_signal()

    # Initialize individual callback for each worker to prevent error from RKLLM
    from .callback import callback_impl, global_text, last_embeddings, global_metrics
    # callback.py rebinds split_byte_data (``global``), so it is reset on the module, not imported
    from . import callback as callback_module
    from .rkllm import RKLLM

    # Connect the callback function between Python and C++ independently for each worker
    callback = LLMResultCallback_type(callback_impl)

    # Define the model used by the worker
    try:
        model_rkllm = RKLLM(callback, model_path, model_dir, options, base_domain_id=base_domain_id)
    
        # Announce the creation of the RKLLM model in memory
        result_queue.put(WORKER_TASK_FINISHED)


    except Exception as e:
        logger.error(f"Failed creating the worker for model '{name}': {str(e)}")
        # Announce the creation of the RKLLM model failed
        result_queue.put(WORKER_TASK_ERROR)
        return

    # Token count of the last embedding and the handle's run count right after it: an inference
    # of the same length must not be the next run on the handle (issue #39)
    embedding_tokens = None
    embedding_run = None

    # Loop to wait for tasks
    while True:

        # The model thread of the current task, if it starts one (checked by the error handler below)
        thread_model = None
        # The request this task belongs to (the optional 7th element of the task), and whether its
        # ``run started`` line is still waiting for its ``run ended`` line
        request_id = None
        run_open = False

        try:
        
            # Get the instruction to the worker
            child_conn, task, inference_mode, model_input_type, model_input, options, *rest =  task_queue.get()
            request_id = rest[0] if rest else None

            if task == WORKER_TASK_UNLOAD_MODEL:
                logger.info(f"Unloading model {name}...")
                # Unload the model
                model_rkllm.release()

                # Exit the loop of the worker to finish the process
                break
            
            elif task == WORKER_TASK_ABORT_INFERENCE:
                logger.info(f"Aborting inference for model {name}...")
                # Abort the inference of the model
                model_rkllm.abort()

            elif task == WORKER_TASK_CLEAR_CACHE:
                logger.info(f"Clearing KV cache for model {name}...")
                # CLear the cache of the model
                model_rkllm.clear_cache()

            elif task == WORKER_TASK_INFERENCE:
                requester_signal = _requester_signal(child_conn)
                if requester_signal is not None:
                    _skip_task(child_conn, request_id, requester_signal, name,
                               final_message=(WORKER_TASK_FINISHED, 0, 0, 0, 0))
                    continue
                logger.info(f"Running inference for model {name}...")
                _log_request(request_id, "run started task=inference", name)
                run_open = True
                # The embedding counts only while it is still the last run on the handle (a run
                # in between, even one that failed, changed the handle's state; a prompt rejected
                # before rkllm_run did not)
                if embedding_tokens is not None and model_rkllm.runs_started != embedding_run:
                    embedding_tokens = None
                if _needs_reset_after_embedding(embedding_tokens, model_input_type, model_input):
                    prompt_tokens = len(model_input[0]) if model_input_type == RKLLMInputType.RKLLM_INPUT_TOKEN else None
                    _reset_after_embedding(model_rkllm, name, prompt_tokens, last_embeddings)
                    embedding_tokens = None
                # Drop the previous run's metrics: the RKLLM_RUN_FINISH callback refills
                # them, so an empty list afterwards means this run produced no result
                global_metrics.clear()
                # global_text is module-level and outlives a request: tokens left by an aborted or failed
                # run must not be sent as the start of this answer
                global_text.clear()
                # Partial UTF-8 bytes left by an aborted or cut run would be glued to this run's first
                # token: that never decodes, so every token of every later answer would be dropped
                callback_module.split_byte_data = bytes(b"")
                # Each embedding and each reset run removes its own vector (issue #88): one that is
                # still here is a fault, and nobody will read it
                if last_embeddings:
                    logger.warning(f"Dropped {len(last_embeddings)} embedding vector(s) that an earlier run of model {name} left behind")
                    last_embeddings.clear()
                # Run inference
                thread_model = threading.Thread(target=model_rkllm.run, args=(inference_mode, model_input_type, model_input, options))
                thread_model.start()
                
                # Looping until execution of the thread
                thread_finished = False
                # The requesting client closed its end: nobody reads this answer any more
                client_gone = False
                # The reader of this request asked to abort it (its own timeout)
                aborted_run = False
                while not thread_finished:

                    # Only this request's reader can abort this run (issue #37)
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

                    # Update status of the thread
                    thread_model.join(timeout=0.001)
                    thread_finished = not thread_model.is_alive()
                    
                    # Only sleep if no tokens were processed and thread is still alive
                    if not tokens_processed and not thread_finished:
                        time.sleep(0.001)

                # The model thread can append its last token between the drain above and join(): drain once
                # more, or that token is lost for this answer and stays in global_text for the next request
                if not aborted_run and not client_gone:
                    while len(global_text) > 0:
                        if not _send_to_client(child_conn, global_text.pop(0), name):
                            client_gone = True
                            break

                if client_gone:
                    # The run must end before the next task (the CLEAR_CACHE queued after every
                    # inference, the next INFERENCE) uses the runtime handle. Nothing is reported:
                    # the client's end is closed
                    _stop_rkllm_run(model_rkllm, thread_model, name)
                    child_conn.close()
                    _log_request(request_id, "run ended outcome=client gone", name)
                    run_open = False
                    continue

                if aborted_run:
                    # Abort the current inference of the model and wait until it has ended
                    _stop_rkllm_run(model_rkllm, thread_model, name)
                    # Empty stats
                    prompt_token_count=0
                    token_count=0
                    prompt_eval=0
                    eval=0
                elif not global_metrics:
                    # RKLLM rejected the input or failed without calling back RKLLM_RUN_FINISH
                    # (e.g. prompt longer than the context): report why instead of fake stats
                    reason = getattr(model_rkllm, "last_run_error", None) or (
                        "The RKLLM runtime finished without a result. Check the 'E rkllm:' lines in the rkllama server log."
                    )
                    logger.error(f"Inference failed for model {name}: {reason}")
                    _safe_send(child_conn, (WORKER_TASK_ERROR, reason), f"error report for model {name}")
                    child_conn.close()
                    _log_request(request_id, "run ended outcome=error", name)
                    run_open = False
                    continue
                else:
                    # Get the metricts of the inference
                    prompt_token_count = global_metrics[0]
                    token_count = global_metrics[1]
                    prompt_eval = global_metrics[2] * 1000000  if global_metrics[2] is not None else 0
                    eval = global_metrics[3] * 1000000 if global_metrics[3] is not None else 0
                
                # Send final signal of the inference
                _safe_send(child_conn, (WORKER_TASK_FINISHED,prompt_token_count, token_count, prompt_eval, eval), f"inference result for model {name}")

                # Close the connection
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
                # The runtime reuses the KV cache of a common prefix, and on some models the vector then
                # differs from the one of an empty cache (issue #266). Clear here and not after the run:
                # the CLEAR_CACHE of an inference can still wait in the queue behind this task
                clear_result = model_rkllm.clear_cache()
                if clear_result:
                    logger.warning(f"KV cache of model {name} not cleared before an embedding (rkllm_clear_kv_cache returned {clear_result}): the vector can depend on earlier requests")
                embeddings_before = len(last_embeddings)
                # Run inference
                thread_model = threading.Thread(target=model_rkllm.run, args=(inference_mode, model_input_type, model_input, options))
                thread_model.start()

                # Looping until execution of the thread finished
                thread_finished = False
                while not thread_finished:
                    # Update status of the thread
                    thread_model.join(timeout=0.005)
                    thread_finished = not thread_model.is_alive()

                # Only a vector this run appended is this request's: an input the runtime rejects
                # appends none, and must not get the vector of another request (issue #48)
                produced = len(last_embeddings) > embeddings_before
                vector = last_embeddings[-1] if produced else None
                # Keep no vector in the worker, sent or not (issue #88)
                last_embeddings.clear()
                # Its length decides whether the next inference needs a reset run first (issue #39)
                embedding_tokens = vector["num_tokens"] if produced else EMBEDDING_TOKENS_UNKNOWN
                embedding_run = model_rkllm.runs_started

                # The reader may have aborted (its timeout) or left while the run went on: it reads
                # nothing more, and a send into its closed end fails (issue #45). The run itself is
                # not stopped: an embedding is one prefill, which rkllm_abort does not cut on RK3588
                # (issue #31), so it would not end sooner.
                requester_signal = _requester_signal(child_conn)
                if requester_signal is None and produced:
                    try:
                        # Send the embedding shapes of the input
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
                    # The runtime rejected the input or failed without a vector (e.g. an input longer than
                    # the context: rkllm_run returns -1 with only a log line). Tell the reader why, so it
                    # does not wait for the worker timeout
                    reason = getattr(model_rkllm, "last_run_error", None) or (
                        "The RKLLM runtime returned no embedding. Check the 'E rkllm:' lines in the rkllama server log."
                    )
                    logger.error(f"Embedding failed for model {name}: {reason}")
                    _safe_send(child_conn, (WORKER_TASK_ERROR, reason), f"error report for model {name}")
                child_conn.close()
                _log_request(request_id, f"run ended outcome={'finished' if produced else 'error'}", name)
                run_open = False
            
            elif task == WORKER_TASK_VISION_ENCODER:
                logger.info(f"Running vision encoder for model {name}...")
                # Run the vision encoder to get the image embedding
                img_encoded = run_encoder(model_input)

                # Send the encoded image 
                child_conn.send(img_encoded)  

                # Close the connection
                child_conn.close()

            else:
                child_conn.send(f"Unknown task: {task}")
                child_conn.send(WORKER_TASK_FINISHED)

                # Close the connection
                child_conn.close()

        except Exception as e:
            logger.error(f"Failed executing task the worker for model '{name}': {str(e)}")
            if run_open:
                _log_request(request_id, "run ended outcome=error", name)
            # Whatever failed, the run of this task must not go on while the worker takes the next task
            if thread_model is not None and thread_model.is_alive():
                _stop_rkllm_run(model_rkllm, thread_model, name)
            _safe_send(child_conn, WORKER_TASK_ERROR, f"error report for model {name}")

            # Close the connection
            child_conn.close()


def run_llama_cpp_model_server(model_name, gguf_model_dir, gguf_model_path, port, base_domain_id):
    """
    Run an instance of llama.cpp for the required model program using subprocess.run.
    Args:
        model_name (str): Model Name to load
        gguf_model_dir (str): Directory where the model resides 
        gguf_model_path (str): GGUF Model to load
        port (int): port to assign to the llama.cpp model
        base_domain_id (list[int]): NPU domains the llama.cpp server may use (rk-llama.cpp sorts them and fills the lowest id first)
    
    Returns the CompletedProcess object.
    """

    try:

        # Run the command safely without using a shell
        logger.debug(f"Executing llama.cpp on port {port} for model {gguf_model_path} in domain {base_domain_id}")
        
        # Read the config for the GGUF model for llama.cpp
        config_file = os.path.join(gguf_model_dir, "config.ini")
        configuration = configparser.ConfigParser()
        configuration.read(config_file)

        # Read custom environment vars to llama.cpp
        # One domain id per token, as rk-llama.cpp parses it (rk-llama.cpp, ggml/src/ggml-rknpu2/ggml-rknpu2.cpp, parse_domain_list)
        rk_llama_cpp_env = { "RKNPU_DOMAINS": ",".join(str(domain) for domain in base_domain_id)}
        if configuration is not None and "ENV" in configuration.keys():
            for var in configuration["ENV"].keys():
                var = var.upper()
                var_value = configuration["ENV"][var]
                if var not in ["RKNPU_DOMAINS"]:
                    logger.debug(f"Setting custom environment var to llama.cpp {var} with value {var_value}")
                    rk_llama_cpp_env[var] = var_value

        # Set the CPU based on processor
        processor = rkllama.config.get("platform", "processor", None)
        cpu = "4-7" if processor.lower() in ["rk3576", "rk3588"] else "1-3"

        # Construct the command to llama.cpp with default values
        cmd = ["taskset" ,"--cpu-list", cpu , os.path.join(rkllama.config.get_path("llamacpp"), "llama-server"), 
              "--model" , gguf_model_path, 
              "--port" , str(port), 
              "--threads" , "4"] # Defauul 4 threads
        
        # Read custom arguments to llama.cpp
        if configuration is not None and "ARGS" in configuration.keys():
            for arg in configuration["ARGS"].keys():
                arg_value = configuration["ARGS"][arg]
                
                # Preparing format of arguments for llama-server
                if not arg.startswith("--"):
                    logger.debug(f"Adding -- to the start of the argument '{arg}'")
                    arg = f"--{arg}"

                # Check that argments are not the required calculated by rkllama
                if arg not in ["--port", "--model", "--cpu-list"]:

                    # Cheking if projector, log-file or mtp draft model exists without path in config
                    if arg in ["--mmproj","--log-file","--model-draft", "--spec-draft-model"] and not arg_value.startswith("/"):
                        logger.debug(f"Adding model directory to argument '{arg}' because currently relative path specified '{arg_value}'")
                        arg_value = os.path.join(gguf_model_dir, arg_value)

                    logger.debug(f"Adding custom argument to llama.cpp '{arg}' with value '{arg_value}'")
                    cmd.append(arg)
                    if arg_value is not None and arg_value:
                        cmd.append(arg_value)

        # Execute the subprocess
        logger.debug(f"Subprocess to initiate: {' '.join(cmd)}")
        server_process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=rk_llama_cpp_env,
            text=True,
        )

        # Wait for warm up subprocess to prevent error: 
        # requests.exceptions.ConnectionError: ('Connection aborted.', RemoteDisconnected('Remote end closed connection without response')) 
        logger.debug(f"Waiting to warmup subprocess Popen for llama-server...")
        time.sleep(3)
        
        # Waiting for service up
        logger.debug(f"Waiting for model {gguf_model_path} Up and running...")
        initialized, need_more_iommu_domains = wait_for_service(server_process, f"http://localhost:{port}/v1/models", max_wait = int(rkllama.config.get('model', 'max_seconds_waiting_worker_response')))
        if not initialized:
            # Check if the cause is that needs morr domains to load
            if need_more_iommu_domains:
                # Return -1 to indicate morr iommu domains needed
                logger.info(f"Failed to run llama-server for model {model_name} for iommu domains {base_domain_id}. Memory insufficient.")
                return -1
            raise Exception(f"Llama.cpp worker not initilized.")

        logger.info(f"Llama.cpp started (PID: {server_process.pid})")
        return server_process

    except FileNotFoundError as e:
        logger.error("Error: llama-server not found in PATH", e)
        raise
    except Exception as e:
        logger.error("Unexpected error running llama.cpp:", e)
        raise

# RKNN Worker 
def run_rknn_worker(name, task_queue, result_queue, model_dir, options=None):
    # First, before anything writes: a stream inherited locked would hang this process (issue #41)
    _reopen_inherited_streams()
    _reset_inherited_signal_handlers()

    # Die with the parent to prevent NPU memory leaks on parent crash
    _set_parent_death_signal()

    # Define the model used by the worker
    try:
        # Import the audio models (whisper, transformers, torch) before rknnlite: once rknnlite is
        # in use, the level name WARNING is missing in this process (seen on the board; which
        # rknnlite step removes it is unverified), and torch's import-time setLevel('WARNING')
        # then failed every speech/transcription task (issue #215). Inside the try, so a failed
        # import reports WORKER_TASK_ERROR at once instead of leaving the load to time out.
        from .models import audio  # noqa: F401
        from rknnlite.api.rknn_lite import RKNNLite
        import onnxruntime

        # Get all the RKNN models files from the the desired inference model
        rknn_onnx_models_path = get_rknn_onnx_files_from_model(model_dir)

        # Loop over each of the RKNN models associated to the same model to init each runtime
        models_runtimes = {}
        for model in rknn_onnx_models_path:
            if model.endswith(".rknn"):
                # RKNN
                runtime = RKNNLite(verbose=False)
                runtime.load_rknn(model)
                runtime.init_runtime() 
            else:
                # ONNX
                runtime = onnxruntime.InferenceSession(
                            model,
                            sess_options=onnxruntime.SessionOptions(),
                            providers=["CPUExecutionProvider"],
                        )

            # Add the runtime of the model to the dictionary of runtimes
            models_runtimes[model] = runtime
             
        # Announce the creation of the RKNN models in memory
        result_queue.put(WORKER_TASK_FINISHED)

    except Exception as e:
        logger.error(f"Failed creating the worker for model '{name}': {str(e)}")
        # Announce the creation of the RKNN models failed
        result_queue.put(WORKER_TASK_ERROR)
        return

    # Loop to wait for tasks
    while True:

        try:

            # Get the instruction to the worker
            child_conn, task, model_input = task_queue.get()

            if task == WORKER_TASK_UNLOAD_MODEL:
                logger.info(f"Unloading model {name}...")
                # Unload the RKNN models
                for model in models_runtimes.keys():
                    if model.endswith(".rknn"):
                        # RKNN
                        # Release resources from RKNN
                        models_runtimes[model].release()
                    
                # Delete the references
                models_runtimes.clear()
                    
                # Exit the loop of the worker to finish the process
                break
            
            elif task == WORKER_TASK_ABORT_INFERENCE:
                # Not implemented in RKNNLite
                continue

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
                    
                # Send the response 
                child_conn.send(response)

                # Close the connection
                child_conn.close()
                
            else:
                child_conn.send(f"Unknown task: {task}")
                child_conn.send(WORKER_TASK_FINISHED)

                # Close the connection
                child_conn.close()

        except Exception as e:
            logger.error(f"Failed executing task the worker for model '{name}': {str(e)}")
            _safe_send(child_conn, WORKER_TASK_ERROR, f"error report for model {name}")

            # Close the connection
            child_conn.close()


def run_rknn_process(name, task, model_input):
    
    try:

        if task == WORKER_TASK_GENERATE_IMAGE:
            logger.info(f"Running image generator for model {name}...")
            # Run the vision encoder to get the image embedding
            parent_pipe, child_pipe = Pipe()

            # Define the process for the encoder
            rknn_process = Process(target=run_image_generator, args=(model_input,child_pipe,))

            # Start the encoder worker
            rknn_process.start() 

            # Get the encoded image from the pipe main process
            if parent_pipe.poll(int(rkllama.config.get('model', 'max_seconds_waiting_worker_response'))):  # Timeout in seconds fixed for image generation
                img = parent_pipe.recv()

                # Close the parent connection
                parent_pipe.close()
            else:
                logger.error(f"No response received by the internal process of the Worker of the model {name} in {int(rkllama.config.get('model', 'max_seconds_waiting_worker_response'))} seconds.")
                # Terminate the process encoder after use
                rknn_process.terminate()

                # Close the parent connection
                parent_pipe.close()

                return None

            
            # Terminate the process encoder after use
            rknn_process.terminate()

            # Return the output of the model
            return img

        else:
            logger.error(f"Unknown task: {task}")
            return None
            
    except Exception as e:
        logger.error(f"Failed executing task the rknn process for model '{name}' for task '{task}': {str(e)}")
        try:
            # Close the parent connection
            parent_pipe.close()
        except:
            pass    
        try:
            # Close the child connection
            child_pipe.close()
        except:
            pass    
        # No result result    
        return None


# How long a request waits, holding the workers lock, for a worker whose request pipe closed
# without a result to exit before its model is reloaded. A SIGKILLed RKLLM worker (2.9 GB model,
# RK3588) became reapable about 1 s after its pipe closed; 3 s leaves margin for bigger models
# while bounding the stall of other requests' load/busy bookkeeping.
DEAD_WORKER_EXIT_WAIT_SECONDS = 3


class TrackedConnection:
    """Parent end of a request pipe that keeps its model marked busy until closed.

    Readers already close the pipe on finish, worker error and timeout. A reader
    that never does (client gone mid-stream, exception) still releases the model
    when this object is garbage collected, so a lost request cannot pin the model
    as busy forever.

    It also watches the worker process the task was sent to. A task queued to a
    worker that died never reaches EOF on this pipe: the queue keeps a duplicate
    of the worker's end until a process unpickles it, which a dead worker never
    does. So poll() also waits on the process sentinel and reports a dead worker
    as ready; recv() then returns what the worker sent before it died and raises
    EOFError after that. Either way (sentinel, or the pipe itself at EOF) it flags
    the Worker object (pipe_closed_without_result) so the next request reloads it.
    """

    def __init__(self, conn, release, worker, request_id=None):
        self._conn = conn
        # The request this pipe belongs to, for its log lines (issue #29)
        self.request_id = request_id
        self._release = release
        # The worker this request went to, kept even if it is unloaded or replaced meanwhile
        self._worker = worker
        # Only multiprocessing workers have a sentinel; others fall back to a plain poll
        self._sentinel = getattr(worker.process, "sentinel", None)
        self._worker_died = False
        self._pipe_at_eof = False

    @property
    def worker(self):
        """The Worker object this request went to (see _worker), for a stop of exactly that worker."""
        return self._worker

    @property
    def worker_gone(self):
        """True once this request saw its worker exit or close the pipe without a result."""
        return self._worker_died or self._pipe_at_eof

    def __getattr__(self, name):
        # fileno / closed / ... go to the real connection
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
        # Whatever the worker sent before it died is still in the pipe: deliver it first
        if self._worker_died and not self._conn.poll():
            raise EOFError(f"The worker of model '{self._worker.worker_model_info.model}' exited "
                           f"(exitcode={self._worker.process.exitcode}) without finishing the request.")
        try:
            return self._conn.recv()
        except EOFError:
            # The worker's end closed without a result. A killed worker closes its pipes about a second
            # before its process can be reaped (NPU memory teardown), so remember it on this worker object:
            # the next request then reloads the model instead of queueing to the dying worker
            self._worker.pipe_closed_without_result = True
            self._pipe_at_eof = True
            raise

    def request_abort(self):
        """Ask the worker to abort the task of this request and of no other: the
        message goes on this request's own pipe (issue #37), so it reaches the
        worker the task went to even if the model was unloaded or replaced
        meanwhile. A task that is still queued is skipped when its turn comes."""
        try:
            self._conn.send(WORKER_TASK_ABORT_REQUEST)
        except (BrokenPipeError, OSError) as e:
            # The worker's end is gone: there is no run of this request left to abort
            logger.debug(f"Could not send the abort of request {self.request_id}: {e}")

    def _release_once(self):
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
    """No model slot (NPU domain) freed up in time: every loaded model kept
    running requests. Temporary; the client can retry later."""


# Class to manage the workers for RKLLM models
class WorkerManager:
    def __init__(self):
        self.workers = {}  #  (name -> Worker)

        # Two locks, always taken in this order: _load_lock, then _workers_cond.
        #
        # _load_lock serializes the slow changes of the set of workers: loads, unloads,
        # dropping dead workers. Flask serves requests on parallel threads, and a
        # client often sends two requests at once (chat + title/tags task). Without
        # it both see "not loaded", pick the same free NPU domain and either both
        # fail (out of domain memory) or both load, and the second replaces the
        # first in self.workers, leaving an untracked worker holding NPU memory.
        # Re-entrant: a load unloads other models to make room (stop_worker).
        #
        # _workers_cond guards self.workers and self._busy and is held only for short
        # bookkeeping, never while a process starts or stops: a request to a loaded
        # model takes only this lock, so it never waits for another model's load or
        # unload (issue #56). A load waiting for a free NPU domain sleeps on it, without
        # _load_lock, until a request finishes or a model is unloaded.
        self._load_lock = threading.RLock()
        self._workers_cond = threading.Condition()
        # Counts the changes that can free an NPU domain (see _state_changed_locked),
        # so a load that found every domain busy never misses one before it waits.
        self._state_generation = 0

        # Running requests per model (model name -> count). A model with a running
        # request is not unloaded by the idle expiry or a memory eviction (_stop_if_idle)
        # or a slot swap (_make_room_for); an API unload waits for it (unload_when_idle).
        # Shutdown and the dead-worker reap do not check it.
        self._busy = {}

        # How load_and_begin_request() loads a model that is not loaded: loader(model_name, options)
        # returns None or an error message. The server registers load_model.
        self._model_loader = None

        # Reap any orphaned workers left behind by a previous rkllama run
        # (e.g. SIGKILL, power loss). Without this, restarting the server
        # would leave NPU memory occupied until the host reboots.
        _kill_orphaned_workers()

        # Ensure clean shutdown: on SIGTERM/SIGINT/atexit, stop all workers
        # so NPU memory is freed. Combined with PR_SET_PDEATHSIG in each
        # worker, this covers graceful and ungraceful shutdowns.
        atexit.register(self.stop_all)
        try:
            signal.signal(signal.SIGTERM, self._handle_shutdown_signal)
            signal.signal(signal.SIGINT, self._handle_shutdown_signal)
        except (ValueError, OSError):
            # signal.signal only works in the main thread; Flask dev mode
            # can spawn us in a secondary thread. Atexit still covers it.
            pass

        # Start the monitor of running models
        self.start_models_monitor()

    def _handle_shutdown_signal(self, signum, frame):
        logger.info("Received signal %s, stopping all workers...", signum)
        try:
            self.stop_all()
        finally:
            sys.exit(0)

    def start_models_monitor(self, interval=60):
        """
        Start a threat to monitor expired models to unload them from memory
        
        Args:
            interval: Interval between check
        """
        def execute():
            while True:
                try:
                    # Wait for the next execution
                    time.sleep(interval)  # Check every 60 seconds expired models

                    # Reap any workers whose process died unexpectedly (e.g.
                    # segfault, OOM kill) while the parent is still alive.
                    # Without this, api/ps would keep reporting a "loaded"
                    # model that has no real process backing it.
                    self.reap_dead_workers()

                    # Call the process to unload expired models
                    self.unload_expired_models()

                    # Call the process to clear old cache prompts
                    self.clear_old_cache_prompts()

                except Exception as e:
                    logger.error(f"Exception in monitor models: {e}")
 
        # Iniciar el hilo como daemon (no bloquea al final del programa)
        thread = threading.Thread(target=execute, daemon=True)
        thread.start()
        logger.info("Models Monitor running.")


    def is_process_alive(self, process):
        " Check the type of the process to validate if it is alive"

        # Check the type of the process
        if isinstance(process, subprocess.Popen):
            # CHeck the poll for the Popen object
            poll = process.poll()
            if poll is None:
                # Still running
                return True
            else:
                # Not alive
                return False
        
        else:
            return process.is_alive()


    def kill_process(self, process):
        " Kill a proces of the worker mannager"

        # Normal kill process
        process.kill()

        # Wait for the kill for prevent zombie
        self.join_process(process, timeout=5) 


    def get_process_exitcode(self, process):
        " Check the type of the process to validate his exit code"
        
        # Check the type of the process to search the exit code
        exitcode = process.returncode if isinstance(process, subprocess.Popen) else process.exitcode

        # Check the type of the process
        if isinstance(process, subprocess.Popen):
            exitcode = process.returncode
        else:
            exitcode = process.exitcode

        # Return the exit code
        return exitcode


    def join_process(self, process, timeout = None):
        " Check the type of the process to join/wait"
        
        # Check the type of the process
        if isinstance(process, subprocess.Popen):
            process.wait(timeout=timeout)
        else:
            process.join(timeout=timeout)

    def reap_dead_workers(self) -> None:
        """
        Remove worker entries whose subprocess has died unexpectedly.

        A worker can die while the parent is alive (segfault in RKLLM C++,
        kernel OOM, external SIGKILL). ``multiprocessing.Process.is_alive()``
        returns False for such zombies. Without this reaper, ``self.workers``
        would keep the stale entry forever, causing ``api/ps`` to lie and
        preventing a fresh load of the same model.

        Holds self._load_lock, so it never removes a worker that a concurrent
        load registered in place of the dead one.
        """
        with self._load_lock:
            with self._workers_cond:
                candidates = list(self.workers.items())
            for model_name, worker in candidates:
                if self._is_worker_dead(worker):
                    self._drop_dead_worker_locked(model_name, worker)

    def _is_worker_dead(self, worker) -> bool:
        """True if the worker's process was started and has exited, if a request
        reader saw its pipe close without a result (TrackedConnection; the process
        may not be reapable yet), or if the worker has no process at all: a GGUF
        load whose every domain attempt returned -1 registers the worker with
        process == -1 (no llama-server)."""
        proc = worker.process
        if proc is None:
            return False
        if isinstance(proc, int):
            return True
        if worker.pipe_closed_without_result:
            return True
        return not self.is_process_alive(proc) and self.get_process_exitcode(proc) is not None

    def _drop_dead_worker_locked(self, model_name, worker) -> None:
        """Clean up a worker whose process died and remove its entry, but only if
        that same worker object is still registered under model_name. Caller must
        hold self._load_lock (no load can register a replacement meanwhile); the
        waits run without self._workers_cond.

        A worker flagged by a request reader whose process is still running gets
        DEAD_WORKER_EXIT_WAIT_SECONDS to exit. If it is still running then, it is
        neither dropped nor killed (no orphaned process holding NPU memory): the
        entry stays and the flag is cleared."""
        proc = worker.process
        if not isinstance(proc, int) and worker.pipe_closed_without_result and self.is_process_alive(proc):
            # A killed worker closes its pipes about a second before it can be reaped
            self.join_process(proc, timeout=DEAD_WORKER_EXIT_WAIT_SECONDS)
            if self.is_process_alive(proc):
                logger.error(
                    f"Worker of model {model_name} (pid {proc.pid}) closed a request pipe without a result "
                    f"but is still running after {DEAD_WORKER_EXIT_WAIT_SECONDS} s: keeping it loaded."
                )
                worker.pipe_closed_without_result = False
                return
        if isinstance(worker.process, int):
            # No process to join (see _is_worker_dead)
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
            # Reap the zombie if it's still in the process table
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
                # Its NPU domain is free now: wake loads waiting for one
                self._state_changed_locked()

    def unload_expired_models(self) -> int | None:
        """
        Unload/stop workers for expired models. A model with a running request is
        never expired: its idle time counts from the end of its last request
        (end_request refreshes expires_at).
        """
        # Snapshot the expired idle models (worker objects, so a replaced entry is told apart)
        # under the same lock that guards the entries and the busy counts
        with self._workers_cond:
            now = datetime.now()
            expired_models = [
                (model, worker) for model, worker in self.workers.items()
                if now > worker.worker_model_info.expires_at and not self.is_busy(model)
            ]

        # Unload/stop the expired model
        for model_name, worker in expired_models:
            logger.info(f"Detected expired model: {model_name}")
            try:
                # Skipped if it became busy, was refreshed or was replaced since the snapshot
                self._stop_if_idle(model_name, reason="idle", expected=worker, only_if=self._is_expired)
            except Exception as e:
                logger.error(f"Failed to stop expired worker {model_name}: {e}")
                # Ensure the worker entry is cleaned up even if the stop raised, so we don't
                # leak dictionary entries for dead processes. Only the entry that was
                # snapshotted: a new worker loaded under the same name meanwhile stays (issue #85).
                with self._workers_cond:
                    removed = self.workers.get(model_name) is worker
                    if removed:
                        del self.workers[model_name]
                        self._state_changed_locked()
                if removed:
                    process = worker.process
                    if process is not None and self.is_process_alive(process):
                        try:
                            self.kill_process(process)
                        except Exception as kill_error:
                            logger.warning(f"Could not kill the expired worker {model_name}: {kill_error}")
                    try:
                        worker.task_queue.close()
                    except Exception as close_error:
                        logger.warning(f"Could not close the task queue of the expired worker {model_name}: {close_error}")

    @staticmethod
    def _is_expired(worker) -> bool:
        return datetime.now() > worker.worker_model_info.expires_at


    def clear_old_cache_prompts(self) -> int | None:

        # Files to _delete
        files_to_delete = []

        # Loop over the all the models (not only the running ones)
        for model in os.listdir(rkllama.config.get_path("models")):

            # Get the model cache dir
            model_cache_dir = os.path.join(rkllama.config.get_path("models"), model, "cache")

            # Loop the prompt cache directory if exists
            if os.path.exists(model_cache_dir) and os.path.isdir(model_cache_dir):

                # Loop through all files in the directory
                for filename in os.listdir(model_cache_dir):

                    # Get the prompt cache file
                    file_path = os.path.join(model_cache_dir, filename)
                    
                    # Check if it's a file and modified more than configured days ago
                    if os.path.isfile(file_path):

                        # Get Modification date of the prompt file
                        last_modified = os.path.getmtime(file_path)
                            
                        # CHeck if older thn the expected
                        if (time.time() - last_modified) > int(rkllama.config.get('model', 'max_days_prompt_cache')) * 86400:
                            logger.info(f"Prompt Cache file {filename} from model {model} is older than {int(rkllama.config.get('model', 'max_days_prompt_cache'))} days.")
                            files_to_delete.append(file_path)

        # Loop over the prompt cache files to delete
        for prompt_file in files_to_delete:
            # Remove the file
            logger.info(f"Deleting Prompt Cache file {prompt_file}...")
            os.remove(prompt_file)


    def free_base_domain_ids(self, highest_first=False) -> list:
        """
        Returns the NPU domain ids in 1..max_number_models_loaded_in_memory that no
        loaded worker uses (domain 0 is RKNN's), lowest first or highest first.

        Args:
            highest_first (bool): If true, list the ids from the highest to the lowest.

        Returns:
            list: The free domain ids; empty if all are taken.
        """
        # Get all used base domain ids
        used_base_domain_ids = [domain for model in self.workers.keys() for domain in self.workers[model].worker_model_info.base_domain_id]

        # Get the max id of a domain base:
        max_domain_id = int(rkllama.config.get("model", "max_number_models_loaded_in_memory"))

        if highest_first:
            # From the highest to the lowest
            candidates_range = range(max_domain_id, 0, -1)
        else:
            # From the lowest to the highest
            candidates_range = range(1, max_domain_id + 1)
        
        # Keep the ones no worker uses
        available_domains = []
        for candidate in candidates_range:
            if candidate not in used_base_domain_ids:
                available_domains.append(candidate)
        return available_domains


    def tokenizer(self, model_name, load):
        """The tokenizer of the loaded model `model_name`, calling `load()` only the
        first time for its current Worker (issue #67). Two first requests for the same
        model load it once (the worker's tokenizer_lock); no manager lock is held
        during the load, so it never blocks loads, unloads or other models. A load that
        raises is not cached. If no worker is registered (the model was unloaded after
        the request's busy mark: only shutdown, the dead-worker reap and an API unload that hit
        its max_seconds_waiting_worker_response deadline ignore the busy count), `load()` runs uncached."""
        with self._workers_cond:
            worker = self.workers.get(model_name)
        if worker is None:
            return load()
        with worker.tokenizer_lock:
            if worker.tokenizer is None:
                worker.tokenizer = load()
            return worker.tokenizer

    def loaded_context_length(self, model_name):
        """Context length the loaded RKLLM model was initialized with, or None
        (not loaded, or not an RKLLM model)."""
        worker = self.workers.get(model_name)
        return worker.worker_model_info.num_ctx if worker else None

    def exists_model_loaded(self, model_name: str) -> bool:
        """
        Check if a model with the given model_name exists in the dict of workers
        Args:
            model_name (str): Model name to check if already loaded in memory.
        
        """
        return model_name in self.workers.keys()


    def add_worker(self, model_name, model_path, model_dir, options=None, loaded_by=None) -> bool:
        """
        Add a process worker to run inferences call from a specific model

        Args:
            model_name (str): model name to load in memory
            model_path (str): file of the model to load (the .rkllm or .gguf file); None for RKNN models
            model_dir (str): directory of the model in the models path
            options (dict): model options (num_ctx, sampling parameters, ...); only the .rkllm worker reads them
            loaded_by (str): identifier of the client/process that triggered the load

        Returns:
            bool: True if the model is loaded (by this call or a concurrent one), False if the load failed.
            Raises ModelSlotsBusy if every NPU domain stays held by busy models for
            max_seconds_waiting_worker_response.
        """
        deadline = time.monotonic() + self._domain_wait_timeout()
        while True:
            with self._load_lock:
                with self._workers_cond:
                    if model_name in self.workers:
                        # A concurrent request loaded it while this one waited
                        return True
                if is_rkllm_model(model_name) or is_gguf_model(model_name):
                    # The available domain ids for the RKLLM/GGUF process (unloads an idle model if all are taken)
                    base_domain_ids, generation = self._make_room_for(model_name)
                else:
                    # RKNNLite library doesnt allow to specify base domain id
                    base_domain_ids, generation = [0], None
                if base_domain_ids:
                    return self._create_worker(model_name, base_domain_ids, model_path, model_dir, options, loaded_by)
            # Every domain is held by a busy model: wait without the load lock, so unloads,
            # the dead-worker reaper and loads of RKNN models can run meanwhile
            self._wait_for_free_domain(model_name, generation, deadline)

    def _state_changed_locked(self) -> None:
        """Record a change that can free an NPU domain (a request ended, a worker was
        registered or removed) and wake loads waiting for one. Caller must hold
        self._workers_cond."""
        self._state_generation += 1
        self._workers_cond.notify_all()

    def begin_request(self, model_name) -> bool:
        """Mark a model busy for one request. Returns False if it is not loaded
        (e.g. unloaded for another model just before this request started)."""
        with self._workers_cond:
            if model_name not in self.workers:
                return False
            self._busy[model_name] = self._busy.get(model_name, 0) + 1
            return True

    def set_model_loader(self, loader) -> None:
        """Register how load_and_begin_request() loads a model: loader(model_name, options)
        returns None on success or an error message."""
        self._model_loader = loader

    def load_and_begin_request(self, model_name, options=None, request_id=None):
        """Mark a model busy for one request, loading it first if it is not loaded.

        A loaded model is marked busy under self._workers_cond only, so the request
        never waits for another model's load or unload (issue #56). A model that is
        not loaded is marked busy BEFORE its load: a slot swap never unloads a busy
        model, so a concurrent load of another model cannot unload the fresh model
        before this request uses it. A model that is not loaded, or was unloaded for
        another one, is loaded here.

        Returns None (the caller must end_request) or an error message (the
        model is not marked busy). Raises ModelSlotsBusy if no model slot
        frees up within max_seconds_waiting_worker_response.

        A model whose worker process died (crash, OOM kill) is loaded again
        instead of queueing the request to the dead worker.
        """
        with self._workers_cond:
            worker = self.workers.get(model_name)
            dead = worker is not None and self._is_worker_dead(worker)
            if worker is not None and not dead:
                _log_request(request_id, "model reused", model_name)
                self._busy[model_name] = self._busy.get(model_name, 0) + 1
                return None
            self._busy[model_name] = self._busy.get(model_name, 0) + 1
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

    def end_request(self, model_name) -> None:
        """Undo one begin_request, restart the model's idle clock (Ollama: keep_alive counts
        from the end of the request) and wake loads and unloads waiting for an idle model."""
        with self._workers_cond:
            count = self._busy.get(model_name, 0) - 1
            if count > 0:
                self._busy[model_name] = count
            else:
                self._busy.pop(model_name, None)
            # Under the same hold as the decrement, so the idle expiry never sees the
            # model idle with the expiry date of before the request
            self.update_expiration_date_for_model(model_name)
            self._state_changed_locked()

    def is_busy(self, model_name) -> bool:
        """True while the model has at least one running request."""
        return self._busy.get(model_name, 0) > 0

    def _domain_wait_timeout(self) -> int:
        return int(rkllama.config.get("model", "max_seconds_waiting_worker_response"))

    def _least_recently_used_idle_llm(self):
        """Name of the least recently used RKLLM/GGUF worker without running requests, or None.
        Only these hold NPU domains >= 1 (RKNN models share domain 0)."""
        candidates = [
            worker.worker_model_info for name, worker in self.workers.items()
            if any(domain != 0 for domain in worker.worker_model_info.base_domain_id) and not self.is_busy(name)
        ]
        if not candidates:
            return None
        return min(candidates, key=attrgetter('last_call')).model

    def _make_room_for(self, model_name):
        """Return (free NPU domains, None) for a new RKLLM/GGUF worker. When all
        max_number_models_loaded_in_memory domains are taken, unload the least
        recently used idle model. If every loaded model is busy, return (None,
        generation): the caller waits for a change after that generation
        (_wait_for_free_domain). Caller must hold self._load_lock, not
        self._workers_cond.

        The idle victim is chosen and removed from self.workers in one hold of
        self._workers_cond, so a request cannot mark it busy in between; its process
        is stopped after that, still under self._load_lock, so no load reuses its
        domain before it has exited."""
        while True:
            with self._workers_cond:
                free_domains = self.free_base_domain_ids(highest_first=True)
                if free_domains:
                    return free_domains, None
                victim = self._least_recently_used_idle_llm()
                if victim is None:
                    return None, self._state_generation
                victim_worker = self.workers.pop(victim)
            logger.info(f"All NPU domains in use: unloading least recently used idle model {victim} to load {model_name}")
            self._stop_worker_locked(victim, reason="slot", worker=victim_worker)

    def _wait_for_free_domain(self, model_name, generation, deadline) -> None:
        """Sleep until a request ends or a model is registered or unloaded after
        `generation`, at most until `deadline`. Raises ModelSlotsBusy once the deadline
        has passed. Caller must hold neither lock."""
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
        """Create and register the worker for a model on base_domain_ids. Caller must
        hold self._load_lock, not self._workers_cond: the process starts without it."""
        # Add the worker to the dictionary of workers
        worker_model = Worker(model_name,base_domain_ids[0],loaded_by=loaded_by)

        # Check if available meory in server
        if not self.is_memory_available_for_model(worker_model.worker_model_info.size):
            # Unload the oldest model until memory avilable
            self.unload_oldest_models_from_memory(worker_model.worker_model_info.size)

        # Ensure free space in first base domain (0) for rknn load (only 4GB allowed by rknn)
        if not is_rkllm_model(model_name) and not is_gguf_model(model_name) and not self.is_memory_available_for_rknn_model(worker_model.worker_model_info.size):
            # Unload the oldest RKNN models until memory avilable in first base domain 
            self.unload_oldest_rknn_models_from_memory(worker_model.worker_model_info.size)

        # Initializae de worker/model
        model_loaded = worker_model.create_worker_process(base_domain_ids, model_path, model_dir, options)

        # Check the load of the model
        if not model_loaded:
            # Error loading the model
            return False
        else:    
            # Add the worker to the dictionary of workers
            with self._workers_cond:
                self.workers[model_name] = worker_model
                self._state_changed_locked()
            logger.info(f"Worker for model {model_name} created and running...")
            return True

    def unload_oldest_rknn_models_from_memory(self, memory_required):
        """
        Unload the oldest idle RKNN models from memory (a model with a running request
        stays; if only busy ones remain, nothing is unloaded and the load goes on)
        Args:
            memory_required (int) -> Size of memory need by the model to load
        """
        # From the dictionary of workers, we create an array of worker info that holds the size of each one
        with self._workers_cond:
            worker_rknn_models_info = [ self.workers[model].worker_model_info for model in self.workers.keys() if self._is_rknn_worker(self.workers[model].worker_model_info) and not self.is_busy(model)]

        # Calculate the current
        # Loop over the array by the oldest worker RKNN model
        for worker_rknn_model_info in sorted(worker_rknn_models_info, key=attrgetter('last_call')):
            logger.info(f"Unloading RKNN model {worker_rknn_model_info.model} to gain free memory (at least {memory_required})")
            # Stop the first oldest model in memory, unless a request started on it since the snapshot
            if not self._stop_if_idle(worker_rknn_model_info.model, reason="memory"):
                logger.info(f"RKNN model {worker_rknn_model_info.model} is busy or already unloaded: not unloaded for memory")
                continue

            # Wait a second to refresh memory system
            time.sleep(1)

            # CHeck if now memory available for the new RKNN model to load 
            if self.is_memory_available_for_rknn_model(memory_required):
                break

    def unload_oldest_models_from_memory(self, memory_required):
        """
        Unload the oldest idle models from memory (a model with a running request stays;
        if only busy ones remain, nothing is unloaded and the load goes on)
        Args:
            memory_required (int) -> Size of memory need by the model to load
        """
        # From the dictionary of workers, we create an array of worker info that holds the size of each one
        with self._workers_cond:
            worker_models_info = [ self.workers[model].worker_model_info for model in self.workers.keys() if not self.is_busy(model) ]

        # Loop over the array by the oldest worker model
        for worker_model_info in sorted(worker_models_info, key=attrgetter('last_call')):
            logger.info(f"Unloading model {worker_model_info.model} to gain free memory (at least {memory_required})")
            # Stop the first oldest model in memory, unless a request started on it since the snapshot
            if not self._stop_if_idle(worker_model_info.model, reason="memory"):
                logger.info(f"Model {worker_model_info.model} is busy or already unloaded: not unloaded for memory")
                continue

            # Wait a second to refresh memory system
            time.sleep(1)

            # CHeck if now memory available for the new model to load 
            if self.is_memory_available_for_model(memory_required):
                break


    def unload_all_rknn_models_from_memory(self):
        """
        Unload all the idle rknn models from memory (a model with a running request stays)
        """

        # From the dictionary of workers, we create an array of RKNN worker names
        with self._workers_cond:
            rknn_worker_models = [ model for model in self.workers.keys() if self._is_rknn_worker(self.workers[model].worker_model_info) and not self.is_busy(model) ]

        # Loop over the array by the RKNN workers model
        for model_name in rknn_worker_models:
            
            logger.info(f"Unloading RKNN model {model_name} to gain free memory in RKNN domain")
            # Stop the RKNN model in memory, unless a request started on it since the snapshot
            if not self._stop_if_idle(model_name, reason="memory"):
                logger.info(f"RKNN model {model_name} is busy or already unloaded: not unloaded for memory")
                continue

            # Wait a second to refresh memory system
            time.sleep(1)


    def is_memory_available_for_model(self, model_size) -> bool:
        """
        Check if exist memory available for model load
        Args:
            model_size (int) -> Size of the model to load
        """
        # "available" (MemAvailable) already includes "free" (MemFree) plus reclaimable cache;
        # adding "free" again overstated the RAM by MemFree and delayed eviction (OOM risk without swap)
        return psutil.virtual_memory().available > (model_size * 1.20) # Include 20% more memory required than the model size
    

    @staticmethod
    def _is_rknn_worker(worker_model_info) -> bool:
        """True for a worker whose only NPU domain is 0, where all RKNN models share one 4 GB budget.
        RKLLM and GGUF workers hold domains 1 and up (free_base_domain_ids), so they neither
        use that budget nor are victims of its evictions (issue #95). A worker stored with
        another shape of domain list would not count as RKNN."""
        return worker_model_info.base_domain_id == [0]


    def is_memory_available_for_rknn_model(self, model_size) -> bool:
        """
        Check if exist memory available for RKNN model load
        Args:
            model_size (int) -> Size of the RKNN model to load
        """

        # Get the current RKNN models loaded in memory
        rknn_worker_models_info = [ self.workers[model].worker_model_info for model in self.workers.keys() if self._is_rknn_worker(self.workers[model].worker_model_info) ]

        # Sum the memory used by the RKNN models
        current_used_memory_by_rknn = 0
        for rknn_model_info in rknn_worker_models_info:
            current_used_memory_by_rknn = current_used_memory_by_rknn + rknn_model_info.size

        # CHeck the required RKNN model size Include 20% more memory required than the model size 
        logger.debug(f"Current memory used by RKNN models loaded: {current_used_memory_by_rknn}")
        if  model_size >  (4000000000 - current_used_memory_by_rknn): # 4GB in Bytes
            # Memory not available
            return False
        else:
            # Memory available
            return True


    def send_task(self, model_name, task):
        """
        Send a task to execute for the RKLLM model
        Args:
            model_name (str): Worker name to send the task.
            task (tuple (name_task,args)): Task to send to the worker 

        Returns:
            Connection: pipe connection to receive the response.
        """
        worker = self.workers.get(model_name)
        if worker is not None:
            return self._send_task_to(worker, model_name, task)

        return None

    def _send_task_to(self, worker, model_name, task, request_id=None):
        """send_task to this worker object (not looked up again by model name).
        An RKLLM task of a request carries the request id as the optional last element
        of the tuple (run_rkllm_worker); RKNN workers get no id."""
        # Declare the pipe for the current task to return
        parent_conn, child_conn = Pipe()

        # Send the TASK to the model with the task queue and the pipe to send the response
        worker.task_queue.put((child_conn,) + task + ((request_id,) if request_id is not None else ()))
        _log_request(request_id, "queued", model_name)

        # Update the worker model info with the invocation
        self.update_last_call_for_model(model_name)

        # Return the request parent pipe
        return parent_conn

    
    def _send_tracked_task(self, model_name, task, before_send=None, request_id=None):
        """send_task for a request whose result the caller reads from the returned
        pipe: the model stays busy until that pipe is closed. ``before_send`` runs
        first inside the busy window (e.g. the vision encoder of a multimodal
        request). Raises RuntimeError if the model is not loaded."""
        if not self.begin_request(model_name):
            raise RuntimeError(f"Model '{model_name}' is not loaded (it may have been unloaded for another model). Try again.")
        try:
            prepared = before_send() if before_send is not None else None
            # The task goes to this worker object, and the reader watches its process even if the
            # model's entry is unloaded or replaced later
            worker = self.workers.get(model_name)
            if worker is None:
                raise RuntimeError(f"Model '{model_name}' is not loaded. Try again.")
            parent_conn = self._send_task_to(worker, model_name, task(prepared) if callable(task) else task, request_id)
        except BaseException:
            self.end_request(model_name)
            raise
        return TrackedConnection(parent_conn, lambda: self.end_request(model_name), worker, request_id)

    def update_last_call_for_model(self, model_name):
        """
        Update the metadata of a worker with the last time called
        Args:
        model_name (str): Model to update
        """
        worker = self.workers.get(model_name)
        if worker is None:
            # Unloaded meanwhile (expired, evicted, dead worker reaped): nothing to update
            logger.debug(f"Model {model_name} is not loaded: last call not updated")
            return

        # Update the last call of the model
        worker.worker_model_info.last_call = datetime.now()

        # Update the expiration of the model
        self.update_expiration_date_for_model(model_name)


    def update_expiration_date_for_model(self, model_name):
        """
        Update the metadata of a worker with the expiration date for the model
        Args:
        model_name (str): Model to update
        """
        worker = self.workers.get(model_name)
        if worker is None:
            # Unloaded meanwhile (expired, evicted, dead worker reaped): nothing to update
            logger.debug(f"Model {model_name} is not loaded: expiration not updated")
            return

        # Update the expiration of the model
        worker.worker_model_info.expires_at = datetime.now() + timedelta(minutes=int(rkllama.config.get("model", "max_minutes_loaded_in_memory")),)


    def stop_worker(self, model_name, timeout=30, reason=None):
        """
        Stop/Unload a model worker (see _stop_worker_locked). Serialized with
        model loads, and wakes loads waiting for a free NPU domain.
        """
        with self._load_lock:
            self._stop_worker_locked(model_name, timeout, reason)

    def _stop_if_idle(self, model_name, reason, expected=None, only_if=None, timeout=None) -> bool:
        """
        Stop/Unload a model only if it has no running request. The idle check and the
        removal from self.workers happen in one hold of self._workers_cond, so a
        request cannot mark it busy in between (begin_request takes the same lock);
        the process is stopped after that, under self._load_lock (see _stop_worker_locked).
        Takes self._load_lock (re-entrant, so a load may call it) and then
        self._workers_cond; the caller must not hold self._workers_cond.

        Args:
            model_name (str): Model to unload.
            reason (str): Why the model is unloaded (see _stop_worker_locked).
            expected: If given, only this Worker object is stopped; an entry replaced by a
                      new load of the same name is left alone.
            only_if: If given, called with the registered Worker under the lock; the model
                     stays loaded when it returns False (e.g. no longer expired).
            timeout: Seconds to wait for a graceful exit before the kill (see
                     _stop_worker_locked); None for its default. 0 kills at once.

        Returns:
            bool: True if the model was stopped; False if it is busy, not loaded, replaced or
            not accepted by only_if.
        """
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
        """
        Unload a model after its running requests finish (the unload API): waits until
        the model has no running request, then unloads it. A request that starts
        meanwhile is waited for too. If the model is still busy after ``timeout`` seconds
        (default max_seconds_waiting_worker_response), log a warning and stop it anyway,
        aborting its requests, as an immediate stop_worker does. A model that is not
        loaded is a no-op, like stop_worker.

        The wait sleeps on self._workers_cond only: loads, requests and unloads of other
        models run meanwhile. Caller must hold neither lock (a held self._load_lock would
        stay held while waiting); a request of the caller itself must not be running on
        this model, or it waits for itself until the timeout.

        Args:
            model_name (str): Model to unload.
            reason (str): Why the model is unloaded (see _stop_worker_locked).
            timeout (float): Seconds to wait for running requests; None for the default.
        """
        if timeout is None:
            timeout = self._domain_wait_timeout()
        deadline = time.monotonic() + timeout
        while True:
            with self._workers_cond:
                while model_name in self.workers and self.is_busy(model_name):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    self._workers_cond.wait(timeout=remaining)
                if model_name not in self.workers:
                    return
                still_busy = self.is_busy(model_name)
            if still_busy:
                logger.warning(
                    "Model %s still has running requests after %s seconds (unload reason: %s): stopping it anyway.",
                    clean(model_name), timeout, reason)
                self.stop_worker(model_name, reason=reason)
                return
            # Idle now; stopped only if still idle under the locks, else a request started
            # in the meantime and the loop waits for it too
            if self._stop_if_idle(model_name, reason=reason):
                return

    def _stop_worker_locked(self, model_name, timeout=30, reason=None, worker=None):
        """
        Stop/Unload a model worker. Caller must hold self._load_lock (stop_worker
        takes it), not self._workers_cond. The worker leaves self.workers first, so
        new requests load the model again instead of queueing to a worker that is
        shutting down; requests to other models never wait for this stop (issue #56).
        Sends an unload command and waits up to
        ``timeout`` seconds for the worker process to exit. If the process
        does not exit in time it is forcefully killed so that NPU memory is
        always reclaimed.

        Args:
            model_name (str): Workers to unload.
            timeout (int): Seconds to wait for a graceful shutdown before
                           force-killing the worker process. Default 30; 0 kills
                           at once (logged at INFO, not as a hung worker).
            reason (str): Why the model is unloaded (idle, slot, memory, shutdown, api, prefill drop),
                          for the one lifecycle line of the unload (issue #29).
            worker: The worker, already removed from self.workers by the caller
                    (slot swap); None to remove the one registered under model_name.

        """
        if worker is None:
            with self._workers_cond:
                worker = self.workers.pop(model_name, None)
            if worker is None:
                return
        try:
            self._shut_down_worker(model_name, worker, timeout, reason)
        finally:
            with self._workers_cond:
                # Its NPU domain is free now: wake loads waiting for one
                self._state_changed_locked()

    def _shut_down_worker(self, model_name, worker, timeout, reason):
        """The process part of _stop_worker_locked for a worker no longer in self.workers."""
        logger.info("Unloading model %s (reason: %s)", clean(model_name), reason or "unspecified")
        process = worker.process
        task_queue = worker.task_queue
        
        # Original workflow doesnt apply to llama.cpp
        if not is_gguf_model(model_name):
            # --- 1. Request graceful shutdown via task queue -------------------------
            try:
                if is_rkllm_model(model_name):
                    # RKLLM – abort any running inference first
                    task_queue.put((None, WORKER_TASK_ABORT_INFERENCE, None, None, None, None))
                    task_queue.put((None, WORKER_TASK_UNLOAD_MODEL, None, None, None, None))
                else:
                    # RKNN
                    task_queue.put((None, WORKER_TASK_UNLOAD_MODEL, None))
            except Exception as e:
                # Queue already broken – the worker may have crashed earlier.
                logger.warning(f"Could not send unload command to worker {model_name}: {e}")

            # --- 2. Wait for the process to exit gracefully -------------------
            if process is not None and self.is_process_alive(process):
                self.join_process(process,timeout=timeout)

        # --- 3. Force-kill if still alive ---------------------------------
        if process is not None and self.is_process_alive(process):
            if timeout == 0:
                # No graceful wait was asked for: the kill is intended, not a worker that hung
                logger.info(f"Killing worker {model_name} without waiting (reason: {reason}).")
            elif not is_gguf_model(model_name):
                logger.warning(
                    f"Worker {model_name} did not exit within {timeout}s, "
                    "sending SIGKILL to reclaim resources."
                )
            try:
                self.kill_process(process)
            except Exception as e:
                logger.error(f"Failed to kill worker {model_name}: {e}")

        logger.info(f"Worker {model_name} stopped.")

        # --- 4. Cleanup bookkeeping ---------------------------------------
        # Close queues to avoid resource leaks
        try:
            task_queue.close()
        except Exception:
            pass

    def stop_all(self, reason="shutdown"):
        """
        Stop/Unload all the model workers. Shutdown reasons stop them at once; the
        unload API (reason "api") waits for the running requests of each model, in
        total at most max_seconds_waiting_worker_response (unload_when_idle).
        """
        if reason == "api":
            deadline = time.monotonic() + self._domain_wait_timeout()
            for model_name in list(self.workers.keys()):
                self.unload_when_idle(model_name, reason=reason, timeout=max(0.0, deadline - time.monotonic()))
            return
        # Loop over all the workers to stop/unload
        for model_name in list(self.workers.keys()):
            self.stop_worker(model_name, reason=reason)


    def clear_cache_worker(self, model_name):
        """
        Clear the KV chache of a model worker
        
        Args:
            model_name (str): Workers to clear cache.

        """
        if model_name in self.workers.keys():
            # Send the abort task of the model if currently is running some inference
            self.workers[model_name].task_queue.put((None, WORKER_TASK_CLEAR_CACHE,None,None,None,None))
            


    def inference(self, model_name, prompt_input, prompt_cache_file, options, request_id=None):
        """
        Send a inference task to the corresponding model worker
        
        Args:
            model_name (str): Model name to invoke
            prompt_input (str): Input of the model
            prompt_cache_file (str): Prompt cache file

        Returns:
            Connection (Pipe): result parent connection pipe to receive the response.
        """
        if model_name in self.workers.keys():
            # Construct model input
            model_input = (prompt_input, prompt_cache_file)
            
            # Send the inference task (model stays busy until the returned pipe is closed)
            parent_conn = self._send_tracked_task(model_name, (WORKER_TASK_INFERENCE,RKLLMInferMode.RKLLM_INFER_GENERATE, RKLLMInputType.RKLLM_INPUT_TOKEN, model_input, options), request_id=request_id)
            
            # Clear the cache to save memory. Load Prompt caching file is enable before the new inference
            self.clear_cache_worker(model_name)

            # Return the request parent pipe connection
            return parent_conn

        raise RuntimeError(f"Model '{model_name}' is not loaded (it may have been unloaded for another model). Try again.")


    def embedding(self, model_name, text_input, prompt_cache_file = None, options = None, request_id=None):
        """
        Send a prepare embedding task to the corresponding model worker
        
        Args:
            model_name (str): Model name to invoke
            text_input (str): Input of the model
            prompt_cache_file (str): Prompt cache file

        Returns:
            Connection (Pipe): result parent connection pipe to receive the response.
        """
        if model_name in self.workers.keys():
            # Construct model input
            model_input = (text_input, prompt_cache_file)

            # Send the embedding task
            parent_conn = self._send_tracked_task(model_name, (WORKER_TASK_EMBEDDING,RKLLMInferMode.RKLLM_INFER_GET_LAST_HIDDEN_LAYER, RKLLMInputType.RKLLM_INPUT_PROMPT, model_input, options), request_id=request_id)
            
            # Return the request parent pipe connection
            return parent_conn

        raise RuntimeError(f"Model '{model_name}' is not loaded (it may have been unloaded for another model). Try again.")

    def multimodal(self, model_name, prompt_input, images, prompt_cache_file, options, video = None, request_id=None):
        """
        Send a inference task to the corresponding model worker for multimodal input
        
        Args:
            model_name (str): Model name to invoke
            prompt_input (str): Input of the model
            image_embed (np.ndarray): Image embedding
            n_image_tokens (int): Number of image tokens
            image_width (int): Width of the image
            image_height (int): Height of the image
            prompt_cache_file (str): Prompt cache file
        Returns:
            Connection (Pipe): result parent connection pipe to receive the response.
        """

        if model_name in self.workers.keys():

            # Get the path of the vision encoder model
            model_encoder_path = get_encoder_model_path(model_name)

            # Check if the encoder model is available
            if model_encoder_path is None:
                # No vision encoder model available for this RKLLM model
                raise RuntimeError(f"No encoder model (.rknn) found for : {model_name}")

            # Get properties of the encoder model
            image_width = int(get_property_modelfile(model_name, 'IMAGE_WIDTH', rkllama.config.get_path("models"))) 
            image_height = int(get_property_modelfile(model_name, 'IMAGE_HEIGHT', rkllama.config.get_path("models"))) 
            n_image_tokens = int(get_property_modelfile(model_name, 'N_IMAGE_TOKENS', rkllama.config.get_path("models"))) 
            num_images = len(images)

            def encode_images():
                # Prepare the image input embed for multimodal (runs in the worker, so inside the busy window)
                image_embed  =  self.get_images_embed(model_name, model_encoder_path, images, image_width, image_height)

                # Check if the image was encoded correctly
                if image_embed is None:
                    # Error encoding the image. Return
                    raise RuntimeError(f"Unexpected error encoding image for model : {model_name}")

                # Prepare all the inputs for the multimodal inference. For now only image
                #model_input = (prompt_input, image_embed, n_image_tokens, image_width, image_height, num_images, video_embed, n_frame_per_video, frame_width, frame_height, n_video, prompt_cache_file)
                return (prompt_input, image_embed, n_image_tokens, image_width, image_height, num_images, None, None, None, None, None, prompt_cache_file)

            # Send the inference task (model stays busy from the image encoding until the returned pipe is closed)
            parent_conn = self._send_tracked_task(
                model_name,
                lambda model_input: (WORKER_TASK_INFERENCE,RKLLMInferMode.RKLLM_INFER_GENERATE, RKLLMInputType.RKLLM_INPUT_MULTIMODAL, model_input, options),
                before_send=encode_images,
                request_id=request_id,
            )
            
            # Clear the cache to save memory. Load Prompt caching file is enable before the new inference
            self.clear_cache_worker(model_name)
            
            # Return the request parent pipe connection
            return parent_conn

        raise RuntimeError(f"Model '{model_name}' is not loaded (it may have been unloaded for another model). Try again.")


    def get_images_embed(self, model_name, model_encoder_path, images, image_width, image_height) -> None:
        """
        Send a vision encoder task to the corresponding model worker
        
        Args:
            model_name (str): Model name to invoke
            model_encoder_path (str): Path of the vision encoder model
            images (list): List of image paths/base64/urls
            image_width (int): Width of the image
            image_height (int): Height of the image
        """
        if model_name in self.workers.keys():
            
            # Get model encoder size
            model_encoder_size = os.path.getsize(model_encoder_path)
            # Check if available meory in server for encoder
            if not self.is_memory_available_for_model(model_encoder_size):
                # Unload the oldest model until memory avilable
                self.unload_oldest_models_from_memory(model_encoder_size)

            # Prepare the input for the vision encoder
            model_input = (model_encoder_path, images, image_width, image_height)

            # Send the Encoder task of the image. The pipe watches the worker's process, so a
            # worker that exits ends the wait at once (issue #25). The caller's request holds
            # the busy mark, so this pipe releases nothing
            worker = self.workers[model_name]
            parent_pipe = TrackedConnection(
                self._send_task_to(worker, model_name, (WORKER_TASK_VISION_ENCODER,None, None, model_input, None)),
                None, worker)

            # Wait to confirm output of the image encoder
            try:
                if parent_pipe.poll(int(rkllama.config.get('model', 'max_seconds_waiting_worker_response'))):
                    image_embed = parent_pipe.recv()
                else:
                    # Error ENcoding the image. Return
                    logger.error(f"No response received by the Worker of the model {model_name} in {int(rkllama.config.get('model', 'max_seconds_waiting_worker_response'))} seconds.")
                    return None
            except (EOFError, OSError) as e:
                logger.error(f"The vision encoder task of model {model_name} failed: {e}")
                return None
            finally:
                # Close the parent connection
                parent_pipe.close()
            
            if isinstance(image_embed, str) and image_embed ==  WORKER_TASK_ERROR:
                return None
      
            # Return the image
            return image_embed;



    def generate_image(self, model_name,model_dir, prompt, size, num_images, seed, num_inference_steps, guidance_scale) -> None:
        """
        Send a generate image task to the corresponding model worker
        
        Args:
            model_name (str): Worker name to send the task.
            model_dir (str): Model directory name to invoke
            prompt (str): Prompt to generate the image
            stream (bool): If true, stream the response
            size (str): Size of the image
            num_images (int): Number of images to generate
            seed (int): Seed for the random number generator
            num_inference_steps (int): Number of inference steps
            guidance_scale (float): Guidance scale for the generation
        """

        # List to store the generated images
        image_list = []

        # Image Generation required all memory available in RKNN domain (4096 mb). Release rknn models from memory
        self.unload_all_rknn_models_from_memory()

        # Loop over the number of images to generate
        for image in range(num_images):

            if image > 1:
                # For the next images, use a different seed
                seed = random.randint(1, 99)

            # Prepare the input for the vision encoder
            model_input = (model_dir, prompt, size, seed, num_inference_steps, guidance_scale)

            # Send the Encoder task of the image
            image_base = run_rknn_process(model_name, WORKER_TASK_GENERATE_IMAGE,model_input)  

            if not image_base: 
                # Error getting the image. Return
                return None

            # Add the image to the list
            image_list.append(image_base)    
    
        # Return the image
        return image_list


    def _run_rknn_task(self, model_name, task, what):
        """Send an RKNN task and return the worker's answer (issue #25). The model stays busy
        until this returns or raises: the pipe is closed on every path. Raises TimeoutError when the worker does not answer within
        max_seconds_waiting_worker_response, and RuntimeError when the model is not loaded,
        the worker reports an error, or the worker exits without a result."""
        timeout = int(rkllama.config.get('model', 'max_seconds_waiting_worker_response'))
        # The model stays busy until the returned pipe is closed
        parent_pipe = self._send_tracked_task(model_name, task)
        try:
            if not parent_pipe.poll(timeout):
                logger.error(f"No response received by the Worker of the model {model_name} in {timeout} seconds.")
                raise TimeoutError(f"The worker of model '{model_name}' did not answer the {what} task within {timeout} seconds.")
            try:
                answer = parent_pipe.recv()
            except (EOFError, OSError) as e:
                logger.error(f"The {what} task of model {model_name} failed: {e}")
                raise RuntimeError(f"The worker of model '{model_name}' failed the {what} task. Check the rkllama server log.") from e
        finally:
            # Close the parent connection (ends the busy mark on every path)
            parent_pipe.close()

        if isinstance(answer, str) and answer == WORKER_TASK_ERROR:
            logger.error(f"The worker of model {model_name} reported an error for the {what} task.")
            raise RuntimeError(f"The worker of model '{model_name}' failed the {what} task. Check the rkllama server log.")
        return answer

    def generate_speech(self, model_name, model_dir, input,voice,response_format,stream_format,speed):
        """
        Send a generate speech task to the corresponding model worker and return the audio.
        Raises as _run_rknn_task does.

        Args:
            model_name (str): Worker name to send the task.
            model_dir (str): Model directory name to invoke
        """
        model_input = (model_dir, input,voice,response_format,stream_format,speed)
        return self._run_rknn_task(model_name, (WORKER_TASK_GENERATE_SPEECH, model_input), "speech")

    def generate_transcription(self, model_name, model_dir, file, language, response_format):
        """
        Send a generate transcription task to the corresponding model worker and return the text.
        Raises as _run_rknn_task does.

        Args:
            model_name (str): Worker name to send the task.
            model_dir (str): Model directory name to invoke
        """
        model_input = (model_dir, file, language)
        return self._run_rknn_task(model_name, (WORKER_TASK_GENERATE_TRANSCRIPTION, model_input), "transcription")

    def generate_translation(self, model_name, model_dir, file, language, response_format):
        """
        Send a generate translation task to the corresponding model worker and return the text.
        Raises as _run_rknn_task does.

        Args:
            model_name (str): Worker name to send the task.
            model_dir (str): Model directory name to invoke
        """
        model_input = (model_dir, file, language)
        return self._run_rknn_task(model_name, (WORKER_TASK_GENERATE_TRANSLATION, model_input), "translation")

    def get_finished_inference_token(self):
        """
        Return the finish token for inference task
        
        Returns:
            str: Token for finished inference.
        """
        return WORKER_TASK_FINISHED
                


# Class to manage the information for running RKLLM models
class WorkerModelInfo:
    def __init__(self, model_name, base_domain_id, loaded_by=None):
        self.model = model_name
        self.size = get_model_size(model_name)
        self.expires_at = datetime.now() + timedelta(minutes=int(rkllama.config.get("model", "max_minutes_loaded_in_memory")))
        self.loaded_at = datetime.now()
        self.base_domain_id = [base_domain_id]
        self.last_call = datetime.now()
        self.loaded_by = loaded_by or "unknown"
        self.llama_cpp_port = (19990 + base_domain_id) if is_gguf_model(model_name) else None 
        # Context length (num_ctx) an RKLLM model was loaded with; later requests cannot change it
        self.num_ctx = None
                        
      
# Class to manage the information for running RKLLM models
class Worker:
    def __init__(self, model_name, base_domain_id, loaded_by=None):
        self.worker_model_info = WorkerModelInfo(model_name=model_name, base_domain_id=base_domain_id, loaded_by=loaded_by)
        self.process = None
        self.task_queue = Queue()
        # Set by a request reader that saw this worker's end of the request pipe close without
        # a result: the worker is dead or dying, even while its process cannot be reaped yet
        self.pipe_closed_without_result = False
        # The model's tokenizer, loaded once on the first request that needs it
        # (WorkerManager.tokenizer). It lives exactly as long as this Worker: every
        # unload drops the Worker, so tokenizer and loaded weights share a lifetime
        self.tokenizer = None
        self.tokenizer_lock = threading.Lock()


    def create_worker_process(self, base_domain_ids, model_path, model_dir, options=None) -> bool:
            """
            Creates the process of the worker
            """

            # Create the Queue to return the result of the creation of the worker
            result_queue = Queue()

            ## Llama.cpp GGUF case
            if is_gguf_model(self.worker_model_info.model):
                
                try:
                    # GGUF (Llama.cpp)
                    # Not need a separate process like rkllm models does
                    # Iterate over only one available iommu domains and increase the number if required (llama.cpp may need more than one domain to work depending of the model)
                    domains_assigned = []
                    for domain in base_domain_ids:
                        # Assign the current domain to the worker
                        domains_assigned.append(domain)
                        # Update the domains used in the worker info
                        self.worker_model_info.base_domain_id = domains_assigned
                        # Create the process
                        logger.debug(f"Trying to create the process for the worker for model {self.worker_model_info.model} with IOMMU domains {domains_assigned}")
                        self.process = run_llama_cpp_model_server(self.worker_model_info.model, model_dir,model_path,self.worker_model_info.llama_cpp_port,domains_assigned)
                        # CHeck if load fail because need more base domains
                        if isinstance(self.process, int) and self.process == -1:
                            # More base domains needed
                            continue

                        # Exit the loop
                        break
                    else:
                        # Every try ran out of memory: the offered domains are all used up. Do not
                        # register a worker without a llama-server (issue #251: a load is no longer
                        # given domain 0 by accident, so a model larger than the domains it gets can fail here)
                        logger.error(f"Cannot load the GGUF model {self.worker_model_info.model}: its weights do not fit the NPU domains {domains_assigned} (each holds about 2 GiB). Free NPU domains (max_number_models_loaded_in_memory) and load it again.")
                        return False

                    # SUccess
                    return True

                except:
                    logger.error(f"No response received creating the Worker of the model {self.worker_model_info.model} in {int(rkllama.config.get('model', 'max_seconds_waiting_worker_response'))} seconds.")
                    if self.process is not None and not isinstance(self.process, int):
                        self.process.kill()
                        self.process.wait(timeout=5)
                    return False
                
            # RKLLM and RKNN normal workflow
            if is_rkllm_model(self.worker_model_info.model): 
                self.worker_model_info.num_ctx = context_length_from_options(options)
                # RKLLM
                self.process = Process(target=run_rkllm_worker, args=(self.worker_model_info.model, self.task_queue, result_queue, model_path, model_dir, options, base_domain_ids[0]))
            
            else:
                # RKNN
                self.process = Process(target=run_rknn_worker, args=(self.worker_model_info.model, self.task_queue, result_queue, model_dir, options))
                
            # Start the worker
            self.process.start() 

            # Wait to confirm initialization
            try:
                creation_status = result_queue.get(timeout=int(rkllama.config.get('model', 'max_seconds_waiting_worker_response')))
                result_queue.close()
            except:
                logger.error(f"No response received creating the Worker of the model {self.worker_model_info.model} in {int(rkllama.config.get('model', 'max_seconds_waiting_worker_response'))} seconds.")
                result_queue.close()
                self.process.terminate()
                return False
                
            if creation_status == WORKER_TASK_ERROR:
                result_queue.close()
                self.process.terminate()
                return False
            
            return True
            
