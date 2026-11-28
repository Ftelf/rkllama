"""
Off-device regression tests for issue #41: after a cold load started by several
simultaneous requests, the new model worker sometimes hung for good.

Workers are forked from the multi-threaded server. When another server thread is in
the middle of writing a log line at the moment of the fork, the child inherits that
stream's buffer lock in the locked state, owned by a thread that does not exist in the
child. ``logging`` re-creates its handler locks after a fork, but not the stream's lock.
The worker then hangs in its first INFO log line, never runs a task and ignores the
unload. On RK3588 (rk-sbox C-075) py-spy showed the stuck worker's only thread in
``StreamHandler.emit`` -> ``stream.write``.

Fix under test: ``_reopen_inherited_streams`` gives the forked worker new stream objects
(fresh locks) on the same file descriptors before anything writes.

The hang is made deterministic: a thread logs a line larger than a pipe's buffer into a
pipe nobody reads yet, so it blocks inside ``write`` holding the stream's lock, and the
fork happens while it is blocked there. Only then does a reader drain the pipe.

Uses the fake-module harness from test_worker_pipe_guard.py (no NPU). Needs the
``fork`` start method (Linux default; available on macOS).
"""
import logging
import multiprocessing
import os
import select
import sys
import threading
import time

import pytest

from test_worker_pipe_guard import _install_fakes, _load_worker_module

FORK = multiprocessing.get_context("fork")
CHILD_TIMEOUT = 10   # a child that is not stuck answers in well under a second
HANG_PROBE = 1.5     # how long the control waits to call a child stuck (the lock is held forever)

# Python 3.12 warns on every fork of a multi-threaded process: that hazard is the subject here
pytestmark = pytest.mark.filterwarnings("ignore:.*use of fork\\(\\) may lead to deadlocks:DeprecationWarning")


@pytest.fixture
def worker_mod():
    _install_fakes()
    return _load_worker_module()


class _LockedPipeLog:
    """A logger whose handler writes to a pipe, plus a thread that holds the pipe
    stream's lock: it logs a line larger than the pipe buffer while nobody reads."""

    def __init__(self, logger):
        self.logger = logger
        self.read_fd, write_fd = os.pipe()
        self.stream = open(write_fd, "w", encoding="utf-8")
        self.handler = logging.StreamHandler(self.stream)
        self.handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(self.handler)
        self.data = bytearray()
        self._drainer = None

    def hold_lock(self):
        writer = threading.Thread(target=self.logger.warning, args=("x" * (1 << 20),), daemon=True)
        writer.start()
        # The pipe is full once it no longer accepts a write: the thread is then blocked
        # inside write(), holding the stream's lock
        deadline = time.monotonic() + 5
        while select.select([], [self.stream.fileno()], [], 0)[1]:
            assert time.monotonic() < deadline, "the writer thread never filled the pipe"
            time.sleep(0.01)
        time.sleep(0.05)  # the pipe is full; let the writer settle into its blocking write

    def drain(self):
        """Start reading the pipe: the blocked writer completes; a child writing its own
        new stream completes too, a child stuck on the inherited lock stays stuck."""
        def read():
            while True:
                chunk = os.read(self.read_fd, 1 << 16)
                if not chunk:
                    return
                self.data.extend(chunk)
        self._drainer = threading.Thread(target=read, daemon=True)
        self._drainer.start()

    def wait_for(self, text, timeout=CHILD_TIMEOUT):
        deadline = time.monotonic() + timeout
        while text.encode() not in self.data and time.monotonic() < deadline:
            time.sleep(0.01)
        return text.encode() in self.data

    def close(self):
        self.logger.removeHandler(self.handler)


@pytest.fixture
def locked_log(request):
    logger = logging.getLogger(f"test41.{request.node.name}")
    logger.propagate = False
    logger.setLevel(logging.INFO)
    log = _LockedPipeLog(logger)
    yield log
    log.close()


def _start_child(target, *args):
    process = FORK.Process(target=target, args=args, daemon=True)
    process.start()
    return process


def _child_logs(worker_mod, logger_name, reopen, done):
    if reopen:
        worker_mod._reopen_inherited_streams()
    logging.getLogger(logger_name).info("child logged after the fork")
    done.put("logged")


def _stop(process):
    if process.is_alive():
        process.kill()
    process.join(5)


def test_control_without_the_fix_the_forked_child_hangs_in_its_first_log_line(worker_mod, locked_log):
    """The instrument: without ``_reopen_inherited_streams`` the child really hangs on the
    inherited lock even though the pipe is drained. If this ever passes through, the test
    below would be green for the wrong reason."""
    locked_log.hold_lock()
    done = FORK.Queue()
    process = _start_child(_child_logs, worker_mod, locked_log.logger.name, False, done)
    try:
        locked_log.drain()
        time.sleep(HANG_PROBE)
        assert done.empty(), "control failed: the child logged through an inherited locked stream"
        assert process.is_alive()
    finally:
        _stop(process)


def test_forked_child_logs_although_a_stream_was_locked_at_the_fork(worker_mod, locked_log):
    locked_log.hold_lock()
    done = FORK.Queue()
    process = _start_child(_child_logs, worker_mod, locked_log.logger.name, True, done)
    try:
        locked_log.drain()
        assert done.get(timeout=CHILD_TIMEOUT) == "logged"
        assert locked_log.wait_for("child logged after the fork"), "the child's line never reached the pipe"
    finally:
        _stop(process)


def _child_runs_worker(worker_mod, task_queue, result_queue):
    worker_mod.run_rkllm_worker("fake-model", task_queue, result_queue, model_path="unused", model_dir="unused")


def test_forked_rkllm_worker_answers_although_the_log_stream_was_locked_at_the_fork(worker_mod, monkeypatch):
    """The real worker entry point, forked like Worker.create_worker_process does: it logs
    "Running inference" before its first run (where the board's worker hung) and must still
    answer and exit on the unload."""
    root = logging.getLogger()
    monkeypatch.setattr(root, "level", logging.INFO)
    log = _LockedPipeLog(root)
    task_queue, result_queue = FORK.Queue(), FORK.Queue()
    parent_conn, child_conn = FORK.Pipe()
    task_queue.put((child_conn, worker_mod.WORKER_TASK_INFERENCE, "text", "text", "hello", {}))
    task_queue.put((None, worker_mod.WORKER_TASK_UNLOAD_MODEL, None, None, None, None))
    try:
        log.hold_lock()
        process = _start_child(_child_runs_worker, worker_mod, task_queue, result_queue)
        try:
            log.drain()
            assert result_queue.get(timeout=CHILD_TIMEOUT) == worker_mod.WORKER_TASK_FINISHED, "the model load was not announced"
            assert parent_conn.poll(CHILD_TIMEOUT), "the worker never answered the inference"
            answer = parent_conn.recv()
            assert isinstance(answer, tuple) and answer[0] == worker_mod.WORKER_TASK_FINISHED, answer
            process.join(CHILD_TIMEOUT)
            assert process.exitcode == 0, f"the worker did not exit after the unload (exitcode {process.exitcode})"
            assert log.wait_for("Running inference for model fake-model"), "the worker's log line never reached the pipe"
        finally:
            _stop(process)
    finally:
        log.close()


def _child_reports_streams(worker_mod, file_handler, done):
    old = (sys.stdout, sys.stderr, file_handler.stream)
    worker_mod._reopen_inherited_streams()
    new = (sys.stdout, sys.stderr, file_handler.stream)
    file_handler.stream.write("child line\n")
    file_handler.stream.flush()
    done.put({
        "replaced": [o is not n for o, n in zip(old, new)],
        "same_fds": [o.fileno() == n.fileno() for o, n in zip(old[:2], new[:2])],
        "kept_alive": all(any(o is k for k in worker_mod._inherited_streams) for o in old),
        "file_name": new[2].name,
    })


def test_a_log_file_is_reopened_by_name_in_append_mode(worker_mod, tmp_path):
    """A FileHandler (the server's rkllama_server.log) gets a new stream on the same file,
    appended to, not truncated; stdout and stderr get new objects on the same descriptors;
    the old objects are kept alive (finalizing one would flush it)."""
    path = tmp_path / "server.log"
    path.write_text("before the fork\n")
    file_handler = logging.FileHandler(str(path))
    logger = logging.getLogger("test41.file")
    logger.addHandler(file_handler)
    try:
        if sys.stdout.fileno() < 0:
            pytest.skip("stdout has no descriptor")
    except (AttributeError, OSError, ValueError):
        pytest.skip("stdout has no descriptor under this capture mode")
    done = FORK.Queue()
    process = _start_child(_child_reports_streams, worker_mod, file_handler, done)
    try:
        report = done.get(timeout=CHILD_TIMEOUT)
    finally:
        _stop(process)
        logger.removeHandler(file_handler)
        file_handler.close()
    assert report["replaced"] == [True, True, True]
    assert report["same_fds"] == [True, True]
    assert report["kept_alive"]
    assert report["file_name"] == str(path)
    assert path.read_text() == "before the fork\nchild line\n"


def test_in_process_call_changes_nothing(worker_mod):
    """Called outside a multiprocessing child (worker functions run in-process in tests),
    the caller's streams and handlers stay as they are."""
    before = (sys.stdout, sys.stderr, [h.stream for h in logging.getLogger().handlers if isinstance(h, logging.StreamHandler)])
    worker_mod._reopen_inherited_streams()
    after = (sys.stdout, sys.stderr, [h.stream for h in logging.getLogger().handlers if isinstance(h, logging.StreamHandler)])
    assert before[0] is after[0] and before[1] is after[1]
    assert all(b is a for b, a in zip(before[2], after[2]))


@pytest.mark.parametrize("entry, args", [
    ("run_rkllm_worker", ("m", None, None, "path", "dir")),
    ("run_rknn_worker", ("m", None, None, "dir")),
    ("run_image_generator", (None, None)),
])
def test_every_forked_entry_point_reopens_the_streams_first(worker_mod, monkeypatch, entry, args):
    """Each function a worker process is forked into calls ``_reopen_inherited_streams``
    before anything else (the signal reset already logs nothing, but any later line could)."""
    calls = []

    class Stop(Exception):
        pass

    def reopen():
        calls.append("reopen")

    def reset():
        calls.append("reset")
        raise Stop

    monkeypatch.setattr(worker_mod, "_reopen_inherited_streams", reopen)
    monkeypatch.setattr(worker_mod, "_reset_inherited_signal_handlers", reset)
    with pytest.raises(Stop):
        getattr(worker_mod, entry)(*args)
    assert calls == ["reopen", "reset"]
