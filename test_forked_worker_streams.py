"""_reopen_inherited_streams guards against a fork while another thread writes to a log stream. The
tests force that case: a thread blocks in write() on a full pipe during the fork. They ask for the fork
start method, because macOS does not use it by default."""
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
CHILD_TIMEOUT = 10
HANG_PROBE = 1.5     # a child that has not logged after this time counts as stuck

# Python 3.12 warns about a fork with more than one thread, which these tests do on purpose
pytestmark = pytest.mark.filterwarnings("ignore:.*use of fork\\(\\) may lead to deadlocks:DeprecationWarning")


@pytest.fixture
def worker_mod():
    _install_fakes()
    return _load_worker_module()


class _LockedPipeLog:
    """A log handler that writes to a pipe. hold_lock() leaves a thread blocked in write() with the
    lock of the stream, because its line is larger than the pipe buffer and nobody reads the pipe."""

    def __init__(self, logger):
        self.logger = logger
        self.read_fd, write_fd = os.pipe()
        self.stream = open(write_fd, "w", encoding="utf-8")
        self.handler = logging.StreamHandler(self.stream)
        self.handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(self.handler)
        self.data = bytearray()
        self._writer = None
        self._drainer = None

    def hold_lock(self):
        self._writer = threading.Thread(target=self.logger.warning, args=("x" * (1 << 20),), daemon=True)
        self._writer.start()
        # A full pipe shows that the thread is inside write() and holds the lock of the stream
        deadline = time.monotonic() + 5
        while select.select([], [self.stream.fileno()], [], 0)[1]:
            assert time.monotonic() < deadline, "the writer thread never filled the pipe"
            time.sleep(0.01)
        time.sleep(0.05)  # time for the writer to reach the write that blocks

    def drain(self):
        """Read the pipe, so the blocked writer can end. A child that still writes to the inherited
        stream stays stuck, because the writer thread does not exist there."""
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
        if self._drainer is None:
            self.drain()  # the blocked writer ends only when something reads the pipe
        if self._writer is not None:
            self._writer.join(CHILD_TIMEOUT)
            assert not self._writer.is_alive()
        self.stream.close()
        self._drainer.join(CHILD_TIMEOUT)
        assert not self._drainer.is_alive()
        os.close(self.read_fd)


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
    """Shows that the setup really locks the stream of the child, so the next test can fail."""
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
    """The same for the real worker function. A worker that hangs in a log line gives no error: it
    never answers and ignores the unload."""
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
    """Other tests call run_rkllm_worker in the test process, whose streams must stay."""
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
