"""The real processes of these tests use the spawn context, because a fork of this multi-threaded
test process can deadlock the child."""
import atexit
import multiprocessing
import multiprocessing.connection
import signal
import subprocess
import sys
import threading
import time
import types

import pytest

from test_model_loading import _limit_models, _use_fake_workers
from test_worker_pipe_guard import _install_fakes, _load_worker_module

SPAWN = multiprocessing.get_context("spawn")


@pytest.fixture
def env(monkeypatch):
    """A WorkerManager from the real __init__, without the kill of orphans and the monitor thread. Its
    atexit handler is removed at the end, because it kills all child processes of pytest."""
    _install_fakes()
    worker_mod = _load_worker_module()
    saved = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}
    monkeypatch.setattr(worker_mod, "_kill_orphaned_workers", lambda: None)
    monkeypatch.setattr(worker_mod.WorkerManager, "start_models_monitor", lambda self, interval=60: None)
    manager = worker_mod.WorkerManager()
    yield types.SimpleNamespace(worker_mod=worker_mod, manager=manager)
    atexit.unregister(manager.stop_all)
    for sig, handler in saved.items():
        signal.signal(sig, handler)


def _started_process():
    process = SPAWN.Process(target=time.sleep, args=(60,), daemon=True)
    process.start()
    return process


def _kill(process):
    process.kill()
    process.join(10)
    assert process.exitcode == -signal.SIGKILL, f"child did not die from SIGKILL: exitcode={process.exitcode}"


def _real_worker(name, process):
    return types.SimpleNamespace(
        process=process, task_queue=SPAWN.Queue(),
        pipe_closed_without_result=False,
        worker_model_info=types.SimpleNamespace(model=name, base_domain_id=[1], last_call=None, expires_at=None, keep_alive=None))


class _FakeProcess:
    pid = 4242

    def __init__(self, alive, exitcode=None, on_is_alive=None):
        self.alive = alive
        self.exitcode = exitcode
        self.on_is_alive = on_is_alive
        self.joined = False
        self.killed = False

    def is_alive(self):
        if self.on_is_alive is not None:
            on_is_alive, self.on_is_alive = self.on_is_alive, None
            on_is_alive()
        return self.alive

    def join(self, timeout=None):
        self.joined = True

    def kill(self):
        self.killed = True


class _FakeQueue:
    def __init__(self):
        self.items = []
        self.closed = False

    def put(self, item):
        self.items.append(item)

    def close(self):
        self.closed = True


def _fake_worker(name, process, domain=1):
    return types.SimpleNamespace(
        process=process, task_queue=_FakeQueue(),
        pipe_closed_without_result=False,
        worker_model_info=types.SimpleNamespace(model=name, size=0, base_domain_id=[domain],
                                                last_call=None, expires_at=None, keep_alive=None))


def _dead_fake_worker(name):
    return _fake_worker(name, _FakeProcess(alive=False, exitcode=-signal.SIGKILL))


def _live_fake_worker(name):
    return _fake_worker(name, _FakeProcess(alive=True))


def test_pipe_queued_to_a_dead_worker_never_reaches_eof():
    """The reason why TrackedConnection also watches the process: the queue keeps a duplicate of the
    worker end until a process unpickles the task."""
    task_queue = SPAWN.Queue()
    reader, worker_end = SPAWN.Pipe()
    try:
        task_queue.put((worker_end, "TASK"))
        task_queue.close()
        task_queue.join_thread()  # the feeder thread has then pickled the worker end
        worker_end.close()

        assert reader.poll(1.0) is False, "the reader got EOF: the queued worker end is not kept open any more"
    finally:
        reader.close()


def test_reader_fails_fast_when_the_worker_died_with_the_task_queued(env):
    process = _started_process()
    worker = _real_worker("m", process)
    try:
        _kill(process)
        env.manager.workers["m"] = worker

        conn = env.manager._send_tracked_task("m", ("TASK",))
        started = time.monotonic()
        ready = conn.poll(5)
        waited = time.monotonic() - started

        assert ready is True, "poll() did not report the dead worker"
        assert waited < 1, f"the reader waited {waited:.1f}s for a worker that is already dead"
        with pytest.raises(EOFError, match="exitcode=-9"):
            conn.recv()
        conn.close()
        assert not env.manager.is_busy("m")
    finally:
        worker.task_queue.close()
        if process.is_alive():
            process.kill()
        process.join(10)


DIED_WITHOUT_FINISHING = "without finishing the request"


def _dead_worker_errors(caplog):
    return [r for r in caplog.records
            if r.name == "rkllama.worker" and r.levelname == "ERROR" and DIED_WITHOUT_FINISHING in r.getMessage()]


def test_answer_sent_before_the_worker_died_wins_over_its_death(env, caplog):
    """poll() finds the data and the dead process ready at the same time. The data comes first, so the
    log does not report a failed request while its answer is still unread."""
    caplog.set_level("ERROR", logger="rkllama.worker")
    process = _started_process()
    worker = _real_worker("m", process)
    worker_end = None
    try:
        env.manager.workers["m"] = worker
        conn = env.manager._send_tracked_task("m", ("TASK",))

        # The process only sleeps, so the test answers in its place
        worker_end, task = worker.task_queue.get(timeout=5)
        assert task == "TASK"
        worker_end.send("last token")
        _kill(process)

        assert conn.poll(5) is True
        assert _dead_worker_errors(caplog) == [], "the worker was reported dead while its answer was still unread"
        assert conn.recv() == "last token"

        # Shows that the log check above can fail
        started = time.monotonic()
        assert conn.poll(5) is True, "poll() did not report the dead worker after its last message"
        assert time.monotonic() - started < 1
        assert len(_dead_worker_errors(caplog)) == 1
        with pytest.raises(EOFError):
            conn.recv()
        conn.close()
    finally:
        if worker_end is not None:
            worker_end.close()
        worker.task_queue.close()
        if process.is_alive():
            process.kill()
        process.join(10)


def test_data_still_in_the_pipe_is_read_after_the_death_was_seen(env):
    """poll() reports data in the pipe before a dead process, so the test writes only after poll() saw
    the death. Then only the check in recv() can find the message."""
    process = _started_process()
    worker = _real_worker("m", process)
    worker_end = None
    try:
        env.manager.workers["m"] = worker
        conn = env.manager._send_tracked_task("m", ("TASK",))
        worker_end, task = worker.task_queue.get(timeout=5)
        _kill(process)

        assert conn.poll(5) is True, "poll() did not report the dead worker"
        worker_end.send("still buffered")

        assert conn.recv() == "still buffered", "recv() dropped data that was still in the pipe"
        with pytest.raises(EOFError, match="exitcode=-9"):
            conn.recv()
        conn.close()
    finally:
        if worker_end is not None:
            worker_end.close()
        worker.task_queue.close()
        if process.is_alive():
            process.kill()
        process.join(10)


def test_worker_without_sentinel_falls_back_to_plain_poll(env):
    worker = _fake_worker("m", None)
    env.manager.workers["m"] = worker
    conn = env.manager._send_tracked_task("m", ("TASK",))
    (worker_end, task), = worker.task_queue.items
    try:
        assert conn.poll(0.1) is False
        worker_end.send("token")
        assert conn.poll(1) is True and conn.recv() == "token"
        worker_end.close()
        assert conn.poll(1) is True
        with pytest.raises(EOFError):
            conn.recv()
    finally:
        worker_end.close()
        conn.close()


def _registering_loader(env, calls):
    def loader(model_name, options):
        calls.append(model_name)
        env.manager.workers[model_name] = _live_fake_worker(model_name)
        return None
    return loader


def test_request_reloads_a_model_whose_worker_died(env):
    calls = []
    env.manager.set_model_loader(_registering_loader(env, calls))
    dead = _dead_fake_worker("m")
    env.manager.workers["m"] = dead

    assert env.manager.load_and_begin_request("m") is None

    assert calls == ["m"], f"the model with a dead worker was loaded {len(calls)} times"
    assert env.manager.workers["m"] is not dead, "the dead worker is still registered"
    assert env.manager._busy == {"m": 1}
    assert dead.process.joined and dead.task_queue.closed, "the dead worker was not cleaned up"


def test_request_on_a_live_worker_does_not_reload(env):
    calls = []
    env.manager.set_model_loader(_registering_loader(env, calls))
    live = _live_fake_worker("m")
    env.manager.workers["m"] = live

    assert env.manager.load_and_begin_request("m") is None

    assert calls == [], "a model with a live worker was loaded again"
    assert env.manager.workers["m"] is live
    assert env.manager._busy == {"m": 1}


@pytest.mark.parametrize("entry", ["request", "reaper"])
def test_gguf_worker_whose_load_started_no_process_is_dropped(env, entry):
    """-1 is the result of run_llama_cpp_model_server if the weights do not fit the NPU domains. Such a
    load fails and registers no worker, so this test covers only the guard for an int process."""
    calls = []
    env.manager.set_model_loader(_registering_loader(env, calls))
    broken = _fake_worker("m", -1)
    env.manager.workers["m"] = broken

    if entry == "request":
        assert env.manager.load_and_begin_request("m") is None
        assert calls == ["m"], f"the model was loaded {len(calls)} times"
        assert env.manager.workers["m"] is not broken
        assert env.manager._busy == {"m": 1}
    else:
        env.manager.reap_dead_workers()
        assert "m" not in env.manager.workers, "the reaper kept a worker without a process"
        assert calls == []
    assert broken.task_queue.closed, "the worker without a process was not cleaned up"


class _NotYetReaped:
    """Reports a real process as alive for the first calls of is_alive(). On RK3588, a killed RKLLM
    worker closes its request pipe about 1 s before its process exits, and a new request can come in
    that time."""

    def __init__(self, process):
        self._process = process
        self.alive_answers = 3

    @property
    def sentinel(self):
        return self._process.sentinel

    @property
    def pid(self):
        return self._process.pid

    @property
    def exitcode(self):
        return None if self.alive_answers else self._process.exitcode

    def is_alive(self):
        if self.alive_answers:
            self.alive_answers -= 1
            return True
        return self._process.is_alive()

    def join(self, timeout=None):
        self._process.join(timeout)


def test_request_right_after_the_pipe_closed_reloads_the_not_yet_reaped_worker(env):
    process = _started_process()
    dying = _NotYetReaped(process)
    worker = _real_worker("m", dying)
    worker_end = None
    calls = []
    env.manager.set_model_loader(_registering_loader(env, calls))
    try:
        env.manager.workers["m"] = worker
        conn = env.manager._send_tracked_task("m", ("TASK",))
        worker_end, task = worker.task_queue.get(timeout=5)

        # The order of a killed worker: the pipe closes first, the process ends later
        worker_end.close()
        assert conn.poll(5) is True
        with pytest.raises(EOFError):
            conn.recv()
        conn.close()
        _kill(process)  # `dying` still reports it as alive

        assert env.manager.load_and_begin_request("m") is None

        assert calls == ["m"], f"the model whose worker closed its pipe was loaded {len(calls)} times"
        assert env.manager.workers["m"] is not worker, "the next request was queued to the dying worker"
        assert env.manager._busy == {"m": 1}
        assert dying.alive_answers == 0, "the dying worker got no time to exit"
        assert worker.pipe_closed_without_result is True
    finally:
        if worker_end is not None:
            worker_end.close()
        worker.task_queue.close()
        if process.is_alive():
            process.kill()
        process.join(10)


def test_dead_signal_seen_by_poll_flags_the_not_yet_reaped_worker(env):
    """The task is still in the queue, so the pipe gives no EOF and only poll() sees the death. That
    alone must flag the worker."""
    process = _started_process()
    dying = _NotYetReaped(process)
    worker = _real_worker("m", dying)
    calls = []
    env.manager.set_model_loader(_registering_loader(env, calls))
    try:
        env.manager.workers["m"] = worker
        conn = env.manager._send_tracked_task("m", ("TASK",))
        _kill(process)

        assert conn.poll(5) is True, "poll() did not report the dead worker"
        assert worker.pipe_closed_without_result is True, "the death seen by poll() did not flag the worker"
        conn.close()

        assert env.manager.load_and_begin_request("m") is None
        assert calls == ["m"], f"the model whose worker died was loaded {len(calls)} times"
        assert env.manager.workers["m"] is not worker
        assert env.manager._busy == {"m": 1}
    finally:
        worker.task_queue.close()
        if process.is_alive():
            process.kill()
        process.join(10)


def test_a_finished_request_does_not_flag_a_live_worker(env):
    """The worker closes its end also after a complete answer, and that must not count as a pipe that
    closed without a result."""
    process = _started_process()
    worker = _real_worker("m", process)
    worker_end = None
    calls = []
    env.manager.set_model_loader(_registering_loader(env, calls))
    try:
        env.manager.workers["m"] = worker
        conn = env.manager._send_tracked_task("m", ("TASK",))
        worker_end, task = worker.task_queue.get(timeout=5)
        worker_end.send(("FINISHED", 1, 2, 3, 4))
        worker_end.close()

        assert conn.poll(5) is True and conn.recv() == ("FINISHED", 1, 2, 3, 4)
        conn.close()

        assert worker.pipe_closed_without_result is False, "a request that got its answer flagged the worker"
        assert env.manager.load_and_begin_request("m") is None
        assert calls == [] and env.manager.workers["m"] is worker
        assert process.is_alive()
    finally:
        if worker_end is not None:
            worker_end.close()
        worker.task_queue.close()
        process.kill()
        process.join(10)


RUN_ON = "import os, signal, time; os.closerange(3, 256); time.sleep({}); os.kill(os.getpid(), signal.SIGKILL)"


def _started_process_without_files(seconds):
    """A process whose sentinel is ready and that runs for some seconds more."""
    process = SPAWN.Process(target=exec, args=(RUN_ON.format(seconds),), daemon=True)
    process.start()
    assert multiprocessing.connection.wait([process.sentinel], 10), "the process did not close its files"
    return process


@pytest.mark.parametrize("entry", ["request", "reaper"])
def test_an_idle_worker_that_is_about_to_exit_is_replaced_after_its_exit(env, caplog, entry):
    process = _started_process_without_files(1)
    worker = _real_worker("m", process)
    calls = []

    def loader(model_name, options):
        assert process.exitcode is not None, "the model was loaded before the old process was gone"
        return _registering_loader(env, calls)(model_name, options)

    env.manager.set_model_loader(loader)
    env.manager.workers["m"] = worker
    try:
        assert process.is_alive()

        if entry == "request":
            assert env.manager.load_and_begin_request("m") is None
            assert calls == ["m"]
            assert env.manager.workers["m"] is not worker
            assert env.manager._busy == {"m": 1}
        else:
            env.manager.reap_dead_workers()
            assert env.manager.workers == {}

        [removal] = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
        assert "died unexpectedly (exitcode=-9)" in removal
    finally:
        worker.task_queue.close()
        process.kill()
        process.join(10)


def test_a_worker_that_closed_its_files_and_runs_on_after_the_limit_is_kept(env, monkeypatch, caplog):
    monkeypatch.setattr(env.worker_mod, "ORPHAN_EXIT_WAIT_SECONDS", 0.3)
    process = _started_process_without_files(60)
    worker = _real_worker("m", process)
    calls = []
    env.manager.set_model_loader(_registering_loader(env, calls))
    env.manager.workers["m"] = worker
    try:
        started = time.monotonic()
        assert env.manager.load_and_begin_request("m") is None

        assert time.monotonic() - started < 2
        assert calls == []
        assert env.manager.workers["m"] is worker
        [error] = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
        assert f"pid {process.pid}" in error and "after 0.3 s" in error
    finally:
        worker.task_queue.close()
        process.kill()
        process.join(10)


def test_a_healthy_worker_gets_its_request_without_a_wait(env, monkeypatch):
    process = _started_process()
    worker = _real_worker("m", process)
    waits = []
    real_wait = env.worker_mod.wait

    def wait(object_list, timeout=None):
        waits.append(timeout)
        return real_wait(object_list, timeout)

    monkeypatch.setattr(env.worker_mod, "wait", wait)
    monkeypatch.setattr(env.worker_mod, "_wait_for_exit", lambda is_alive, timeout: waits.append(timeout))
    env.manager.workers["m"] = worker
    try:
        assert env.manager.load_and_begin_request("m") is None

        assert waits == [0], "only the check of the sentinel, which does not wait"
        assert env.manager.workers["m"] is worker
    finally:
        worker.task_queue.close()
        process.kill()
        process.join(10)


def test_flagged_worker_still_running_after_the_limit_is_kept(env, monkeypatch, caplog):
    """A killed worker closes its pipes before its process ends, so the flag does not prove that the
    process has ended."""
    monkeypatch.setattr(env.worker_mod, "DEAD_WORKER_EXIT_WAIT_SECONDS", 0.2)
    caplog.set_level("ERROR", logger="rkllama.worker")
    calls = []
    env.manager.set_model_loader(_registering_loader(env, calls))
    running = _live_fake_worker("m")
    running.pipe_closed_without_result = True
    env.manager.workers["m"] = running

    assert env.manager.load_and_begin_request("m") is None

    assert calls == [], "a running worker was replaced"
    assert env.manager.workers["m"] is running
    assert env.manager._busy == {"m": 1}
    assert not running.process.killed, "the running worker was killed"
    assert not running.task_queue.closed, "the running worker's task queue was closed"
    errors = [r.getMessage() for r in caplog.records if r.name == "rkllama.worker" and r.levelname == "ERROR"]
    assert len(errors) == 1 and "m" in errors[0] and "pid 4242" in errors[0] and "after 0.2 s" in errors[0], errors
    assert running.pipe_closed_without_result is False, "the next request would wait for the running worker again"


@pytest.mark.parametrize("seconds, limit", [(1.5, 10), (60, 0.2)], ids=["exits", "runs-on"])
def test_a_flagged_llama_server_is_replaced_after_its_exit_or_kept(env, monkeypatch, seconds, limit):
    """llama-server is a subprocess.Popen, which has no sentinel and whose wait() raises at its limit.
    The 1.5 s are longer than the join after the wait, which could hide a missing wait."""
    monkeypatch.setattr(env.worker_mod, "DEAD_WORKER_EXIT_WAIT_SECONDS", limit)
    monkeypatch.setattr(env.worker_mod, "is_gguf_model", lambda name: True)
    process = subprocess.Popen([sys.executable, "-c", f"import time; time.sleep({seconds})"])
    worker = _fake_worker("m", process)
    worker.pipe_closed_without_result = True
    returncodes = []

    def loader(model_name, options):
        returncodes.append(process.returncode)
        return _registering_loader(env, [])(model_name, options)

    env.manager.set_model_loader(loader)
    env.manager.workers["m"] = worker
    try:
        assert env.manager.load_and_begin_request("m") is None

        assert env.manager._busy == {"m": 1}
        if seconds < limit:
            assert returncodes == [0], "the model was not loaded once, after the exit of the old process"
            assert env.manager.workers["m"] is not worker
        else:
            assert returncodes == []
            assert env.manager.workers["m"] is worker
            assert worker.pipe_closed_without_result is False
    finally:
        process.kill()
        process.wait()


def test_flag_on_the_old_worker_does_not_touch_its_replacement(env, caplog):
    caplog.set_level("ERROR", logger="rkllama.worker")
    calls = []
    env.manager.set_model_loader(_registering_loader(env, calls))
    old = _live_fake_worker("m")
    env.manager.workers["m"] = old
    conn = env.manager._send_tracked_task("m", ("TASK",))
    (worker_end, task), = old.task_queue.items
    replacement = _live_fake_worker("m")
    env.manager.workers["m"] = replacement
    try:
        worker_end.close()
        assert conn.poll(1) is True
        with pytest.raises(EOFError):
            conn.recv()
    finally:
        worker_end.close()
        conn.close()

    assert old.pipe_closed_without_result is True
    assert replacement.pipe_closed_without_result is False, "the flag hit the replacement worker"
    assert env.manager.load_and_begin_request("m") is None
    assert calls == [] and env.manager.workers["m"] is replacement
    assert [r for r in caplog.records if r.levelname == "ERROR"] == []


def test_closing_the_pipe_on_the_server_side_does_not_flag_the_worker(env):
    """A read from the closed own end raises OSError and not EOFError, and says nothing about the
    worker."""
    process = _started_process()
    worker = _real_worker("m", process)
    calls = []
    env.manager.set_model_loader(_registering_loader(env, calls))
    try:
        env.manager.workers["m"] = worker
        conn = env.manager._send_tracked_task("m", ("TASK",))
        conn.close()
        with pytest.raises(OSError):
            conn.poll(0)
        with pytest.raises(OSError):
            conn.recv()

        assert worker.pipe_closed_without_result is False, "the server's own close flagged the worker"
        assert env.manager.load_and_begin_request("m") is None
        assert calls == [] and env.manager.workers["m"] is worker
    finally:
        worker.task_queue.close()
        process.kill()
        process.join(10)


def test_reaper_keeps_a_replacement_worker(env):
    """The reaper holds _load_lock, so a real load cannot come between its check and its cleanup. The
    test covers the check of the Worker object in _drop_dead_worker_locked. load_and_begin_request
    needs it, because it finds the dead worker before it takes that lock."""
    replacement = _live_fake_worker("m")

    def replace():
        env.manager.workers["m"] = replacement

    dead = _fake_worker("m", _FakeProcess(alive=False, exitcode=-signal.SIGKILL, on_is_alive=replace))
    env.manager.workers["m"] = dead

    env.manager.reap_dead_workers()

    assert env.manager.workers.get("m") is replacement, "the reaper removed the replacement worker"
    assert not replacement.task_queue.closed, "the reaper closed the replacement worker's queue"
    assert not replacement.process.joined
    assert dead.task_queue.closed, "the dead worker was not cleaned up"


def _held_by_another_thread(cond):
    """The probe needs its own thread, because the thread that holds a re-entrant lock can take it
    again."""
    outcome = {}

    def probe():
        acquired = cond.acquire(blocking=False)
        if acquired:
            cond.release()
        outcome["held"] = not acquired

    thread = threading.Thread(target=probe, daemon=True)
    thread.start()
    thread.join(5)
    assert not thread.is_alive(), "the lock probe never returned"
    return outcome["held"]


def test_reaper_drops_a_dead_worker_only_while_holding_the_load_lock(env, monkeypatch):
    """Loads register their worker under the same lock, so no load comes between the check and the
    cleanup."""
    dead = _dead_fake_worker("m")
    env.manager.workers["m"] = dead
    real_drop = env.manager._drop_dead_worker_locked

    def drop_checking_the_lock(model_name, worker):
        assert _held_by_another_thread(env.manager._load_lock), \
            "reap_dead_workers dropped a worker without holding the load lock"
        real_drop(model_name, worker)

    monkeypatch.setattr(env.manager, "_drop_dead_worker_locked", drop_checking_the_lock)

    env.manager.reap_dead_workers()

    assert "m" not in env.manager.workers


def test_reaping_a_dead_worker_wakes_a_load_waiting_for_its_domain(env, monkeypatch):
    """The open request marks the dead model busy, so the load cannot unload it and waits for its
    domain."""
    _limit_models(env, monkeypatch, 1)
    created = []
    _use_fake_workers(env, monkeypatch, created)
    monkeypatch.setattr(env.manager, "_domain_wait_timeout", lambda: 30)
    env.manager.workers["dead"] = _dead_fake_worker("dead")
    assert env.manager.begin_request("dead")

    cond = env.manager._workers_cond
    real_wait = cond.wait
    load_waits = threading.Event()

    def wait(timeout=None):
        # The lock is still held here, so the reaper cannot notify before real_wait sleeps
        load_waits.set()
        return real_wait(timeout)

    monkeypatch.setattr(cond, "wait", wait)
    outcome = {}
    load = threading.Thread(target=lambda: outcome.setdefault("result", env.manager.add_worker("b", "b.rkllm", "dir")),
                            daemon=True)
    load.start()
    assert load_waits.wait(5), "the load did not wait for the domain held by the dead worker"

    env.manager.reap_dead_workers()

    load.join(5)
    assert not load.is_alive(), "reaping the dead worker did not wake the waiting load"
    assert outcome == {"result": True}, outcome
    assert set(env.manager.workers) == {"b"}
    assert created[0].worker_model_info.base_domain_id == [1], "the load did not get the freed domain"


@pytest.mark.parametrize("unload", ["removed", "replaced"])
def test_abort_after_unload_reaches_the_task_of_the_request(env, unload):
    original = _live_fake_worker("m")
    env.manager.workers["m"] = original
    conn = env.manager._send_tracked_task("m", ("TASK",))
    replacement = _live_fake_worker("m")
    if unload == "removed":
        del env.manager.workers["m"]
    else:
        env.manager.workers["m"] = replacement

    try:
        conn.request_abort()
    finally:
        conn.close()

    task_conn = original.task_queue.items[0][0]
    assert task_conn.poll(1), "the abort did not reach the task of the request"
    assert task_conn.recv() == env.worker_mod.WORKER_TASK_ABORT_REQUEST
    assert replacement.task_queue.items == [], "the abort reached another worker"


def test_update_expiration_of_an_unloaded_model_is_a_noop(env):
    env.manager.update_expiration_date_for_model("gone")
    env.manager.update_last_call_for_model("gone")
    assert env.manager.workers == {}
