"""
Off-device tests: an unload never cuts a running request short without waiting (issue #101, #85).

Before: the idle expiry, the memory evictions and the unload API stopped a model
whatever its running requests were doing, so a chat answer was aborted mid-stream
and the idle clock ran from the start of the request, not from its end.

Now: the idle expiry and the memory evictions skip a busy model; the unload API
(WorkerManager.unload_when_idle) waits for the running requests of the model, up
to max_seconds_waiting_worker_response, then stops it anyway; shutdown stays
immediate. Ending a request restarts the model's idle clock. The expired-model
fallback never deletes a Worker that replaced the expired one (issue #85). The RKNN
speech, transcription and translation tasks mark their model busy.

Uses the real WorkerManager of test_model_loading.py (fake workers, no NPU). The
process part of an unload (_shut_down_worker) is replaced by a recorder, so each
test sees exactly which workers were stopped. Waiting is polled with bounded joins,
never fixed sleeps.
"""
import logging
import threading
import types
from datetime import datetime, timedelta

import pytest

from test_model_loading import env, _loaded


# --- helpers ------------------------------------------------------------------

@pytest.fixture
def stops(env, monkeypatch):
    """The unloads that reached the process part: (model name, reason)."""
    recorded = []
    monkeypatch.setattr(env.manager, "_shut_down_worker",
                        lambda model_name, worker, timeout, reason: recorded.append((model_name, reason)))
    return recorded


def _in_thread(call):
    """Run call() in a daemon thread (a call stuck on a lock fails the test instead of hanging it)."""
    outcome = {}

    def runner():
        try:
            outcome["result"] = call()
        except BaseException as e:
            outcome["error"] = e

    thread = threading.Thread(target=runner, daemon=True)
    thread.start()
    return thread, outcome


def _expire(env, name):
    env.manager.workers[name].worker_model_info.expires_at = datetime.now() - timedelta(minutes=1)


# --- idle expiry: busy models stay, the idle clock runs from the end of a request ------

def test_idle_expiry_skips_a_busy_model(env, stops):
    _loaded(env, "a", 1, 5)
    _expire(env, "a")
    assert env.manager.begin_request("a")

    env.manager.unload_expired_models()

    assert stops == []
    assert "a" in env.manager.workers


def test_idle_expiry_still_unloads_an_idle_expired_model(env, stops):
    _loaded(env, "a", 1, 5)
    _expire(env, "a")

    env.manager.unload_expired_models()

    assert stops == [("a", "idle")]
    assert env.manager.workers == {}


def test_ending_a_request_restarts_the_idle_clock(env, stops):
    _loaded(env, "a", 1, 5)
    _expire(env, "a")
    expired_at = env.manager.workers["a"].worker_model_info.expires_at
    assert env.manager.begin_request("a")

    env.manager.end_request("a")

    refreshed = env.manager.workers["a"].worker_model_info.expires_at
    assert refreshed > expired_at and refreshed > datetime.now(), "expires_at must run from the end of the request"
    env.manager.unload_expired_models()
    assert stops == [], "a model whose request just ended is not idle for the full keep-alive yet"


def test_ending_one_of_two_requests_keeps_the_model_busy(env, stops):
    _loaded(env, "a", 1, 5)
    assert env.manager.begin_request("a") and env.manager.begin_request("a")

    env.manager.end_request("a")
    _expire(env, "a")
    env.manager.unload_expired_models()

    assert stops == [] and env.manager.is_busy("a")


def test_expiry_does_not_stop_a_model_that_was_refreshed_after_the_snapshot(env, stops, monkeypatch):
    """A request that started and ended between the snapshot and the stop refreshed expires_at:
    the model is idle again but no longer expired."""
    _loaded(env, "a", 1, 5)
    _expire(env, "a")
    real = env.manager._stop_if_idle

    def refreshed_first(*args, **kwargs):
        assert env.manager.begin_request("a")
        env.manager.end_request("a")
        return real(*args, **kwargs)

    monkeypatch.setattr(env.manager, "_stop_if_idle", refreshed_first)

    env.manager.unload_expired_models()

    assert stops == [] and "a" in env.manager.workers


# --- issue #85: the expiry fallback only removes the entry it snapshotted ------------------

def test_expiry_fallback_does_not_delete_a_worker_that_replaced_the_expired_one(env, monkeypatch):
    _loaded(env, "a", 2, 0)
    replacement = env.manager.workers["a"]  # what a new load of the same model registers
    _loaded(env, "a", 1, 5)
    _expire(env, "a")

    def failing_shutdown(model_name, worker, timeout, reason):
        # The old worker is already out of the dict; an entry of the same name is put back
        # inline (a real load registers under _load_lock, after this unload; the test pins
        # that the fallback checks the Worker's identity, not only its name)
        env.manager.workers["a"] = replacement
        raise RuntimeError("shutdown failed")

    monkeypatch.setattr(env.manager, "_shut_down_worker", failing_shutdown)

    env.manager.unload_expired_models()

    assert env.manager.workers["a"] is replacement


def test_expiry_fallback_removes_the_snapshotted_entry_when_the_stop_raised_before_removing_it(env, monkeypatch):
    _loaded(env, "a", 1, 5)
    _expire(env, "a")
    worker = env.manager.workers["a"]
    worker.process = object()
    killed = []
    monkeypatch.setattr(env.manager, "is_process_alive", lambda process: True)
    monkeypatch.setattr(env.manager, "kill_process", killed.append)

    def failing_stop(*args, **kwargs):
        raise RuntimeError("stop failed before it removed the entry")

    monkeypatch.setattr(env.manager, "_stop_if_idle", failing_stop)

    env.manager.unload_expired_models()

    assert env.manager.workers == {}
    assert killed == [worker.process]


# --- memory evictions: a busy model stays, an idle one is unloaded ---------------------

MEMORY_EVICTIONS = [
    pytest.param("unload_oldest_models_from_memory", True, "is_memory_available_for_model", id="oldest"),
    pytest.param("unload_oldest_rknn_models_from_memory", False, "is_memory_available_for_rknn_model", id="oldest-rknn"),
    pytest.param("unload_all_rknn_models_from_memory", False, None, id="all-rknn"),
]


def _domains(rkllm, second=False):
    """The NPU domain of a fake worker: RKLLM models hold domains 1 and up, RKNN models share domain 0 (issue #95)."""
    return ((2 if second else 1),) if rkllm else (0,)


def _evict(env, monkeypatch, method, rkllm, check):
    monkeypatch.setattr(env.worker_mod.time, "sleep", lambda seconds: None)  # eviction waits 1 s per model
    if check is not None:
        monkeypatch.setattr(env.manager, check, lambda size: False)  # never enough memory: tries every model
    getattr(env.manager, method)(*(() if check is None else (1,)))


@pytest.mark.parametrize("method, rkllm, check", MEMORY_EVICTIONS)
def test_memory_eviction_keeps_a_busy_model_and_stops_an_idle_one(env, stops, monkeypatch, method, rkllm, check):
    _loaded(env, "busy-old", *_domains(rkllm), 30)  # the oldest: the first candidate
    _loaded(env, "idle-new", *_domains(rkllm, second=True), 1)
    assert env.manager.begin_request("busy-old")

    _evict(env, monkeypatch, method, rkllm, check)

    assert stops == [("idle-new", "memory")]
    assert set(env.manager.workers) == {"busy-old"}


@pytest.mark.parametrize("method, rkllm, check", MEMORY_EVICTIONS)
def test_memory_eviction_with_only_busy_models_unloads_nothing(env, stops, monkeypatch, method, rkllm, check):
    _loaded(env, "a", *_domains(rkllm), 30)
    assert env.manager.begin_request("a")

    _evict(env, monkeypatch, method, rkllm, check)  # returns: the load goes on as before

    assert stops == []
    assert set(env.manager.workers) == {"a"}


@pytest.mark.parametrize("method, rkllm, check", MEMORY_EVICTIONS)
def test_memory_eviction_skips_a_model_that_became_busy_after_the_snapshot(env, stops, monkeypatch, method, rkllm, check):
    _loaded(env, "a", *_domains(rkllm), 30)
    real = env.manager._stop_if_idle

    def busy_first(*args, **kwargs):
        assert env.manager.begin_request("a")  # a request starts between the snapshot and the stop
        return real(*args, **kwargs)

    monkeypatch.setattr(env.manager, "_stop_if_idle", busy_first)

    _evict(env, monkeypatch, method, rkllm, check)

    assert stops == []
    assert set(env.manager.workers) == {"a"}


# --- the unload API waits for running requests -----------------------------------------

def test_unload_when_idle_waits_for_the_running_request_then_stops_once(env, stops):
    _loaded(env, "a", 1, 5)
    assert env.manager.begin_request("a")

    thread, outcome = _in_thread(lambda: env.manager.unload_when_idle("a", reason="api", timeout=30))
    thread.join(0.3)
    assert thread.is_alive(), f"the unload did not wait for the running request: {outcome}"
    assert stops == []

    env.manager.end_request("a")
    thread.join(5)

    assert not thread.is_alive(), "the unload did not wake up when the request ended"
    assert "error" not in outcome, outcome
    assert stops == [("a", "api")]
    assert env.manager.workers == {}


def test_unload_when_idle_waits_again_for_a_request_that_started_in_between(env, stops, monkeypatch):
    _loaded(env, "a", 1, 5)
    real = env.manager._stop_if_idle
    calls = []

    def request_starts_first(*args, **kwargs):
        if not calls:  # the model is idle when the wait ends, then a request marks it busy
            assert env.manager.begin_request("a")
        calls.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(env.manager, "_stop_if_idle", request_starts_first)

    thread, outcome = _in_thread(lambda: env.manager.unload_when_idle("a", reason="api", timeout=30))
    thread.join(0.3)
    assert thread.is_alive(), f"the unload stopped a model whose request started in between: {outcome}"
    assert stops == []

    env.manager.end_request("a")
    thread.join(5)

    assert not thread.is_alive()
    assert stops == [("a", "api")]


def test_unload_when_idle_stops_a_busy_model_after_the_timeout_and_warns(env, stops, caplog):
    caplog.set_level(logging.WARNING, logger="rkllama.worker")
    _loaded(env, "a", 1, 5)
    assert env.manager.begin_request("a")

    thread, outcome = _in_thread(lambda: env.manager.unload_when_idle("a", reason="api", timeout=0.3))
    thread.join(5)

    assert not thread.is_alive(), "the unload waited longer than its timeout"
    assert "error" not in outcome, outcome
    assert stops == [("a", "api")]
    assert env.manager.workers == {}
    warnings = [r.getMessage() for r in caplog.records if r.name == "rkllama.worker" and r.levelno == logging.WARNING]
    assert any("still has running requests" in line for line in warnings), warnings


def test_unload_when_idle_defaults_to_the_worker_response_timeout(env, stops, monkeypatch):
    _loaded(env, "a", 1, 5)
    assert env.manager.begin_request("a")
    monkeypatch.setattr(env.manager, "_domain_wait_timeout", lambda: 0.2)

    thread, outcome = _in_thread(lambda: env.manager.unload_when_idle("a", reason="api"))
    thread.join(5)

    assert not thread.is_alive() and "error" not in outcome, outcome
    assert stops == [("a", "api")]


def test_unload_when_idle_of_a_model_that_is_not_loaded_does_nothing(env, stops):
    env.manager.unload_when_idle("gone", reason="api", timeout=0.2)
    assert stops == []


def test_unload_when_idle_ends_when_the_model_is_unloaded_meanwhile(env, stops):
    _loaded(env, "a", 1, 5)
    assert env.manager.begin_request("a")

    thread, outcome = _in_thread(lambda: env.manager.unload_when_idle("a", reason="api", timeout=30))
    thread.join(0.3)
    assert thread.is_alive()

    env.manager.stop_worker("a", reason="memory")  # e.g. the dead-worker path or another forced stop
    thread.join(5)

    assert not thread.is_alive() and "error" not in outcome, outcome
    assert stops == [("a", "memory")]


def test_unload_when_idle_does_not_block_a_load_lock_user_while_waiting(env, stops):
    """The wait must not hold the load lock: loads of other models would stall behind it."""
    _loaded(env, "a", 1, 5)
    assert env.manager.begin_request("a")
    thread, _ = _in_thread(lambda: env.manager.unload_when_idle("a", reason="api", timeout=30))
    thread.join(0.3)
    assert thread.is_alive()

    got_lock = []

    def probe():
        acquired = env.manager._load_lock.acquire(timeout=2)
        got_lock.append(acquired)
        if acquired:
            env.manager._load_lock.release()

    prober, _ = _in_thread(probe)
    prober.join(5)

    assert got_lock == [True], "the waiting unload holds the load lock"
    env.manager.end_request("a")
    thread.join(5)
    assert not thread.is_alive()


# --- stop_all: the API waits, shutdown does not ---------------------------------------------

def test_stop_all_for_the_api_waits_for_running_requests(env, stops):
    _loaded(env, "a", 1, 5)
    _loaded(env, "b", 2, 5)
    assert env.manager.begin_request("a")

    thread, outcome = _in_thread(lambda: env.manager.stop_all(reason="api"))
    thread.join(0.3)
    assert thread.is_alive(), f"stop_all(api) did not wait for the busy model: {outcome}"

    env.manager.end_request("a")
    thread.join(5)

    assert not thread.is_alive() and "error" not in outcome, outcome
    assert sorted(stops) == [("a", "api"), ("b", "api")]
    assert env.manager.workers == {}


@pytest.mark.parametrize("call", [
    lambda manager: manager.stop_all(),
    lambda manager: manager.stop_all(reason="shutdown"),
], ids=["default", "shutdown"])
def test_stop_all_for_a_shutdown_stops_a_busy_model_at_once(env, stops, call):
    _loaded(env, "a", 1, 5)
    assert env.manager.begin_request("a")

    thread, outcome = _in_thread(lambda: call(env.manager))
    thread.join(5)

    assert not thread.is_alive() and "error" not in outcome, outcome
    assert stops == [("a", "shutdown")]


# --- issue #87: _stop_if_idle with a timeout (the kill after a prefill drop) -------------------

@pytest.fixture
def timed_stops(env, monkeypatch):
    """The unloads that reached the process part: (model name, reason, timeout)."""
    recorded = []
    monkeypatch.setattr(env.manager, "_shut_down_worker",
                        lambda model_name, worker, timeout, reason: recorded.append((model_name, reason, timeout)))
    return recorded


def test_stop_if_idle_passes_a_timeout_of_0_through(env, timed_stops):
    _loaded(env, "a", 1, 5)
    worker = env.manager.workers["a"]

    assert env.manager._stop_if_idle("a", reason="prefill drop", expected=worker, timeout=0)

    assert timed_stops == [("a", "prefill drop", 0)]
    assert env.manager.workers == {}


def test_stop_if_idle_without_a_timeout_keeps_the_default_graceful_wait(env, timed_stops):
    _loaded(env, "a", 1, 5)

    assert env.manager._stop_if_idle("a", reason="idle")

    assert timed_stops == [("a", "idle", 30)]


def test_stop_if_idle_with_a_timeout_of_0_keeps_a_busy_model(env, timed_stops):
    _loaded(env, "a", 1, 5)
    worker = env.manager.workers["a"]
    assert env.manager.begin_request("a")   # another request is running or queued

    assert not env.manager._stop_if_idle("a", reason="prefill drop", expected=worker, timeout=0)

    assert timed_stops == []
    assert env.manager.workers["a"] is worker


def test_stop_if_idle_with_a_timeout_of_0_keeps_a_worker_that_replaced_the_expected_one(env, timed_stops):
    _loaded(env, "a", 1, 5)
    expected = env.manager.workers["a"]
    _loaded(env, "a", 2, 0)                 # a new load of the same model meanwhile
    replacement = env.manager.workers["a"]

    assert not env.manager._stop_if_idle("a", reason="prefill drop", expected=expected, timeout=0)

    assert timed_stops == []
    assert env.manager.workers["a"] is replacement


class _FakeProcess:
    """A worker process that only exits when it is killed; records the timeouts it was joined with."""

    def __init__(self):
        self.alive = True
        self.joins = []
        self.kills = 0

    def is_alive(self):
        return self.alive

    def join(self, timeout=None):
        self.joins.append(timeout)

    def kill(self):
        self.kills += 1
        self.alive = False


def _loaded_rkllm_with_process(env, monkeypatch):
    monkeypatch.setattr(env.worker_mod, "is_rkllm_model", lambda name: True)
    monkeypatch.setattr(env.worker_mod, "is_gguf_model", lambda name: False)
    _loaded(env, "a", 1, 5)
    worker = env.manager.workers["a"]
    worker.process = _FakeProcess()
    return worker


def _worker_logs(caplog, level):
    return [r.getMessage() for r in caplog.records if r.name == "rkllama.worker" and r.levelno == level]


def test_a_stop_with_a_timeout_of_0_kills_at_once_and_logs_the_kill_at_info(env, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="rkllama.worker")
    worker = _loaded_rkllm_with_process(env, monkeypatch)

    assert env.manager._stop_if_idle("a", reason="prefill drop", expected=worker, timeout=0)

    assert worker.process.kills == 1
    assert worker.process.joins == [0, 5], "no graceful wait, then at most 5 s for the killed process"
    assert env.manager.workers == {}
    infos = _worker_logs(caplog, logging.INFO)
    assert "Unloading model a (reason: prefill drop)" in infos
    assert any("Killing worker a without waiting (reason: prefill drop)" in line for line in infos), infos
    assert not any("did not exit" in line for line in _worker_logs(caplog, logging.WARNING))


def test_a_stop_with_the_default_timeout_still_warns_about_a_worker_that_did_not_exit(env, monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="rkllama.worker")
    worker = _loaded_rkllm_with_process(env, monkeypatch)

    assert env.manager._stop_if_idle("a", reason="idle")

    assert worker.process.joins == [30, 5]
    assert any("did not exit within 30s" in line for line in _worker_logs(caplog, logging.WARNING))
    assert not any("Killing worker" in line for line in _worker_logs(caplog, logging.INFO))


# --- RKNN tasks mark their model busy ------------------------------------------------------------

class _AnsweringQueue:
    """Task queue of a fake RKNN worker: answers the task on its pipe the moment it is queued,
    and notes whether the model was busy then."""

    def __init__(self, manager, model_name, answer):
        self.manager = manager
        self.model_name = model_name
        self.answer = answer
        self.busy_when_queued = []
        self.kept_ends = []  # the worker's end of each pipe: dropped, it would read as a closed pipe

    def put(self, item):
        child_conn = item[0]
        self.kept_ends.append(child_conn)
        self.busy_when_queued.append(self.manager.is_busy(self.model_name))
        if self.answer is _CLOSE_WITHOUT_ANSWER:
            child_conn.close()  # a worker that died: the parent reads EOF
        elif self.answer is not _NO_ANSWER:
            child_conn.send(self.answer)

    def close(self):
        pass


_NO_ANSWER = object()
_CLOSE_WITHOUT_ANSWER = object()

RKNN_CALLS = [
    pytest.param(lambda m: m.generate_speech("tts", "dir", "hello", "voice", "wav", "audio", None), id="speech"),
    pytest.param(lambda m: m.generate_transcription("tts", "dir", b"audio", "en", "text"), id="transcription"),
    pytest.param(lambda m: m.generate_translation("tts", "dir", b"audio", "en", "text"), id="translation"),
]


def _rknn_worker(env, answer):
    _loaded(env, "tts", 0, 1)
    queue = _AnsweringQueue(env.manager, "tts", answer)
    env.manager.workers["tts"].task_queue = queue
    return queue


@pytest.mark.parametrize("call", RKNN_CALLS)
def test_rknn_task_marks_the_model_busy_until_the_answer_is_read(env, call):
    queue = _rknn_worker(env, b"result")

    assert call(env.manager) == b"result"

    assert queue.busy_when_queued == [True]
    assert not env.manager.is_busy("tts")


@pytest.mark.parametrize("call", RKNN_CALLS)
def test_rknn_task_releases_the_model_when_the_worker_reports_an_error(env, call):
    queue = _rknn_worker(env, env.worker_mod.WORKER_TASK_ERROR)

    with pytest.raises(RuntimeError, match="failed the .* task"):    # a typed error, not None (issue #25)
        call(env.manager)

    assert queue.busy_when_queued == [True]
    assert not env.manager.is_busy("tts")


@pytest.mark.parametrize("call", RKNN_CALLS)
def test_rknn_task_releases_the_model_on_a_response_timeout(env, call, monkeypatch):
    queue = _rknn_worker(env, _NO_ANSWER)
    real_get = env.worker_mod.rkllama.config.get

    def get(section, key, *args, **kwargs):
        if (section, key) == ("model", "max_seconds_waiting_worker_response"):
            return "0"
        return real_get(section, key, *args, **kwargs)

    monkeypatch.setattr(env.worker_mod.rkllama.config, "get", get)

    with pytest.raises(TimeoutError):    # a typed error, not None (issue #25)
        call(env.manager)

    assert queue.busy_when_queued == [True]
    assert not env.manager.is_busy("tts")


@pytest.mark.parametrize("call", RKNN_CALLS)
def test_rknn_task_releases_the_model_when_reading_the_answer_raises(env, call):
    queue = _rknn_worker(env, _CLOSE_WITHOUT_ANSWER)

    with pytest.raises(RuntimeError, match="failed the .* task") as info:    # issue #25
        call(env.manager)
    assert isinstance(info.value.__cause__, EOFError)

    assert queue.busy_when_queued == [True]
    assert not env.manager.is_busy("tts")


@pytest.mark.parametrize("call", RKNN_CALLS)
def test_a_busy_rknn_task_keeps_the_model_from_the_idle_expiry(env, stops, call):
    """The point of the busy mark: the expiry cannot unload the model under the task."""
    class ExpiringQueue(_AnsweringQueue):
        def put(self, item):
            _expire(env, "tts")
            env.manager.unload_expired_models()  # runs while the task is queued, the model is busy
            super().put(item)

    _loaded(env, "tts", 0, 1)
    env.manager.workers["tts"].task_queue = ExpiringQueue(env.manager, "tts", b"result")

    assert call(env.manager) == b"result"

    assert stops == []


# --- stop_all("api"): one shared deadline for all models -------------------------------------

def test_stop_all_for_the_api_shares_one_deadline_between_the_models(env, monkeypatch):
    """Each model gets what is left of max_seconds_waiting_worker_response, so /unload_models
    answers within that limit however many busy models there are. A fake clock: each wait
    uses 0.4 s of a 0.5 s budget."""
    _loaded(env, "a", 1, 5)
    _loaded(env, "b", 2, 5)
    clock = [100.0]
    budgets = []

    def unload_when_idle(model_name, reason="api", timeout=None):
        budgets.append((model_name, reason, round(timeout, 6)))
        clock[0] += 0.4

    monkeypatch.setattr(env.worker_mod, "time", types.SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(env.manager, "_domain_wait_timeout", lambda: 0.5)
    monkeypatch.setattr(env.manager, "unload_when_idle", unload_when_idle)

    env.manager.stop_all(reason="api")

    assert budgets == [("a", "api", 0.5), ("b", "api", 0.1)]


# --- routes: every API unload goes through unload_when_idle ----------------------------------

from test_gguf_proxy_busy import FakeManager, FakeRequest, _load_server


class _UnloadSpyManager(FakeManager):
    """Stand-in for the server's WorkerManager: every model is loaded; unloads are recorded,
    and an immediate stop_worker from a route fails the test."""

    def __init__(self):
        super().__init__()
        self.unloads = []
        self.stop_all_reasons = []

    def exists_model_loaded(self, model_name):
        return True

    def unload_when_idle(self, model_name, reason="api", timeout=None):
        self.unloads.append((model_name, reason))

    def stop_all(self, reason="shutdown"):
        self.stop_all_reasons.append(reason)

    def stop_worker(self, *args, **kwargs):
        raise AssertionError(f"a route stopped a model without waiting: stop_worker{args}")


@pytest.fixture
def route_server(monkeypatch, tmp_path):
    manager = _UnloadSpyManager()
    server = _load_server(monkeypatch, tmp_path, manager)
    import rkllama.config
    models = tmp_path / "models"
    (models / "m").mkdir(parents=True)
    monkeypatch.setattr(rkllama.config, "get_path", lambda key: str(models) if key == "models" else str(tmp_path / key))
    return types.SimpleNamespace(server=server, manager=manager, models=models)


@pytest.mark.parametrize("route, path, body", [
    ("unload_model_route", "/unload_model", {"model_name": "m"}),
    ("rm_model", "/rm", {"model": "m"}),
    ("delete_model_ollama", "/api/delete", {"model": "m"}),
], ids=["unload_model", "rm", "api-delete"])
def test_unload_routes_wait_for_running_requests(route_server, monkeypatch, route, path, body):
    monkeypatch.setattr(route_server.server, "request", FakeRequest(path, body))

    _, status = getattr(route_server.server, route)()

    assert status == 200
    assert route_server.manager.unloads == [("m", "api")]


def test_unload_models_route_unloads_for_the_api(route_server, monkeypatch):
    monkeypatch.setattr(route_server.server, "request", FakeRequest("/unload_models", {}))

    _, status = route_server.server.unload_models_route()

    assert status == 200
    assert route_server.manager.stop_all_reasons == ["api"]


def test_gguf_empty_prompt_unload_waits_for_running_requests(route_server, monkeypatch):
    monkeypatch.setattr(route_server.server, "ollama_empty_answer", lambda *args: {})
    _, status = route_server.server.forward_request_to_llama_cpp_worker(
        FakeRequest("/api/generate", {"model": "m", "prompt": "", "keep_alive": 0}))

    assert status == 200
    assert route_server.manager.unloads == [("m", "api")]
    assert route_server.manager.begin_calls == 0, "the unload request marked itself busy first"
