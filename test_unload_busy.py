import logging
import threading
import types
from datetime import datetime, timedelta

import pytest

from test_model_loading import env, _loaded, _use_fake_workers


@pytest.fixture
def stops(env, monkeypatch):
    recorded = []
    monkeypatch.setattr(env.manager, "_shut_down_worker",
                        lambda model_name, worker, timeout, reason: recorded.append((model_name, reason)))
    return recorded


def _in_thread(call):
    """The thread is a daemon, so a call that hangs on a lock does not block the end of pytest."""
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
    """A request starts and ends between the snapshot and the stop: the model is idle again, but no
    longer expired."""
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


MEMORY_EVICTIONS = [
    pytest.param("unload_oldest_models_from_memory", True, "is_memory_available_for_model", id="oldest"),
    pytest.param("unload_oldest_rknn_models_from_memory", False, "is_memory_available_for_rknn_model", id="oldest-rknn"),
    pytest.param("unload_all_rknn_models_from_memory", False, None, id="all-rknn"),
]


def _domains(rkllm, second=False):
    """The domain decides the type of a fake worker: a worker on domain 0 counts as an RKNN model."""
    return ((2 if second else 1),) if rkllm else (0,)


def _evict(env, monkeypatch, method, rkllm, check):
    monkeypatch.setattr(env.worker_mod.time, "sleep", lambda seconds: None)  # 1 s per unloaded model
    if check is not None:
        monkeypatch.setattr(env.manager, check, lambda size: False)  # tries each model
    getattr(env.manager, method)(*(() if check is None else (1,)))


@pytest.mark.parametrize("method, rkllm, check", MEMORY_EVICTIONS)
def test_memory_eviction_keeps_a_busy_model_and_stops_an_idle_one(env, stops, monkeypatch, method, rkllm, check):
    _loaded(env, "busy-old", *_domains(rkllm), 30)  # the oldest: only its busy mark protects it
    _loaded(env, "idle-new", *_domains(rkllm, second=True), 1)
    assert env.manager.begin_request("busy-old")

    _evict(env, monkeypatch, method, rkllm, check)

    assert stops == [("idle-new", "memory")]
    assert set(env.manager.workers) == {"busy-old"}


@pytest.mark.parametrize("method, rkllm, check", MEMORY_EVICTIONS)
def test_memory_eviction_with_only_busy_models_unloads_nothing(env, stops, monkeypatch, method, rkllm, check):
    _loaded(env, "a", *_domains(rkllm), 30)
    assert env.manager.begin_request("a")

    _evict(env, monkeypatch, method, rkllm, check)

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
        if not calls:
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

    env.manager.stop_worker("a", reason="memory")
    thread.join(5)

    assert not thread.is_alive() and "error" not in outcome, outcome
    assert stops == [("a", "memory")]


def test_unload_when_idle_does_not_block_a_load_lock_user_while_waiting(env, stops):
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


@pytest.fixture
def slow_load(env, stops, monkeypatch):
    """A load of model "a" that stops at two gates: in the loader before add_worker, and during the start
    of the process. Set result to False for a load that fails."""
    load = types.SimpleNamespace(**{name: threading.Event() for name in
                                    ("in_loader", "leave_loader", "in_process", "leave_process")}, result=True)
    _use_fake_workers(env, monkeypatch, [])

    def create_worker_process(self, *args, **kwargs):
        load.in_process.set()
        assert load.leave_process.wait(10)
        return load.result

    def loader(model_name, options):
        load.in_loader.set()
        assert load.leave_loader.wait(10)
        return None if env.manager.add_worker(model_name, "a.rkllm", "dir") else "load failed"

    monkeypatch.setattr(env.worker_mod.Worker, "create_worker_process", create_worker_process)
    env.manager.set_model_loader(loader)
    yield load
    load.leave_loader.set()
    load.leave_process.set()


def _assert_waits(thread, outcome, what):
    thread.join(0.2)
    assert thread.is_alive(), f"the unload did not wait for {what}: {outcome}"


@pytest.mark.parametrize("unload", [
    lambda manager: manager.unload_when_idle("a", timeout=30),
    lambda manager: manager.stop_all(reason="api"),
], ids=["one-model", "all-models"])
def test_an_unload_during_a_load_waits_for_the_load_and_its_request(env, stops, slow_load, unload):
    request, answer = _in_thread(lambda: env.manager.load_and_begin_request("a"))
    assert slow_load.in_loader.wait(5)
    thread, outcome = _in_thread(lambda: unload(env.manager))

    _assert_waits(thread, outcome, "a load that did not reach add_worker yet")
    slow_load.leave_loader.set()
    assert slow_load.in_process.wait(5)
    _assert_waits(thread, outcome, "the start of the process")
    slow_load.leave_process.set()
    request.join(5)
    assert answer == {"result": None}
    _assert_waits(thread, outcome, "the request that caused the load")
    assert stops == []

    env.manager.end_request("a")
    thread.join(5)

    assert not thread.is_alive() and "error" not in outcome, outcome
    assert stops == [("a", "api")]
    assert env.manager.workers == {}


@pytest.mark.parametrize("loads", [True, False], ids=["load-succeeds", "load-fails"])
def test_an_unload_waits_for_a_load_without_a_request(env, stops, slow_load, caplog, loads):
    caplog.set_level(logging.WARNING, logger="rkllama.worker")
    slow_load.result = loads
    load, _ = _in_thread(lambda: env.manager.add_worker("a", "a.rkllm", "dir"))
    assert slow_load.in_process.wait(5)
    thread, outcome = _in_thread(lambda: env.manager.unload_when_idle("a", timeout=30))
    _assert_waits(thread, outcome, "the load")

    slow_load.leave_process.set()
    load.join(5)
    thread.join(5)

    assert not thread.is_alive() and "error" not in outcome, outcome
    assert stops == ([("a", "api")] if loads else [])
    assert env.manager.workers == {}
    assert "still loads" not in caplog.text, "the unload did not wait up to its limit"


def test_an_unload_waits_for_the_second_load_when_the_first_one_fails(env, stops, slow_load):
    slow_load.result = False
    first, first_outcome = _in_thread(lambda: env.manager.add_worker("a", "a.rkllm", "dir"))
    assert slow_load.in_process.wait(5)
    second, answer = _in_thread(lambda: env.manager.load_and_begin_request("a"))
    assert slow_load.in_loader.wait(5)
    thread, outcome = _in_thread(lambda: env.manager.unload_when_idle("a", timeout=30))

    slow_load.leave_process.set()
    first.join(5)
    assert first_outcome == {"result": False}
    _assert_waits(thread, outcome, "the second load")

    slow_load.result = True
    slow_load.leave_loader.set()
    second.join(5)
    assert answer == {"result": None}
    env.manager.end_request("a")
    thread.join(5)

    assert not thread.is_alive() and "error" not in outcome, outcome
    assert stops == [("a", "api")]


def test_an_unload_ends_when_the_load_of_a_request_fails(env, stops, slow_load):
    slow_load.result = False
    request, answer = _in_thread(lambda: env.manager.load_and_begin_request("a"))
    assert slow_load.in_loader.wait(5)
    thread, outcome = _in_thread(lambda: env.manager.unload_when_idle("a", timeout=30))
    _assert_waits(thread, outcome, "the load")

    slow_load.leave_loader.set()
    slow_load.leave_process.set()
    request.join(5)
    thread.join(5)

    assert answer == {"result": "load failed"}
    assert not thread.is_alive() and "error" not in outcome, outcome
    assert stops == []


def test_an_unload_past_its_limit_warns_and_stops_the_model_after_the_load(env, stops, slow_load, monkeypatch):
    warned = threading.Event()
    warnings = []

    def warning(message, *args):
        warnings.append(message % args)
        warned.set()

    monkeypatch.setattr(env.worker_mod.logger, "warning", warning)
    monkeypatch.setattr(env.manager, "_domain_wait_timeout", lambda: 0.2)
    load, _ = _in_thread(lambda: env.manager.add_worker("a", "a.rkllm", "dir"))
    assert slow_load.in_process.wait(5)

    thread, outcome = _in_thread(lambda: env.manager.unload_when_idle("a"))
    assert warned.wait(5), "the unload waited longer than its limit"
    assert warnings == ["Model a still loads after 0.2 seconds, the limit of the wait (unload reason: api). "
                        "An 'Unloading model' line follows only if it is stopped."]
    _assert_waits(thread, outcome, "the end of the load")
    assert stops == []

    slow_load.leave_process.set()
    load.join(5)
    thread.join(5)

    assert not thread.is_alive() and "error" not in outcome, outcome
    assert stops == [("a", "api")]
    assert env.manager.workers == {}


@pytest.fixture
def timed_stops(env, monkeypatch):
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
    assert env.manager.begin_request("a")

    assert not env.manager._stop_if_idle("a", reason="prefill drop", expected=worker, timeout=0)

    assert timed_stops == []
    assert env.manager.workers["a"] is worker


def test_stop_if_idle_with_a_timeout_of_0_keeps_a_worker_that_replaced_the_expected_one(env, timed_stops):
    _loaded(env, "a", 1, 5)
    expected = env.manager.workers["a"]
    _loaded(env, "a", 2, 0)
    replacement = env.manager.workers["a"]

    assert not env.manager._stop_if_idle("a", reason="prefill drop", expected=expected, timeout=0)

    assert timed_stops == []
    assert env.manager.workers["a"] is replacement


class _FakeProcess:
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


def _loaded_rkllm_with_process(env):
    _loaded(env, "a", 1, 5)
    worker = env.manager.workers["a"]
    worker.process = _FakeProcess()
    return worker


def _worker_logs(caplog, level):
    return [r.getMessage() for r in caplog.records if r.name == "rkllama.worker" and r.levelno == level]


def test_a_stop_with_a_timeout_of_0_kills_at_once_and_logs_the_kill_at_info(env, caplog):
    caplog.set_level(logging.INFO, logger="rkllama.worker")
    worker = _loaded_rkllm_with_process(env)

    assert env.manager._stop_if_idle("a", reason="prefill drop", expected=worker, timeout=0)

    assert worker.process.kills == 1
    assert worker.process.joins == [0, 5], "no graceful wait, then at most 5 s for the killed process"
    assert env.manager.workers == {}
    infos = _worker_logs(caplog, logging.INFO)
    assert "Unloading model a (reason: prefill drop)" in infos
    assert any("Killing worker a without waiting (reason: prefill drop)" in line for line in infos), infos
    assert not any("did not exit" in line for line in _worker_logs(caplog, logging.WARNING))


def test_a_stop_with_the_default_timeout_still_warns_about_a_worker_that_did_not_exit(env, caplog):
    caplog.set_level(logging.INFO, logger="rkllama.worker")
    worker = _loaded_rkllm_with_process(env)

    assert env.manager._stop_if_idle("a", reason="idle")

    assert worker.process.joins == [30, 5]
    assert any("did not exit within 30s" in line for line in _worker_logs(caplog, logging.WARNING))
    assert not any("Killing worker" in line for line in _worker_logs(caplog, logging.INFO))


class _AnsweringQueue:
    """No worker process runs in these tests, so put() answers the task."""

    def __init__(self, manager, model_name, answer):
        self.manager = manager
        self.model_name = model_name
        self.answer = answer
        self.busy_when_queued = []
        self.kept_ends = []  # keeps the worker ends open: garbage collection closes a pipe

    def put(self, item):
        child_conn = item[0]
        self.kept_ends.append(child_conn)
        self.busy_when_queued.append(self.manager.is_busy(self.model_name))
        if self.answer is _CLOSE_WITHOUT_ANSWER:
            child_conn.close()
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

    with pytest.raises(RuntimeError, match="failed the .* task"):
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

    with pytest.raises(TimeoutError):
        call(env.manager)

    assert queue.busy_when_queued == [True]
    assert not env.manager.is_busy("tts")


@pytest.mark.parametrize("call", RKNN_CALLS)
def test_rknn_task_releases_the_model_when_reading_the_answer_raises(env, call):
    queue = _rknn_worker(env, _CLOSE_WITHOUT_ANSWER)

    with pytest.raises(RuntimeError, match="failed the .* task") as info:
        call(env.manager)
    assert isinstance(info.value.__cause__, EOFError)

    assert queue.busy_when_queued == [True]
    assert not env.manager.is_busy("tts")


@pytest.mark.parametrize("call", RKNN_CALLS)
def test_a_busy_rknn_task_keeps_the_model_from_the_idle_expiry(env, stops, call):
    class ExpiringQueue(_AnsweringQueue):
        def put(self, item):
            _expire(env, "tts")
            env.manager.unload_expired_models()
            super().put(item)

    _loaded(env, "tts", 0, 1)
    env.manager.workers["tts"].task_queue = ExpiringQueue(env.manager, "tts", b"result")

    assert call(env.manager) == b"result"

    assert stops == []


def test_stop_all_for_the_api_shares_one_deadline_between_the_models(env, monkeypatch):
    """Each wait uses 0.4 s of the 0.5 s limit on a fake clock, so the second model gets 0.1 s."""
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


from test_gguf_proxy_busy import FakeManager, FakeRequest, _load_server


class _UnloadSpyManager(FakeManager):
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


def test_a_delete_during_a_load_removes_the_directory_after_the_unload(env, slow_load, monkeypatch, tmp_path):
    server = _load_server(monkeypatch, tmp_path, env.manager)
    model_dir = tmp_path / "a"   # get_path("models") is tmp_path here
    model_dir.mkdir()
    dir_at_stop = []
    monkeypatch.setattr(env.manager, "_shut_down_worker", lambda *args: dir_at_stop.append(model_dir.exists()))
    load, _ = _in_thread(lambda: env.manager.add_worker("a", "a.rkllm", "dir"))
    assert slow_load.in_process.wait(5)

    thread, outcome = _in_thread(lambda: server._delete_model("a"))
    _assert_waits(thread, outcome, "the load")
    assert model_dir.exists()
    slow_load.leave_process.set()
    load.join(5)
    thread.join(5)

    assert outcome["result"][1] == 200
    assert dir_at_stop == [True]
    assert not model_dir.exists() and env.manager.workers == {}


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
