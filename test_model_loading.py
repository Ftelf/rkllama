import atexit
import gc
import signal
import threading
import time
import types
from datetime import datetime, timedelta

import pytest

from test_worker_pipe_guard import _install_fakes, _load_worker_module

GB = 1_000_000_000


def _fresh_worker_module():
    FakeRKLLM = _install_fakes()
    return FakeRKLLM, _load_worker_module()


@pytest.fixture
def env(monkeypatch):
    """A WorkerManager from the real __init__, without the kill of orphans and the monitor thread. Its
    atexit handler is removed at the end, because it kills all child processes of pytest."""
    FakeRKLLM, worker_mod = _fresh_worker_module()
    saved = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}
    monkeypatch.setattr(worker_mod, "_kill_orphaned_workers", lambda: None)
    start_models_monitor = worker_mod.WorkerManager.start_models_monitor
    monitor_starts = []
    monkeypatch.setattr(worker_mod.WorkerManager, "start_models_monitor",
                        lambda self, interval=60: monitor_starts.append(self))
    manager = worker_mod.WorkerManager()
    yield types.SimpleNamespace(FakeRKLLM=FakeRKLLM, worker_mod=worker_mod, manager=manager,
                                start_models_monitor=start_models_monitor, monitor_starts=monitor_starts)
    atexit.unregister(manager.stop_all)
    for sig, handler in saved.items():
        signal.signal(sig, handler)


def _use_fake_workers(env, monkeypatch, created, load_seconds=0.0, outcomes=None, size=0, ram_ok=True):
    outcomes = list(outcomes or [])

    class FakeWorker:
        def __init__(self, model_name, base_domain_id, loaded_by=None):
            self.worker_model_info = types.SimpleNamespace(
                model=model_name, size=size, base_domain_id=[base_domain_id], last_call=datetime.now())

        def create_worker_process(self, *args, **kwargs):
            created.append(self)
            time.sleep(load_seconds)
            outcome = outcomes.pop(0) if outcomes else True
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome

    monkeypatch.setattr(env.worker_mod, "Worker", FakeWorker)
    monkeypatch.setattr(env.worker_mod, "is_rkllm_model", lambda name: True)
    monkeypatch.setattr(env.worker_mod, "is_gguf_model", lambda name: False)
    if ram_ok:
        monkeypatch.setattr(env.manager, "is_memory_available_for_model", lambda size: True)


def _run_concurrently(*calls, timeout=5):
    start = threading.Barrier(len(calls))
    results = [None] * len(calls)

    def runner(i, call):
        start.wait()
        results[i] = call()

    # daemon: a call that hangs on a lock does not block the end of pytest
    threads = [threading.Thread(target=runner, args=(i, c), daemon=True) for i, c in enumerate(calls)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=timeout)
    assert not any(t.is_alive() for t in threads), "a concurrent call never returned (deadlock?)"
    return results


def test_concurrent_loads_create_one_worker(env, monkeypatch):
    """A second worker of the same model replaces the first in `workers`. The first then keeps its NPU
    memory, and the server can no longer unload it."""
    created = []
    _use_fake_workers(env, monkeypatch, created, load_seconds=0.3)  # both calls overlap the load

    results = _run_concurrently(
        lambda: env.manager.add_worker("qwen", "model.rkllm", "dir"),
        lambda: env.manager.add_worker("qwen", "model.rkllm", "dir"),
    )

    assert len(created) == 1, f"model loaded {len(created)} times for 2 simultaneous requests"
    assert results == [True, True], results
    assert env.manager.workers["qwen"] is created[0]


def test_concurrent_loads_of_different_models_both_load_on_distinct_domains(env, monkeypatch):
    created = []
    _use_fake_workers(env, monkeypatch, created, load_seconds=0.2)

    results = _run_concurrently(
        lambda: env.manager.add_worker("qwen-2b", "a.rkllm", "dir-a"),
        lambda: env.manager.add_worker("qwen-4b", "b.rkllm", "dir-b"),
    )

    assert results == [True, True], results
    assert set(env.manager.workers) == {"qwen-2b", "qwen-4b"}
    domains = [w.worker_model_info.base_domain_id[0] for w in env.manager.workers.values()]
    assert len(set(domains)) == 2, f"both models were given NPU domain {domains[0]}"


def test_failed_load_registers_nothing_and_next_load_proceeds(env, monkeypatch):
    created = []
    _use_fake_workers(env, monkeypatch, created,
                      outcomes=[False, RuntimeError("load crashed"), True])

    assert env.manager.add_worker("qwen", "model.rkllm", "dir") is False
    assert "qwen" not in env.manager.workers, "a failed load was registered"

    with pytest.raises(RuntimeError, match="load crashed"):
        env.manager.add_worker("qwen", "model.rkllm", "dir")
    assert "qwen" not in env.manager.workers, "a crashed load was registered"

    # In another thread: the re-entrant _load_lock lets this thread in even if the error left it held
    (result,) = _run_concurrently(lambda: env.manager.add_worker("qwen", "model.rkllm", "dir"))
    assert result is True
    assert env.manager.workers["qwen"] is created[2]


def test_memory_check_does_not_count_free_ram_twice(monkeypatch):
    """`available` of psutil already contains the free memory. The sum of both is 6.5 GB here, and a
    load of 5.4 GB seems to fit."""
    _, worker_mod = _fresh_worker_module()
    fake_vm = types.SimpleNamespace(available=4 * GB, free=int(2.5 * GB))
    monkeypatch.setattr(worker_mod.psutil, "virtual_memory", lambda: fake_vm)
    manager = worker_mod.WorkerManager.__new__(worker_mod.WorkerManager)  # the check does not use self

    model_size = int(4.5 * GB)  # needs 4.5 * 1.2 = 5.4 GB
    assert not manager.is_memory_available_for_model(model_size), "5.4 GB needed, only 4.0 GB available"
    assert manager.is_memory_available_for_model(3 * GB), "3.6 GB needed, 4.0 GB available"


def test_add_worker_evicts_least_recently_used_model_until_ram_fits(env, monkeypatch):
    # The new model needs 3.5 * 1.2 = 4.2 GB. 3 GB are available, and the oldest model gives back 2 GB,
    # so one eviction is enough
    fake_vm = types.SimpleNamespace(available=3 * GB, free=2 * GB)
    monkeypatch.setattr(env.worker_mod.psutil, "virtual_memory", lambda: fake_vm)
    monkeypatch.setattr(env.worker_mod.time, "sleep", lambda seconds: None)  # 1 s per unloaded model

    now = datetime.now()
    for name, minutes_ago, size, domain in [("newest", 1, 1 * GB, 7), ("oldest", 30, 2 * GB, 9), ("middle", 10, 1 * GB, 8)]:
        env.manager.workers[name] = types.SimpleNamespace(worker_model_info=types.SimpleNamespace(
            model=name, size=size, base_domain_id=[domain], last_call=now - timedelta(minutes=minutes_ago)))

    evicted = []

    def fake_stop_worker_locked(model_name, timeout=30, reason=None, worker=None):
        # _stop_if_idle has already removed the victim from the workers
        evicted.append(model_name)
        fake_vm.available += worker.worker_model_info.size

    monkeypatch.setattr(env.manager, "_stop_worker_locked", fake_stop_worker_locked)
    created = []
    _use_fake_workers(env, monkeypatch, created, size=int(3.5 * GB), ram_ok=False)

    assert env.manager.add_worker("qwen-4b", "4b.rkllm", "dir") is True
    assert evicted == ["oldest"], f"evicted {evicted}, expected only the least recently used model"
    assert set(env.manager.workers) == {"newest", "middle", "qwen-4b"}


def _limit_models(env, monkeypatch, n):
    """The limit is also the number of NPU domains for .rkllm and .gguf models."""
    real_get = env.worker_mod.rkllama.config.get

    def get(section, key, *args, **kwargs):
        if (section, key) == ("model", "max_number_models_loaded_in_memory"):
            return str(n)
        return real_get(section, key, *args, **kwargs)

    monkeypatch.setattr(env.worker_mod.rkllama.config, "get", get)


class _ListQueue:
    def __init__(self):
        self.items = []

    def put(self, item):
        self.items.append(item)

    def close(self):
        pass


def _loaded(env, name, domain, minutes_ago):
    env.manager.workers[name] = types.SimpleNamespace(
        process=None, task_queue=_ListQueue(),
        worker_model_info=types.SimpleNamespace(
            model=name, size=0, base_domain_id=[domain],
            last_call=datetime.now() - timedelta(minutes=minutes_ago),
            expires_at=datetime.now() + timedelta(minutes=30)))


def test_domain_allocator_offers_every_domain_up_to_the_limit(env, monkeypatch):
    _limit_models(env, monkeypatch, 3)
    assert env.manager.free_base_domain_ids(highest_first=True) == [3, 2, 1]
    assert env.manager.free_base_domain_ids(highest_first=False) == [1, 2, 3]
    _loaded(env, "a", 2, 1)
    assert env.manager.free_base_domain_ids(highest_first=False) == [1, 3]


def _start_load(env, name):
    outcome = {}

    def load():
        try:
            outcome["result"] = env.manager.add_worker(name, f"{name}.rkllm", "dir")
        except Exception as e:  # noqa: BLE001 - the test inspects it
            outcome["error"] = e

    thread = threading.Thread(target=load, daemon=True)
    thread.start()
    return thread, outcome


def test_full_domains_unload_least_recently_used_idle_llm(env, monkeypatch):
    _limit_models(env, monkeypatch, 2)
    created = []
    _use_fake_workers(env, monkeypatch, created)
    _loaded(env, "tts", 0, 120)       # the oldest, but an RKNN model (domain 0)
    _loaded(env, "old", 2, 30)
    _loaded(env, "new", 1, 1)

    assert env.manager.add_worker("third", "third.rkllm", "dir") is True

    assert set(env.manager.workers) == {"tts", "new", "third"}, set(env.manager.workers)
    assert created[0].worker_model_info.base_domain_id == [2], "the new model did not get the freed domain"


def test_a_request_without_a_task_protects_its_model_from_the_next_eviction(env, monkeypatch):
    """The fake workers have no type, and the eviction treats .rkllm and .gguf models the same."""
    _limit_models(env, monkeypatch, 2)
    _use_fake_workers(env, monkeypatch, [])
    _loaded(env, "warmed-up", 2, 30)
    _loaded(env, "other", 1, 5)

    assert env.manager.load_and_begin_request("warmed-up") is None
    env.manager.end_request("warmed-up")

    assert env.manager.add_worker("third", "third.rkllm", "dir") is True
    assert set(env.manager.workers) == {"warmed-up", "third"}


def test_limit_one_swaps_models(env, monkeypatch):
    _limit_models(env, monkeypatch, 1)
    created = []
    _use_fake_workers(env, monkeypatch, created)
    _loaded(env, "qwen-2b", 1, 5)

    assert env.manager.add_worker("qwen-4b", "4b.rkllm", "dir") is True

    assert set(env.manager.workers) == {"qwen-4b"}
    assert created[0].worker_model_info.base_domain_id == [1]


def test_busy_model_is_not_unloaded_even_if_least_recently_used(env, monkeypatch):
    _limit_models(env, monkeypatch, 2)
    created = []
    _use_fake_workers(env, monkeypatch, created)
    _loaded(env, "old-busy", 2, 30)
    _loaded(env, "new-idle", 1, 1)
    assert env.manager.begin_request("old-busy")

    assert env.manager.add_worker("third", "third.rkllm", "dir") is True

    assert set(env.manager.workers) == {"old-busy", "third"}, "a model with a running request was unloaded"


def test_load_waits_while_all_models_are_busy_then_proceeds(env, monkeypatch):
    _limit_models(env, monkeypatch, 1)
    created = []
    _use_fake_workers(env, monkeypatch, created)
    _loaded(env, "a", 1, 5)
    assert env.manager.begin_request("a")

    thread, outcome = _start_load(env, "b")
    thread.join(0.3)
    assert thread.is_alive(), f"load did not wait for the busy model: {outcome}"
    assert set(env.manager.workers) == {"a"}

    env.manager.end_request("a")
    thread.join(5)
    assert not thread.is_alive(), "load did not wake up when the busy model became idle"
    assert outcome == {"result": True}, outcome
    assert set(env.manager.workers) == {"b"}


def test_unloading_a_model_wakes_a_waiting_load(env, monkeypatch):
    _limit_models(env, monkeypatch, 1)
    created = []
    _use_fake_workers(env, monkeypatch, created)
    _loaded(env, "a", 1, 5)
    assert env.manager.begin_request("a")

    thread, outcome = _start_load(env, "b")
    thread.join(0.3)
    assert thread.is_alive(), f"load did not wait for the busy model: {outcome}"

    env.manager.stop_worker("a")
    thread.join(5)
    assert not thread.is_alive(), "load did not wake up when a model was unloaded"
    assert outcome == {"result": True}, outcome


def test_load_does_not_sleep_when_the_busy_model_ends_before_the_wait(env, monkeypatch):
    """A missed wakeup: the request ends after _make_room_for found each model busy and before the load
    sleeps, so its notify_all wakes nobody. The load must see the new state generation instead."""
    _limit_models(env, monkeypatch, 1)
    created = []
    _use_fake_workers(env, monkeypatch, created)
    _loaded(env, "a", 1, 5)
    assert env.manager.begin_request("a")

    real_make_room = env.manager._make_room_for
    room_calls = []

    def make_room_then_end_the_request(model_name):
        result = real_make_room(model_name)
        room_calls.append(result)
        if len(room_calls) == 1:
            env.manager.end_request("a")
        return result

    waits = []
    monkeypatch.setattr(env.manager, "_make_room_for", make_room_then_end_the_request)
    # Returns at once, so a load that sleeps by mistake still ends and the asserts below can report it
    monkeypatch.setattr(env.manager._workers_cond, "wait", lambda timeout=None: waits.append(timeout) or True)

    thread, outcome = _start_load(env, "b")
    thread.join(5)

    assert not thread.is_alive(), "the load never finished"
    assert room_calls and room_calls[0][0] is None, f"the first look must find every model busy: {room_calls}"
    assert outcome == {"result": True}, outcome
    assert waits == [], f"the load slept ({waits}) although the busy model ended before the wait"
    assert len(room_calls) == 2, f"expected one busy look and one retry, got {room_calls}"
    assert set(env.manager.workers) == {"b"}


def test_load_gives_up_with_clear_error_when_all_models_stay_busy(env, monkeypatch):
    _limit_models(env, monkeypatch, 1)
    created = []
    _use_fake_workers(env, monkeypatch, created)
    monkeypatch.setattr(env.manager, "_domain_wait_timeout", lambda: 0.2)
    _loaded(env, "a", 1, 5)
    assert env.manager.begin_request("a")

    with pytest.raises(RuntimeError, match="model slots"):
        env.manager.add_worker("b", "b.rkllm", "dir")

    assert set(env.manager.workers) == {"a"}, "the busy model was unloaded"
    assert created == [], "the new model was loaded anyway"


def test_two_waiting_loads_of_one_model_load_it_once(env, monkeypatch):
    """Open WebUI sends the chat and its title task at the same time. The second load must use the
    model of the first, and not unload it to load it again."""
    _limit_models(env, monkeypatch, 1)
    created = []
    _use_fake_workers(env, monkeypatch, created)
    _loaded(env, "busy", 1, 5)
    assert env.manager.begin_request("busy")

    first, first_outcome = _start_load(env, "qwen-0.8b")
    second, second_outcome = _start_load(env, "qwen-0.8b")
    first.join(0.3)
    assert first.is_alive() and second.is_alive(), "the loads did not wait for the busy model"

    env.manager.end_request("busy")
    first.join(5)
    second.join(5)

    assert first_outcome == second_outcome == {"result": True}, (first_outcome, second_outcome)
    assert len(created) == 1, f"the model was loaded {len(created)} times"
    assert set(env.manager.workers) == {"qwen-0.8b"}


def test_inference_pipe_keeps_model_busy_until_closed(env, monkeypatch):
    _loaded(env, "m", 1, 5)

    conn = env.manager.inference("m", [1, 2, 3], None, {})
    assert env.manager.is_busy("m"), "a running inference does not mark the model busy"
    assert [task[1] for task in env.manager.workers["m"].task_queue.items] == ["INFERENCE", "CLEAR_CACHE"]

    conn.close()
    assert not env.manager.is_busy("m")


def test_closing_a_pipe_twice_does_not_release_another_running_request(env, monkeypatch):
    """If the second close also releases, the model counts as idle, and another load can unload it
    during the answer of the other request."""
    _loaded(env, "m", 1, 5)
    first = env.manager.inference("m", [1], None, {})
    second = env.manager.inference("m", [2], None, {})

    first.close()
    first.close()
    assert env.manager.is_busy("m"), "double close released the other running request"

    second.close()
    assert not env.manager.is_busy("m")


def test_abandoned_pipe_releases_model_when_garbage_collected(env, monkeypatch):
    _loaded(env, "m", 1, 5)

    conn = env.manager.inference("m", [1, 2, 3], None, {})
    assert env.manager.is_busy("m")
    del conn
    gc.collect()
    assert not env.manager.is_busy("m"), "an abandoned pipe kept the model busy"


def test_request_on_unloaded_model_fails_cleanly(env, caplog):
    message = "Model 'gone' is not loaded (it may have been unloaded for another model). Try again."

    def unload():
        del env.manager.workers["gone"]

    calls = [lambda: env.manager.inference("gone", [1], None, {}), lambda: env.manager.embedding("gone", "q"),
             lambda: env.manager.multimodal("gone", "q", ["QUJD"], None, {}),
             lambda: env.manager._send_tracked_task("gone", ("TASK",)),
             lambda: env.manager._send_tracked_task("gone", ("TASK",), before_send=unload)]
    for call in calls:
        if call is calls[-1]:
            _loaded(env, "gone", 1, 5)
        with pytest.raises(env.worker_mod.ApiError) as info:
            call()
        assert (info.value.status, info.value.message) == (500, message)
    assert [r.getMessage() for r in caplog.records if r.levelname == "ERROR"] == [message] * len(calls)
    assert env.manager._busy == {}
    assert env.manager.begin_request("gone") is False


def test_failure_before_send_releases_model(env, monkeypatch):
    _loaded(env, "m", 1, 5)

    def encoder_fails():
        raise RuntimeError("Unexpected error encoding image")

    with pytest.raises(RuntimeError, match="encoding image"):
        env.manager._send_tracked_task("m", lambda prepared: ("TASK", prepared), before_send=encoder_fails)
    assert not env.manager.is_busy("m")
    assert env.manager.workers["m"].task_queue.items == [], "a task was sent although its preparation failed"


def _recording_loader(env, calls, error=None):
    def loader(model_name, options):
        calls.append((model_name, options))
        if error:
            return error
        env.manager.add_worker(model_name, f"{model_name}.rkllm", "dir", options=options)
        return None
    return loader


def test_acquire_marks_a_loaded_model_busy_without_loading_it(env, monkeypatch):
    calls = []
    env.manager.set_model_loader(_recording_loader(env, calls))
    _loaded(env, "m", 1, 5)

    assert env.manager.load_and_begin_request("m") is None
    assert env.manager.is_busy("m")
    assert calls == [], "an already loaded model was loaded again"


def test_acquire_loads_a_model_that_is_not_loaded_and_marks_it_busy(env, monkeypatch):
    created = []
    _use_fake_workers(env, monkeypatch, created)
    calls = []
    env.manager.set_model_loader(_recording_loader(env, calls))

    assert env.manager.load_and_begin_request("m", {"num_ctx": "4096"}) is None
    assert calls == [("m", {"num_ctx": "4096"})], "the request options did not reach the loader"
    assert "m" in env.manager.workers and env.manager.is_busy("m")


def test_acquire_reports_a_failed_load_and_leaves_nothing_busy(env, monkeypatch):
    env.manager.set_model_loader(_recording_loader(env, [], error="Modelfile not found"))

    assert env.manager.load_and_begin_request("m") == "Modelfile not found"
    assert env.manager._busy == {}


def test_acquire_lets_an_exception_of_the_loader_through_and_leaves_nothing_busy(env):
    failure = RuntimeError("no such model")

    def loader(model_name, options):
        raise failure

    env.manager.set_model_loader(loader)
    with pytest.raises(RuntimeError) as info:
        env.manager.load_and_begin_request("m")
    assert info.value is failure
    assert env.manager._busy == {}


def test_acquired_model_cannot_be_unloaded_before_its_request_starts(env, monkeypatch):
    """The busy mark comes before the load. So a load of another model, which needs the same single
    domain, cannot unload the new model before its request uses it."""
    _limit_models(env, monkeypatch, 1)
    created = []
    _use_fake_workers(env, monkeypatch, created)
    monkeypatch.setattr(env.manager, "_domain_wait_timeout", lambda: 0.5)
    loaded = threading.Event()

    def loader(model_name, options):
        env.manager.add_worker(model_name, f"{model_name}.rkllm", "dir")
        loaded.set()
        time.sleep(0.2)  # the other load comes in this time
        return None

    env.manager.set_model_loader(loader)
    outcome = {}
    acquirer = threading.Thread(target=lambda: outcome.setdefault("a", env.manager.load_and_begin_request("a")), daemon=True)
    acquirer.start()
    assert loaded.wait(5)
    competitor, competitor_outcome = _start_load(env, "b")

    acquirer.join(5)
    competitor.join(5)
    assert outcome == {"a": None}, outcome
    assert env.manager.is_busy("a"), "the acquired model is not busy"
    assert set(env.manager.workers) == {"a"}, "the fresh model was unloaded before its request started"
    assert isinstance(competitor_outcome.get("error"), env.worker_mod.ModelSlotsBusy), competitor_outcome


def _call_in_thread(call):
    outcome = {}

    def run():
        try:
            outcome["result"] = call()
        except BaseException as e:  # noqa: BLE001 - the test inspects it
            outcome["error"] = e

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, outcome


def _assert_returns_at_once(call, what):
    thread, outcome = _call_in_thread(call)
    thread.join(2)
    assert not thread.is_alive(), f"{what} waited for another model's load or unload"
    assert "error" not in outcome, outcome
    return outcome.get("result")


def _requests_on_loaded_model_do_not_wait(env, name):
    assert _assert_returns_at_once(lambda: env.manager.load_and_begin_request(name), "load_and_begin_request") is None
    assert env.manager.is_busy(name)
    _assert_returns_at_once(lambda: env.manager.end_request(name), "end_request")
    conn = _assert_returns_at_once(lambda: env.manager.inference(name, [1], None, {}), "inference (begin_request)")
    _assert_returns_at_once(conn.close, "closing the request pipe (end_request)")
    assert not env.manager.is_busy(name)


def test_requests_to_a_loaded_model_do_not_wait_for_a_load_of_another_model(env, monkeypatch):
    _limit_models(env, monkeypatch, 2)
    loading = threading.Event()
    release = threading.Event()
    created = []
    _use_fake_workers(env, monkeypatch, created)
    real_create = env.worker_mod.Worker.create_worker_process

    def slow_create(self, *args, **kwargs):
        loading.set()
        assert release.wait(10), "the test never released the load"
        return real_create(self, *args, **kwargs)

    monkeypatch.setattr(env.worker_mod.Worker, "create_worker_process", slow_create)
    env.manager.set_model_loader(_recording_loader(env, []))
    _loaded(env, "a", 1, 5)

    load_b, load_b_outcome = _start_load(env, "b")
    assert loading.wait(5), "the load of b never started"
    try:
        _requests_on_loaded_model_do_not_wait(env, "a")
    finally:
        release.set()
    load_b.join(5)
    assert load_b_outcome == {"result": True}, load_b_outcome
    assert set(env.manager.workers) == {"a", "b"}


def test_requests_to_a_loaded_model_do_not_wait_for_an_unload_of_another_model(env, monkeypatch):
    stopping = threading.Event()
    release = threading.Event()
    b_process = object()
    alive = {b_process}

    def join_process(process, timeout=None):
        if process is b_process:
            stopping.set()
            assert release.wait(10), "the test never released the unload"
            alive.discard(process)

    monkeypatch.setattr(env.manager, "is_process_alive", lambda process: process in alive)
    monkeypatch.setattr(env.manager, "join_process", join_process)
    monkeypatch.setattr(env.manager, "kill_process", lambda process: alive.discard(process))
    _loaded(env, "a", 1, 5)
    _loaded(env, "b", 2, 5)
    env.manager.workers["b"].process = b_process

    stop_b, stop_b_outcome = _call_in_thread(lambda: env.manager.stop_worker("b", reason="api"))
    assert stopping.wait(5), "the unload of b never started"
    try:
        _requests_on_loaded_model_do_not_wait(env, "a")
    finally:
        release.set()
    stop_b.join(5)
    assert not stop_b.is_alive() and "error" not in stop_b_outcome, stop_b_outcome
    assert set(env.manager.workers) == {"a"}


def test_a_request_to_a_model_being_unloaded_waits_and_loads_it_again(env, monkeypatch):
    stopping = threading.Event()
    release = threading.Event()
    b_process = object()
    alive = {b_process}

    def join_process(process, timeout=None):
        if process is b_process:
            stopping.set()
            assert release.wait(10), "the test never released the unload"
            alive.discard(process)

    monkeypatch.setattr(env.manager, "is_process_alive", lambda process: process in alive)
    monkeypatch.setattr(env.manager, "join_process", join_process)
    monkeypatch.setattr(env.manager, "kill_process", lambda process: alive.discard(process))
    created = []
    _use_fake_workers(env, monkeypatch, created)
    env.manager.set_model_loader(_recording_loader(env, []))
    _loaded(env, "b", 2, 5)
    old_b = env.manager.workers["b"]
    old_b.process = b_process

    stop_b, _ = _call_in_thread(lambda: env.manager.stop_worker("b", reason="api"))
    assert stopping.wait(5)
    request, outcome = _call_in_thread(lambda: env.manager.load_and_begin_request("b"))
    request.join(0.3)
    assert request.is_alive(), f"the request did not wait for the unload of its model: {outcome}"
    release.set()
    stop_b.join(5)
    request.join(5)
    assert outcome == {"result": None}, outcome
    assert env.manager.workers["b"] is not old_b and len(created) == 1, "the model was not loaded again"
    assert env.manager.is_busy("b")
