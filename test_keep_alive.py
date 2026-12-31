"""keep_alive as in Ollama: api/types.go, Duration.UnmarshalJSON, for the values, and server/sched.go,
useLoadedRunner and processCompleted, for the time that a model stays loaded."""
import threading
import time
from datetime import datetime, timedelta

import pytest
import requests

from test_answer_at_route import MODEL, _route
from test_dead_worker import _dead_fake_worker, _fake_worker, _FakeProcess
from test_gguf_generate_embed import LlamaServerAnswer, _completion, _embeddings, proxy  # noqa: F401  (fixture)
from test_gguf_proxy_busy import FakeLlamaServerResponse, FakeRequest
from test_model_loading import _loaded, env  # noqa: F401  (fixture)
from test_request_log import EmbeddingManager, ScriptedManager
from test_unload_busy import _expire, stops  # noqa: F401  (fixture)

FOREVER = 2 ** 63 - 1
MESSAGES = {"messages": [{"role": "user", "content": "q"}]}
WITH_FIELD = {"/api/generate": ("generate_ollama", {"prompt": "q"}), "/api/chat": ("chat_ollama", MESSAGES),
              "/api/embed": ("embeddings_ollama", {"input": "q"}),
              "/api/embeddings": ("embeddings_ollama", {"prompt": "q"}),
              "/v1/chat/completions": ("chat_ollama", MESSAGES)}
WITHOUT_FIELD = {"/v1/completions": ("generate_ollama", {"prompt": "q"}),
                 "/v1/embeddings": ("embeddings_ollama", {"input": "q"})}
ONLY_LOAD = {"/api/generate": {"prompt": ""}, "/api/chat": {"messages": []}, "/api/embed": {"input": []},
             "/api/embeddings": {"prompt": ""}}


# Checked with the code of Ollama and Go 1.27.5 on arm64
@pytest.mark.parametrize("value, nanoseconds", [
    (300, 300 * 10 ** 9), (0.5, 5 * 10 ** 8), (1e-10, 0), (-0.0, 0), (-1, FOREVER), (-1e-10, FOREVER),
    (9223372036, 9223372036 * 10 ** 9), (9223372037, FOREVER), (1e30, FOREVER),
    ("5m", 300 * 10 ** 9), ("1h30m", 5400 * 10 ** 9), ("1.5h", 5400 * 10 ** 9), ("0.1s", 10 ** 8), ("5.s", 5 * 10 ** 9),
    ("-1m", FOREVER), ("-0.5ns", 0), ("0.9ns0.9ns", 0), ("2562047h47m16.854775807s", FOREVER),
    ("-9223372036854775808ns", FOREVER),
    ("2562047h47m16.854775808s", None), ("2562048h", None), ("300", None), ("9" * 1000001 + "s", None),
    (10 ** 400, None), (float("inf"), None), (float("nan"), None), (True, None), ([], None),
], ids=lambda value: str(value)[:30])
def test_the_value_is_the_duration_of_ollama(monkeypatch, tmp_path, value, nanoseconds):
    server, _ = _route(monkeypatch, tmp_path, ScriptedManager(["a"], "finished"))
    assert server._keep_alive_nanoseconds(value) == nanoseconds


def _recorded(manager, monkeypatch):
    events = []
    begin, end = manager.load_and_begin_request, manager.end_request
    monkeypatch.setattr(manager, "load_and_begin_request", lambda *args, **kwargs: (events.append("load"), begin(*args, **kwargs))[1])
    monkeypatch.setattr(manager, "end_request", lambda name: (events.append("end"), end(name))[1])
    monkeypatch.setattr(manager, "set_keep_alive", lambda name, seconds: events.append(seconds), raising=False)
    return events


@pytest.fixture(params=["rkllm", "gguf"])
def ask(request, monkeypatch, tmp_path, proxy):
    """``ask(path, body)`` returns the status and the events of the worker manager."""
    if request.param == "gguf":
        events = _recorded(proxy.manager, monkeypatch)

        def ask_gguf(path, body):
            answer = _embeddings([1.0]) if "embed" in path else _completion(content="a")
            try:
                return proxy.ask(path, body, LlamaServerAnswer(answer))[1], events
            except proxy.ApiError as error:
                return error.status, events
        return ask_gguf

    def ask_rkllm(path, body):
        manager = (EmbeddingManager if "embed" in path else ScriptedManager)(["a"], "finished")
        server, _ = _route(monkeypatch, tmp_path, manager)
        events = _recorded(manager, monkeypatch)
        monkeypatch.setattr(server, "request", FakeRequest(path, {"model": MODEL, **body}))
        try:
            return getattr(server, {**WITH_FIELD, **WITHOUT_FIELD}[path][0])()[1], events
        except server.ApiError as error:
            return error.status, events
    return ask_rkllm


@pytest.mark.parametrize("path", WITH_FIELD)
@pytest.mark.parametrize("fields, seconds", [
    ({"keep_alive": "5m"}, [300]), ({"keep_alive": 300}, [300]), ({"keep_alive": "1h30m"}, [5400]),
    ({"keep_alive": 0}, [0]), ({"keep_alive": -1}, [FOREVER / 1e9]), ({"keep_alive": None}, []), ({}, []),
], ids=["5m", "300", "1h30m", "zero", "negative", "null", "missing"])
def test_the_time_of_a_request_is_set_before_its_end(ask, path, fields, seconds):
    assert ask(path, {**WITH_FIELD[path][1], "stream": False, **fields}) == (200, ["load", *seconds, "end"])


@pytest.mark.parametrize("path", ["/api/generate", "/api/chat", "/v1/chat/completions"])
@pytest.mark.parametrize("client_leaves", [False, True])
def test_a_gguf_stream_sets_the_time_before_its_end(proxy, monkeypatch, path, client_leaves):
    events = _recorded(proxy.manager, monkeypatch)
    lines = [b'data: {"model":"m","created":1,"choices":[{"index":0,"delta":{"content":"a"},"finish_reason":"stop"}]}',
             b"data: [DONE]"]
    answer = proxy.ask(path, {**WITH_FIELD[path][1], "stream": True, "keep_alive": 0}, FakeLlamaServerResponse(lines))
    assert events == ["load", 0]
    stream = iter(answer.response)
    next(stream)
    if client_leaves:
        stream.close()
    else:
        list(stream)
    assert events == ["load", 0, "end"]


@pytest.mark.parametrize("path", ["/api/generate", "/api/chat", "/v1/chat/completions"])
def test_an_rkllm_stream_sets_the_time(monkeypatch, tmp_path, path):
    manager = ScriptedManager(["a"], "finished")
    server, _ = _route(monkeypatch, tmp_path, manager)
    events = _recorded(manager, monkeypatch)
    monkeypatch.setattr(server, "request", FakeRequest(path, {"model": MODEL, **WITH_FIELD[path][1], "stream": True,
                                                              "keep_alive": 0}))
    getattr(server, WITH_FIELD[path][0])()
    assert events[:2] == ["load", 0]


@pytest.mark.parametrize("path", ["/api/generate", "/api/chat", "/v1/chat/completions"])
@pytest.mark.parametrize("ending", ["error", "timeout"])
def test_a_failed_rkllm_request_sets_the_time_too(monkeypatch, tmp_path, path, ending):
    manager = ScriptedManager(["a"], ending)
    server, _ = _route(monkeypatch, tmp_path, manager)
    events = _recorded(manager, monkeypatch)
    monkeypatch.setattr(server, "request", FakeRequest(path, {"model": MODEL, **WITH_FIELD[path][1], "stream": False,
                                                              "keep_alive": "5m"}))
    try:
        status = getattr(server, WITH_FIELD[path][0])()[1]
    except server.ApiError as error:
        status = error.status
    assert status >= 500 and events == ["load", 300, "end"]


def test_a_failed_gguf_request_sets_the_time_too(proxy, monkeypatch):
    events = _recorded(proxy.manager, monkeypatch)

    def post(*args, **kwargs):
        raise requests.exceptions.ConnectionError("refused")

    monkeypatch.setattr(proxy.server.requests, "post", post)
    with pytest.raises(proxy.ApiError):
        proxy.server.forward_request_to_llama_cpp_worker(
            FakeRequest("/api/chat", {"model": "tiny-gguf", **MESSAGES, "stream": False, "keep_alive": "5m"}))
    assert events == ["load", 300, "end"]


@pytest.mark.parametrize("path", ONLY_LOAD)
def test_a_request_that_only_loads_sets_the_time(ask, path):
    assert ask(path, {**ONLY_LOAD[path], "keep_alive": "5m"}) == (200, ["load", 300, "end"])


@pytest.mark.parametrize("path", WITH_FIELD)
def test_a_bad_value_is_400_before_the_load(ask, path):
    assert ask(path, {**WITH_FIELD[path][1], "keep_alive": "5"}) == (400, [])


@pytest.mark.parametrize("path", WITHOUT_FIELD)
@pytest.mark.parametrize("value", [0, "bad"])
def test_the_other_v1_routes_ignore_the_field(ask, path, value):
    """Ollama openai/openai.go, CompletionRequest and EmbedRequest."""
    assert ask(path, {**WITHOUT_FIELD[path][1], "stream": False, "keep_alive": value}) == (200, ["load", "end"])


def _request(env, name, keep_alive=None):
    assert env.manager.load_and_begin_request(name) is None
    if keep_alive is not None:
        env.manager.set_keep_alive(name, keep_alive)
    env.manager.end_request(name)


def _seconds_left(env, name):
    return (env.manager.workers[name].worker_model_info.expires_at - datetime.now()).total_seconds()


def test_the_time_starts_at_the_end_of_the_request_and_stays_for_later_requests(env, monkeypatch):
    monkeypatch.setattr(env.worker_mod.rkllama.config, "get",
                        lambda section, key: {"max_minutes_loaded_in_memory": "30"}[key])
    _loaded(env, "a", 1, 5)
    for keep_alive, seconds in ((None, 1800), (300, 300), (None, 300), (7200, 7200), (60, 60),
                                (FOREVER / 1e9, FOREVER / 1e9), (0.0, 0)):
        _expire(env, "a")
        _request(env, "a", keep_alive)
        assert _seconds_left(env, "a") == pytest.approx(seconds, abs=5)


def _run_monitor_until(env, done):
    """The wait and the unload of the monitor, without its other work. The thread ends when done() is true."""
    def loop():
        while not done():
            env.manager._wait_for_expired_model(60)
            env.manager.unload_expired_models()

    thread = threading.Thread(target=loop, daemon=True)
    thread.start()
    return thread


def test_zero_unloads_directly_after_the_last_running_request(env, stops):
    _loaded(env, "a", 1, 5)
    assert env.manager.begin_request("a") and env.manager.begin_request("a")
    env.manager.set_keep_alive("a", 0.0)
    monitor = _run_monitor_until(env, lambda: "a" not in env.manager.workers)

    env.manager.end_request("a")
    monitor.join(0.2)
    assert monitor.is_alive() and stops == []

    env.manager.end_request("a")
    monitor.join(5)
    assert not monitor.is_alive() and stops == [("a", "idle")]


def test_an_expired_model_with_a_dead_process_is_unloaded_as_a_dead_worker(env, stops, caplog):
    env.manager.workers["a"] = _dead_fake_worker("a")
    env.manager.workers["a"].worker_model_info.expires_at = datetime.now() - timedelta(seconds=1)
    with caplog.at_level("INFO"):
        env.manager.unload_expired_models()
    assert "a" not in env.manager.workers and stops == []
    assert "Unloading model a (reason: dead worker)" in caplog.text


def test_an_expired_model_whose_flagged_process_still_runs_is_stopped(env, stops, monkeypatch):
    monkeypatch.setattr(env.worker_mod, "DEAD_WORKER_EXIT_WAIT_SECONDS", 0)
    worker = env.manager.workers["a"] = _fake_worker("a", _FakeProcess(alive=True))
    worker.pipe_closed_without_result = True
    worker.worker_model_info.expires_at = datetime.now() - timedelta(seconds=1)
    env.manager.unload_expired_models()
    assert stops == [("a", "idle")]


def test_a_short_time_ends_without_a_wait_for_the_next_round(env, stops):
    _loaded(env, "a", 1, 5)
    monitor = _run_monitor_until(env, lambda: "a" not in env.manager.workers)
    _request(env, "a", 0.3)
    monitor.join(5)
    assert not monitor.is_alive() and stops == [("a", "idle")]


def test_the_wait_ends_with_the_first_of_two_times(env):
    _loaded(env, "long", 1, 5)
    _loaded(env, "short", 2, 5)
    _request(env, "long", 3600)
    _request(env, "short", 0.1)
    start = time.monotonic()
    env.manager._wait_for_expired_model(5)
    assert time.monotonic() - start < 4


def test_the_wait_ends_at_its_limit_next_to_a_model_without_an_end(env):
    _loaded(env, "a", 1, 5)
    _request(env, "a", FOREVER / 1e9)
    waiter = threading.Thread(target=env.manager._wait_for_expired_model, args=(0.05,), daemon=True)
    waiter.start()
    waiter.join(5)
    assert not waiter.is_alive() and "a" in env.manager.workers


def test_ps_shows_a_model_without_an_end_as_a_date_far_ahead(monkeypatch, tmp_path):
    server, _ = _route(monkeypatch, tmp_path, ScriptedManager(["a"], "finished"))
    expires_at = datetime.fromisoformat(server._rfc3339(datetime.now() + timedelta(seconds=FOREVER / 1e9)))
    assert expires_at.year - datetime.now().year in (292, 293)


@pytest.mark.parametrize("evict", ["domain", "memory"])
def test_the_model_with_the_shortest_time_makes_room_first(env, monkeypatch, stops, evict):
    """Ollama server/sched.go, ByDurationAndName. A model without an end is the last one, but it can be
    unloaded too."""
    monkeypatch.setattr(env.worker_mod.time, "sleep", lambda seconds: None)
    _loaded(env, "forever", 1, 60)
    _loaded(env, "setting", 2, 30)
    _loaded(env, "short", 3, 1)
    for name, keep_alive in (("forever", FOREVER / 1e9), ("short", 60)):
        env.manager.workers[name].worker_model_info.keep_alive = keep_alive
    if evict == "memory":
        monkeypatch.setattr(env.manager, "is_memory_available_for_model", lambda size: False)
        env.manager.unload_oldest_models_from_memory(1)
    else:
        for _ in range(3):
            assert env.manager._stop_if_idle(env.manager._next_idle_llm_to_unload(), "slot")
    assert [name for name, _ in stops] == ["short", "setting", "forever"]


def test_the_wait_does_not_spin_on_a_busy_model_whose_time_is_over(env):
    _loaded(env, "a", 1, 5)
    _expire(env, "a")
    assert env.manager.begin_request("a")
    waiter = threading.Thread(target=env.manager._wait_for_expired_model, args=(60,), daemon=True)
    waiter.start()
    waiter.join(0.2)
    assert waiter.is_alive()
    env.manager.set_keep_alive("a", 0.0)
    env.manager.end_request("a")
    waiter.join(5)
    assert not waiter.is_alive()
