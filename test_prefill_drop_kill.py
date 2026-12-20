"""
Off-device tests for issue #87: the client of a long prompt leaves before the first answer token.

rkllm_abort cannot cut a running prefill short (measured on rk-sbox), so before this change the
worker went on with a prompt nobody reads, and every other request to the model waited behind it.
Now, when the client of an RKLLM text request leaves before the first answer token and the
rendered prompt has at least `prefill_drop_kill_min_tokens` tokens (config section `model`,
default 1000, 0 turns it off), the worker is killed without a graceful wait; the next request
loads the model again. The kill is issued once, by the decorator `_with_loaded_model`, after the
request released its busy marks, and only if no other request runs or waits on the model and the
model still runs on the worker the request went to (`_stop_if_idle(..., timeout=0)`).

The REAL server_utils.py runs on the REAL WorkerManager of test_model_loading.py (busy marks,
`_stop_if_idle`, TrackedConnection): only the parent end of each request pipe is a scripted
connection, and the process part of an unload (`_shut_down_worker`) is a recorder. The client
sockets are real socket pairs, as in test_stream_client_drop.py and test_nonstream_client_drop.py.
What the kill does to a real worker process on the NPU cannot be checked off-device.
"""
import importlib.util
import socket
import sys
import threading
import types
from pathlib import Path

import pytest

from test_model_loading import env, _loaded  # noqa: F401
from test_request_log import END, request_lines
from test_stream_timeout import ROUTES, ROUTE_IDS, sm  # noqa: F401
from test_tool_calls import answer_of, route_answer

MODEL = "qwen-test"
KEY = 5   # prefill_drop_kill_min_tokens of these tests
# The rendered prompt text: with images it is what goes to the worker, and longer than KEY, so a
# kill on a request with images would come from taking its characters for tokens
PROMPT_TEXT = "x" * (KEY * 10)

STREAMS = [True, False]
STREAM_IDS = ["stream", "non-stream"]


class ScriptedConn:
    """The parent end of a request pipe under the REAL TrackedConnection: replays ``messages``,
    then nothing is ready (a worker still prefilling or decoding). ``after_recv`` runs after each
    received message, ``on_poll`` before each poll."""

    def __init__(self, messages, after_recv=None, on_poll=None):
        self.messages = list(messages)
        self.after_recv = after_recv
        self.on_poll = on_poll
        self.sent = []
        self.closed = False

    def poll(self, timeout=0.0):
        if self.on_poll is not None:
            self.on_poll()
        return bool(self.messages)

    def recv(self):
        message = self.messages.pop(0)
        if self.after_recv is not None:
            self.after_recv()
        return message

    def send(self, obj):
        self.sent.append(obj)

    def close(self):
        self.closed = True


@pytest.fixture
def drop(env, sm, monkeypatch, caplog):  # noqa: F811
    """A loaded model on the real manager, the request's client socket, and the scripts of the
    test: ``tokens`` (prompt tokens), ``key``, ``messages``, ``after_recv``, ``on_poll``."""
    _loaded(env, MODEL, 1, 5)
    worker = env.manager.workers[MODEL]
    worker.worker_model_info.num_ctx = None
    server_end, client_end = socket.socketpair()

    state = {"tokens": KEY, "key": KEY, "messages": [], "after_recv": None, "on_poll": None,
             "conns": [], "stops": [], "worker": worker, "client": client_end, "manager": env.manager}

    def send_task_to(target, model_name, task, request_id=None):
        conn = ScriptedConn(state["messages"], state["after_recv"], state["on_poll"])
        state["conns"].append((target, conn))
        return conn

    def shut_down_worker(model_name, target, timeout, reason):
        ended = [line for line in request_lines(caplog) if END.search(line)]
        state["stops"].append({"model": model_name, "reason": reason, "timeout": timeout, "worker": target,
                               "busy": env.manager._busy.get(model_name, 0), "end_lines": len(ended)})

    real_get = sm.rkllama.config.get

    def config_get(section, key, *args, **kwargs):
        if (section, key) == ("model", "prefill_drop_kill_min_tokens"):
            return str(state["key"])
        return real_get(section, key, *args, **kwargs)

    monkeypatch.setattr(sm.rkllama.config, "get", config_get)
    monkeypatch.setattr(env.manager, "_send_task_to", send_task_to)
    monkeypatch.setattr(env.manager, "_shut_down_worker", shut_down_worker)
    # A request with images: the real path encodes them first (vision encoder files); here it only sends the task
    monkeypatch.setattr(env.manager, "multimodal",
                        lambda model_name, prompt, images, cache, options, video=None, request_id=None:
                        env.manager._send_tracked_task(model_name, ("multimodal", prompt), request_id=request_id))
    monkeypatch.setattr(sm.EndpointHandler, "prepare_prompt",
                        staticmethod(lambda *args, **kwargs: (list(range(state["tokens"])), "prompt-cache-file", PROMPT_TEXT)))
    monkeypatch.setattr(sm, "_client_socket", lambda: server_end)
    sm.variables.worker_manager_rkllm = env.manager
    yield state
    server_end.close()
    client_end.close()


def call(sm, name, openai, stream, images=None):  # noqa: F811
    api = "openai" if openai else "ollama"
    if name == "chat":
        return answer_of(sm, lambda: route_answer(sm.ChatEndpointHandler.handle_request(
            MODEL, [{"role": "user", "content": "q"}], stream=stream, images=images, api=api),
            openai, stream, is_chat=True), openai)
    return answer_of(sm, lambda: route_answer(sm.GenerateEndpointHandler.handle_request(
        MODEL, "q", stream=stream, images=images, api=api), openai, stream, is_chat=False), openai)


def kill_lines(caplog):
    return [r.getMessage() for r in caplog.records if "left before the first token of a prompt" in r.getMessage()]


def assert_not_killed_line(caplog):
    """One line, after _stop_if_idle refused: the numbers, no kill, and no claim on the prefill."""
    lines = kill_lines(caplog)
    assert len(lines) == 1, lines
    assert f"prompt of {KEY * 4} tokens (prefill_drop_kill_min_tokens={KEY})" in lines[0], lines
    assert lines[0].endswith(": its worker was not killed, because another request runs or waits on the model, "
                             "or the model was unloaded or loaded again meanwhile"), lines
    assert "killed its worker" not in lines[0] and "prefill still" not in lines[0]


def assert_dropped_without_kill(drop, result):
    assert isinstance(result, tuple) and result[1] == 499, result
    assert drop["stops"] == []
    assert drop["manager"].workers[MODEL] is drop["worker"]
    assert not drop["manager"].is_busy(MODEL)


# --- a long prompt: one kill of the request's own worker, after its busy marks are gone ------------

@pytest.mark.parametrize("stream", STREAMS, ids=STREAM_IDS)
@pytest.mark.parametrize("name, openai", ROUTES, ids=ROUTE_IDS)
@pytest.mark.parametrize("tokens", [KEY, KEY * 4], ids=["at-the-key", "above-the-key"])
def test_a_drop_before_the_first_token_of_a_long_prompt_kills_the_worker_once(sm, drop, caplog, name, openai, stream, tokens):  # noqa: F811
    drop["tokens"] = tokens
    drop["client"].close()   # the client clicked stop during the prefill

    result = call(sm, name, openai, stream)

    assert isinstance(result, tuple) and result[1] == 499, result
    assert len(drop["stops"]) == 1, drop["stops"]
    stop = drop["stops"][0]
    assert (stop["model"], stop["reason"], stop["timeout"]) == (MODEL, "prefill drop", 0)
    assert stop["worker"] is drop["worker"], "not the worker the request went to"
    assert stop["busy"] == 0, "the kill came before the request released its busy marks"
    assert stop["end_lines"] == 1, "the kill came before the request's end line"
    assert drop["manager"].workers == {}, "the next request must load the model again"
    (target, conn), = drop["conns"]
    assert target is drop["worker"] and conn.closed
    lines = kill_lines(caplog)
    assert len(lines) == 1 and f"prompt of {tokens} tokens" in lines[0], lines
    assert f"prefill_drop_kill_min_tokens={KEY}" in lines[0]
    assert lines[0].endswith(": killed its worker (unload reason: prefill drop)"), lines


# --- no kill -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("stream", STREAMS, ids=STREAM_IDS)
@pytest.mark.parametrize("name, openai", ROUTES, ids=ROUTE_IDS)
def test_a_prompt_below_the_key_is_not_killed(sm, drop, caplog, name, openai, stream):  # noqa: F811
    drop["tokens"] = KEY - 1
    drop["client"].close()

    assert_dropped_without_kill(drop, call(sm, name, openai, stream))
    assert kill_lines(caplog) == []


@pytest.mark.parametrize("stream", STREAMS, ids=STREAM_IDS)
@pytest.mark.parametrize("name, openai", ROUTES, ids=ROUTE_IDS)
def test_a_key_of_0_turns_the_kill_off(sm, drop, name, openai, stream):  # noqa: F811
    drop["key"] = 0
    drop["tokens"] = KEY * 4
    drop["client"].close()

    assert_dropped_without_kill(drop, call(sm, name, openai, stream))


@pytest.mark.parametrize("stream", STREAMS, ids=STREAM_IDS)
@pytest.mark.parametrize("name, openai", ROUTES, ids=ROUTE_IDS)
def test_a_request_with_images_has_no_token_count_and_is_not_killed(sm, drop, name, openai, stream):  # noqa: F811
    drop["tokens"] = KEY * 4
    drop["client"].close()

    assert_dropped_without_kill(drop, call(sm, name, openai, stream, images=["aW1hZ2U="]))
    (_, conn), = drop["conns"]
    assert conn.closed


@pytest.mark.parametrize("name, openai", ROUTES, ids=ROUTE_IDS)
def test_a_non_stream_drop_after_one_answer_token_is_not_killed(sm, drop, name, openai):  # noqa: F811
    """The abort of issue #92 stays: the prefill is over, the worker can stop the decode itself."""
    drop["tokens"] = KEY * 4
    drop["messages"] = ["Hel"]
    drop["after_recv"] = drop["client"].close   # the client leaves once the first token came

    assert_dropped_without_kill(drop, call(sm, name, openai, False))
    (_, conn), = drop["conns"]
    assert conn.sent == [_abort_message()]


@pytest.mark.parametrize("name, openai", ROUTES, ids=ROUTE_IDS)
def test_a_stream_drop_after_one_answer_token_is_not_killed(sm, drop, name, openai):  # noqa: F811
    """The abort of issue #98 stays: the stream started, the server closes it when the client left."""
    drop["tokens"] = KEY * 4
    drop["messages"] = ["Hel"]

    result = call(sm, name, openai, True)

    assert not isinstance(result, tuple), "the stream did not start although its first token came"
    body = iter(result.response)
    assert next(body)          # the first token went out
    body.close()               # the server closes the stream: the client left
    assert drop["stops"] == []
    assert drop["manager"].workers[MODEL] is drop["worker"]
    (_, conn), = drop["conns"]
    assert conn.closed and conn.sent == [_abort_message()]
    assert not drop["manager"].is_busy(MODEL)


@pytest.mark.parametrize("stream", STREAMS, ids=STREAM_IDS)
@pytest.mark.parametrize("name, openai", ROUTES, ids=ROUTE_IDS)
def test_a_request_that_started_on_the_model_meanwhile_keeps_the_worker(sm, drop, caplog, name, openai, stream):  # noqa: F811
    drop["tokens"] = KEY * 4
    manager = drop["manager"]
    began = []

    def second_request_begins():
        if not began:   # another client's request marks the model busy while this one waits
            began.append(manager.begin_request(MODEL))

    drop["on_poll"] = second_request_begins
    drop["client"].close()

    result = call(sm, name, openai, stream)

    assert began == [True]
    assert isinstance(result, tuple) and result[1] == 499, result
    assert drop["stops"] == []
    assert manager.workers[MODEL] is drop["worker"]
    assert manager.is_busy(MODEL)   # only the other request's mark is left
    assert_not_killed_line(caplog)
    manager.end_request(MODEL)


@pytest.mark.parametrize("stream", STREAMS, ids=STREAM_IDS)
@pytest.mark.parametrize("name, openai", ROUTES, ids=ROUTE_IDS)
def test_a_model_loaded_again_meanwhile_keeps_its_new_worker(sm, env, drop, caplog, monkeypatch, name, openai, stream):  # noqa: F811
    """The kill names the worker the dropped request went to (``expected``): a new load of the
    same model, between the drop and the kill, is another request's worker and stays."""
    drop["tokens"] = KEY * 4
    manager = drop["manager"]
    _loaded(env, MODEL + "-new", 2, 0)
    new_worker = manager.workers.pop(MODEL + "-new")
    real_end_request = manager.end_request

    def end_request_then_load_again(model_name):
        real_end_request(model_name)
        if manager.workers.get(MODEL) is drop["worker"]:   # unloaded and loaded again for another client
            manager.workers[MODEL] = new_worker

    monkeypatch.setattr(manager, "end_request", end_request_then_load_again)
    drop["client"].close()

    result = call(sm, name, openai, stream)

    assert isinstance(result, tuple) and result[1] == 499, result
    assert drop["stops"] == []
    assert manager.workers[MODEL] is new_worker
    assert not manager.is_busy(MODEL)
    assert_not_killed_line(caplog)


# --- the pieces ------------------------------------------------------------------------------------

def _abort_message():
    return sys.modules["rkllama.api.worker"].WORKER_TASK_ABORT_REQUEST


def test_the_key_defaults_to_1000_tokens():
    """The schema default (the source of the config keys), read by file path: the live config
    also reads the ini files and RKLLAMA_MODEL_PREFILL_DROP_KILL_MIN_TOKENS, which must not
    decide this test."""
    path = Path(__file__).parent / "src" / "rkllama" / "config" / "config_schema.py"
    spec = importlib.util.spec_from_file_location("_test_prefill_drop_kill_config_schema", str(path))
    schema = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(schema)
    field = schema.RKLLAMA_SCHEMA.sections["model"].fields["prefill_drop_kill_min_tokens"]
    assert int(field.default) == 1000


def test_a_drop_without_a_token_count_records_no_kill(sm):  # noqa: F811
    """The count is None for a request with images; embeddings, .gguf and RKNN requests never
    reach a drop point. A pipe without a worker would raise if the count were taken for long."""
    record = {}
    context = sm._prefill_drop.set(record)
    try:
        sm.note_prefill_drop(object(), None)
    finally:
        sm._prefill_drop.reset(context)
    assert record == {}


def test_a_drop_outside_a_request_records_nothing(sm):  # noqa: F811
    """A handler called without _with_loaded_model (as some tests do) has no record to fill."""
    assert sm._prefill_drop.get() is None
    sm.note_prefill_drop(object(), 10 ** 6)   # a pipe without a worker: it is never read


def test_requests_on_two_threads_keep_their_own_drop_record(sm, monkeypatch):  # noqa: F811
    """Two requests at the same time, each on its own Flask thread, both past the start of the
    decorator before either notes its drop: each kill gets its own request's worker and count.
    One record shared by the threads would hand both kills the same one."""
    real_get = sm.rkllama.config.get
    monkeypatch.setattr(sm.rkllama.config, "get", lambda section, key, *args, **kwargs:
                        str(KEY) if (section, key) == ("model", "prefill_drop_kill_min_tokens")
                        else real_get(section, key, *args, **kwargs))
    monkeypatch.setattr(sm.variables, "worker_manager_rkllm", types.SimpleNamespace(
        load_and_begin_request=lambda model_name, options, request_id=None: None,
        end_request=lambda model_name: None), raising=False)
    kills = {}
    monkeypatch.setattr(sm, "_kill_worker_after_prefill_drop", lambda manager, model_name, trace, record:
                        kills.setdefault(threading.current_thread().name, []).append(dict(record)))
    both_started = threading.Barrier(2, timeout=10)
    both_noted = threading.Barrier(2, timeout=10)

    @sm._with_loaded_model("chat")
    def handler(cls, model_name, pipe, tokens, _trace=None):
        both_started.wait()   # both requests have set their record
        sm.note_prefill_drop(pipe, tokens)
        both_noted.wait()     # both drops are noted before either request ends
        return "done"

    pipes = {"a": types.SimpleNamespace(worker=object()), "b": types.SimpleNamespace(worker=object())}
    tokens = {"a": KEY * 2, "b": KEY * 3}
    errors = []

    def run(name):
        try:
            assert handler(None, MODEL, pipes[name], tokens[name]) == "done"
        except BaseException as e:   # an assertion in a thread would be lost otherwise
            errors.append(e)
            both_started.abort()
            both_noted.abort()

    threads = [threading.Thread(target=run, args=(name,), name=name) for name in pipes]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert not any(thread.is_alive() for thread in threads)
    assert errors == []
    assert kills == {name: [{"worker": pipes[name].worker, "prompt_tokens": tokens[name], "min_tokens": KEY}]
                     for name in pipes}
