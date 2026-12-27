"""Failures that the RKLLM runtime reports, through the real worker loop, rkllm.py and callback.py. The
functions of librkllmrt.so and numpy are fakes."""
import ctypes
import importlib.util
import logging
import multiprocessing
import queue
import sys
import threading
import types

import pytest

from test_client_drop import READ_TIMEOUT, _read_answer, _recv
from test_rkllm_domain_id import _real_rkllm_module
from test_worker_pipe_guard import SRC, _load_worker_module

MODEL = "fake-model"

# What a fake run reports, next to tokens as bytes
FINISH, NULL_FINISH, ERROR, EXCEPTION, VECTOR, WAIT_FOR_ABORT = (
    "finish", "finish with NULL", "error", "exception in the callback", "vector", "wait for abort")
GOOD_ANSWER = [b"good", FINISH]


class _Env:
    def __init__(self, monkeypatch, tmp_path):
        # numpy can be missing off-device
        monkeypatch.setitem(sys.modules, "numpy", types.SimpleNamespace(array=list, float32="float32"))
        rkllm_mod = _real_rkllm_module(monkeypatch)
        self.worker_mod = _load_worker_module()
        spec = importlib.util.spec_from_file_location("rkllama.api.callback", str(SRC / "rkllama" / "api" / "callback.py"))
        self.callback_mod = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, "rkllama.api.callback", self.callback_mod)
        spec.loader.exec_module(self.callback_mod)
        self.classes = sys.modules["rkllama.api.classes"]
        monkeypatch.setattr(sys.modules["rkllama.api.rkllm"], "RKLLM", rkllm_mod.RKLLM)
        # The results of the next calls of a function. A call without an entry returns 0
        self.results = {}
        self.calls = []
        self.runs = []
        self.model_dir = tmp_path / MODEL
        self.model_dir.mkdir()
        self.tasks = queue.Queue()
        self.worker_thread = None
        self._report = None
        self._abort = threading.Event()
        names = ("rkllm_init", "rkllm_run", "rkllm_set_chat_template", "rkllm_set_function_tools", "rkllm_destroy",
                 "rkllm_clear_kv_cache", "rkllm_abort", "rkllm_load_prompt_cache")
        monkeypatch.setattr(rkllm_mod, "rkllm_lib", types.SimpleNamespace(**{n: self._function(n) for n in names}))

    def _function(self, name):
        def call(*args):
            self.calls.append(name)
            if name == "rkllm_init":
                self._report = args[2]._obj.result_callback
            elif name == "rkllm_abort":
                self._abort.set()
            elif name == "rkllm_run":
                self._run(self.runs.pop(0))
            results = self.results.get(name)
            return results.pop(0) if results else 0
        return call

    def _run(self, events):
        state = self.classes.LLMCallState
        result = self.classes.RKLLMResult()
        for event in events:
            if event == FINISH:
                self._report(ctypes.pointer(result), None, state.RKLLM_RUN_FINISH)
            elif event == NULL_FINISH:
                self._report(None, None, state.RKLLM_RUN_FINISH)
            elif event == ERROR:
                self._report(None, None, state.RKLLM_RUN_ERROR)
            elif event == WAIT_FOR_ABORT:
                assert self._abort.wait(READ_TIMEOUT)
            elif event == VECTOR:
                values = (ctypes.c_float * 6)(1, 2, 3, 4, 5, 6)
                layer = self.classes.RKLLMResultLastHiddenLayer(
                    hidden_states=ctypes.cast(values, ctypes.POINTER(ctypes.c_float)), embd_size=2, num_tokens=3)
                self._report(ctypes.pointer(self.classes.RKLLMResult(last_hidden_layer=layer)), None, state.RKLLM_RUN_NORMAL)
            elif event == EXCEPTION:
                global_text, self.callback_mod.global_text = self.callback_mod.global_text, None
                self._report(ctypes.pointer(self.classes.RKLLMResult(text=b"secret")), None, state.RKLLM_RUN_NORMAL)
                self.callback_mod.global_text = global_text
            else:
                self._report(ctypes.pointer(self.classes.RKLLMResult(text=event)), None, state.RKLLM_RUN_NORMAL)

    def _request(self, task, mode, input_type, model_input):
        parent_conn, child_conn = multiprocessing.Pipe()
        self.tasks.put((child_conn, task, mode, input_type, model_input, {}))
        return parent_conn

    def chat(self):
        return self._request(self.worker_mod.WORKER_TASK_INFERENCE, self.classes.RKLLMInferMode.RKLLM_INFER_GENERATE,
                             self.classes.RKLLMInputType.RKLLM_INPUT_TOKEN, ([1, 2, 3], None))

    def image_chat(self):
        array = types.SimpleNamespace(ctypes=types.SimpleNamespace(data_as=lambda pointer_type: pointer_type()))
        image = types.SimpleNamespace(flatten=lambda: types.SimpleNamespace(astype=lambda dtype: array))
        return self._request(self.worker_mod.WORKER_TASK_INFERENCE, self.classes.RKLLMInferMode.RKLLM_INFER_GENERATE,
                             self.classes.RKLLMInputType.RKLLM_INPUT_MULTIMODAL,
                             ("<image>describe", image, 196, 448, 448, 1, None, 0, 0, 0, 0, None))

    def embed(self):
        return self._request(self.worker_mod.WORKER_TASK_EMBEDDING,
                             self.classes.RKLLMInferMode.RKLLM_INFER_GET_LAST_HIDDEN_LAYER,
                             self.classes.RKLLMInputType.RKLLM_INPUT_PROMPT, ("text", None))

    def start(self, options=None):
        """The worker ends after the tasks that are queued now."""
        self.tasks.put((None, self.worker_mod.WORKER_TASK_UNLOAD_MODEL, None, None, None, None))
        self.worker_thread = threading.Thread(
            target=self.worker_mod.run_rkllm_worker,
            args=(MODEL, self.tasks, queue.Queue(), str(self.model_dir / "m.rkllm"), str(self.model_dir), options or {}),
            daemon=True)
        self.worker_thread.start()

    def join(self):
        self.worker_thread.join(READ_TIMEOUT)
        assert not self.worker_thread.is_alive(), "the worker did not exit after the unload task"

    def error(self, message):
        reason = self.worker_mod.worker_error_message(message)
        assert reason is not None, f"no error report: {message}"
        return reason


@pytest.fixture
def env(monkeypatch, tmp_path, caplog):
    caplog.set_level(logging.INFO)
    env = _Env(monkeypatch, tmp_path)
    yield env
    env._abort.set()
    env.join()


def _warnings(caplog):
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


def _assert_good_answer(env, conn):
    messages = _read_answer(env, conn)
    assert messages[0] == "good" and messages[-1][0] == env.worker_mod.WORKER_TASK_FINISHED, messages


@pytest.mark.parametrize("result", [-1, 1])
@pytest.mark.parametrize("kind", ["image", "embedding"])
def test_a_template_that_the_runtime_does_not_empty_stops_the_request(env, caplog, kind, result):
    (env.model_dir / "vision.rknn").write_bytes(b"")
    env.results["rkllm_set_chat_template"] = [result]
    env.runs = [GOOD_ANSWER if kind == "image" else [VECTOR]]
    send = env.image_chat if kind == "image" else env.embed
    failed, good = send(), send()
    env.start()

    assert f"rkllm_set_chat_template returned {result}" in env.error(_recv(failed))
    if kind == "image":
        _assert_good_answer(env, good)
    else:
        assert _recv(good)["embedding"] == [5.0, 6.0]
    env.join()
    assert env.calls.count("rkllm_run") == 1
    [warning] = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert f"rkllm_set_chat_template returned {result}" in warning and MODEL in warning


@pytest.mark.parametrize("result", [0, -1, 1])
def test_only_a_template_that_fails_at_the_load_is_one_warning(env, caplog, result):
    env.results["rkllm_set_chat_template"] = [result]
    env.runs = [GOOD_ANSWER]
    answer = env.chat()
    env.start({"system_prompt": "secret", "prompt_prefix": "", "prompt_postfix": ""})

    _assert_good_answer(env, answer)
    env.join()
    assert env.calls.count("rkllm_set_chat_template") == 1
    warnings = _warnings(caplog)
    assert len(warnings) == (1 if result else 0), warnings
    assert all(f"rkllm_set_chat_template returned {result}" in w and MODEL in w for w in warnings), warnings
    assert "secret" not in caplog.text


@pytest.mark.parametrize("events, reason", [
    ([b"a", ERROR, FINISH], "RKLLM_RUN_ERROR"),
    ([b"a", ERROR, NULL_FINISH], "RKLLM_RUN_ERROR"),
    ([b"a", EXCEPTION, ERROR, FINISH], "RKLLM_RUN_ERROR"),
    ([b"a", EXCEPTION, FINISH], "failed to process a result"),
    ([b"a", NULL_FINISH], "failed to process a result"),
], ids=["error-finish", "error-null-finish", "exception-error", "exception-finish", "null-finish"])
def test_a_failed_run_is_an_error_and_the_next_one_answers(env, caplog, events, reason):
    env.runs = [events, GOOD_ANSWER]
    failed, good = env.chat(), env.chat()
    env.start()

    assert reason in env.error(_read_answer(env, failed)[-1])
    _assert_good_answer(env, good)
    env.join()
    assert "secret" not in caplog.text


def test_an_error_code_of_rkllm_run_does_not_hide_the_runtime_error(env):
    env.runs = [[ERROR]]
    env.results["rkllm_run"] = [-1]
    failed = env.chat()
    env.start()

    reason = env.error(_recv(failed))
    assert "RKLLM_RUN_ERROR" in reason and "rkllm_run returned -1" in reason


def test_a_failed_embedding_sends_no_vector_and_the_next_one_does(env):
    env.runs = [[VECTOR, ERROR], [VECTOR]]
    failed, good = env.embed(), env.embed()
    env.start()

    assert "RKLLM_RUN_ERROR" in env.error(_recv(failed))
    assert _recv(good)["embedding"] == [5.0, 6.0]


def test_a_reset_run_with_a_runtime_error_does_not_fail_the_next_answer(env):
    # The chat has as many tokens as the embedding, so the worker makes a reset run between them
    env.runs = [[VECTOR], [ERROR], GOOD_ANSWER]
    embedding, chat = env.embed(), env.chat()
    env.start()

    assert _recv(embedding)["num_tokens"] == 3
    _assert_good_answer(env, chat)
    env.join()
    assert env.calls.count("rkllm_run") == 3


def test_exceptions_in_the_callback_are_one_line_for_each_run(env, caplog):
    # The second run is the reset run of the worker after the failed embedding
    env.runs = [[EXCEPTION, EXCEPTION], [EXCEPTION, EXCEPTION], GOOD_ANSWER]
    embedding, chat = env.embed(), env.chat()
    env.start()

    env.error(_recv(embedding))
    _assert_good_answer(env, chat)
    env.join()
    lines = [r.getMessage() for r in caplog.records if r.name == "rkllama.callback"]
    assert len(lines) == 2, lines


def test_an_aborted_run_with_a_runtime_error_ends_as_aborted(env):
    env.runs = [[ERROR, b"a", WAIT_FOR_ABORT], GOOD_ANSWER]
    aborted, good = env.chat(), env.chat()
    env.start()

    assert _recv(aborted) == "a"
    aborted.send(env.worker_mod.WORKER_TASK_ABORT_REQUEST)
    assert _recv(aborted) == (env.worker_mod.WORKER_TASK_FINISHED, 0, 0, 0, 0)
    _assert_good_answer(env, good)


@pytest.mark.parametrize("result", [0, -1, 1])
def test_each_failed_clear_abort_and_destroy_is_one_warning(env, caplog, result):
    functions = {"rkllm_clear_kv_cache": 5, "rkllm_abort": 1, "rkllm_destroy": 1}
    env.results = {function: [result] * calls for function, calls in functions.items()}
    # The chat has as many tokens as the embedding, so the worker makes a reset run between them
    env.runs = [[VECTOR], [VECTOR], [b"a", WAIT_FOR_ABORT, FINISH]]
    embedding, aborted = env.embed(), env.chat()
    env.tasks.put((None, env.worker_mod.WORKER_TASK_CLEAR_CACHE, None, None, None, None))
    env.start()

    assert _recv(embedding)["num_tokens"] == 3
    assert _recv(aborted) == "a"
    aborted.send(env.worker_mod.WORKER_TASK_ABORT_REQUEST)
    assert _recv(aborted) == (env.worker_mod.WORKER_TASK_FINISHED, 0, 0, 0, 0)
    env.join()

    assert {function: env.calls.count(function) for function in functions} == functions
    warnings = _warnings(caplog)
    assert len(warnings) == (sum(functions.values()) if result else 0), warnings
    for function, calls in functions.items():
        matching = [w for w in warnings if f"{function} returned {result}" in w and MODEL in w]
        assert len(matching) == (calls if result else 0), warnings
