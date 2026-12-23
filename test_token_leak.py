import multiprocessing
import sys
import threading
import types

from test_worker_pipe_guard import _install_fakes, _load_worker_module


class _RunInsideJoinThread:
    """Stands in for threading.Thread in run_rkllm_worker. join() runs the target, so each token comes
    after the worker looked for tokens and before the thread ends. A real model thread does this
    only sometimes."""

    def __init__(self, target=None, args=(), kwargs=None, **_):
        self._target, self._args, self._kwargs = target, args, kwargs or {}
        self._done = False

    def start(self):
        pass

    def join(self, timeout=None):
        if not self._done:
            self._done = True
            self._target(*self._args, **self._kwargs)

    def is_alive(self):
        return not self._done


def _worker_with_late_tokens(monkeypatch, answers):
    FakeRKLLM = _install_fakes()
    worker_mod = _load_worker_module()
    callback = sys.modules["rkllama.api.callback"]
    pending = list(answers)

    def run(self, *args):
        tokens = pending.pop(0)
        callback.global_text.extend(tokens)
        callback.global_metrics[:] = [3, len(tokens), 0.1, 0.2]

    monkeypatch.setattr(FakeRKLLM, "run", run)
    fake_threading = types.SimpleNamespace(**{name: getattr(threading, name) for name in dir(threading) if not name.startswith("__")})
    fake_threading.Thread = _RunInsideJoinThread
    monkeypatch.setattr(worker_mod, "threading", fake_threading)
    return worker_mod, callback


def _run_inferences(worker_mod, n_requests):
    task_queue = multiprocessing.Queue()
    parents = []
    for _ in range(n_requests):
        parent, child = multiprocessing.Pipe()
        parents.append(parent)
        task_queue.put((child, worker_mod.WORKER_TASK_INFERENCE, "m", "t", ([1, 2, 3], None), {}))
    _, unload_child = multiprocessing.Pipe()
    task_queue.put((unload_child, worker_mod.WORKER_TASK_UNLOAD_MODEL, None, None, None, None))
    worker_mod.run_rkllm_worker("fake-model", task_queue, multiprocessing.Queue(),
                                model_path="unused", model_dir="unused")

    texts = []
    for parent in parents:
        received = []
        while parent.poll(2):
            message = parent.recv()
            if isinstance(message, tuple) and message and message[0] == worker_mod.WORKER_TASK_FINISHED:
                break
            assert worker_mod.worker_error_message(message) is None, message
            received.append(message)
        else:
            raise AssertionError(f"no WORKER_TASK_FINISHED after {received!r}")
        texts.append("".join(received))
    return texts


def test_tokens_appended_after_the_last_drain_reach_their_own_answer(monkeypatch):
    worker_mod, callback = _worker_with_late_tokens(monkeypatch, [["Hello", " Name"]])
    assert _run_inferences(worker_mod, 1) == ["Hello Name"]
    assert callback.global_text == [], "a token stayed behind for the next request"


def test_a_cut_answer_leaves_no_token_for_the_next_request(monkeypatch):
    worker_mod, _ = _worker_with_late_tokens(monkeypatch, [["Hello", " Name"], ["The capital", " is Paris."]])
    assert _run_inferences(worker_mod, 2) == ["Hello Name", "The capital is Paris."]


def test_tokens_left_from_an_earlier_run_are_not_sent(monkeypatch):
    worker_mod, callback = _worker_with_late_tokens(monkeypatch, [["The capital", " is Paris."]])
    callback.global_text[:] = [" stale"]   # an aborted or failed run can leave tokens there
    assert _run_inferences(worker_mod, 1) == ["The capital is Paris."]
