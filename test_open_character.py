"""The runtime keeps the bytes of a character that the end of a run cuts, and the next answer then loses
its start. The fake runtime has the rule of librkllmrt.so 1.3.1 for the text of a token."""
import ctypes
import multiprocessing
import sys
import threading

import pytest

from test_client_drop import READ_TIMEOUT, _load_real_callback, _read_answer, _recv, _start_worker, env

CRAB = [b"\xf0\x9f", b"\xa6", b"\x80", b" ok"]
CRAB_ANSWER = ["\U0001f980", " ok"]
ERROR = "the runtime reports an error"
EXCEPTION = "the call raises"
REJECTED = "rkllm_run returned -1"


def _is_whole(data):
    try:
        data.decode()
        return True
    except UnicodeDecodeError:
        return False


class _Runtime:
    """model_input of a request is (tokens, how the run ends). An extra run gives ``extra_token``, or fails
    if that is ERROR, EXCEPTION or REJECTED."""

    def __init__(self, callback_mod, classes, extra_token):
        self.callback_mod, self.classes, self.extra_token = callback_mod, classes, extra_token
        self.runs_started = 0
        self.last_run_error = None
        self.buffer = b""
        self.aborted = threading.Event()
        self.partial_sent = threading.Event()
        self.calls = []

    def _report(self, status, text=None):
        result = self.classes.RKLLMResult(text=text)
        self.callback_mod.callback_impl(ctypes.pointer(result), None, status)

    def _generate(self, token):
        if not _is_whole(token) and not _is_whole(self.buffer):
            self.buffer += token
        else:
            self.buffer = token
        if _is_whole(self.buffer):
            self._report(self.classes.LLMCallState.RKLLM_RUN_NORMAL, self.buffer)
        else:
            self._report(self.classes.LLMCallState.RKLLM_RUN_WAITING)

    def run(self, mode, input_type, model_input, options):
        self.runs_started += 1
        self.last_run_error = None
        self.aborted.clear()
        if mode == self.classes.RKLLMInferMode.RKLLM_INFER_GET_LAST_HIDDEN_LAYER:
            self.calls.append("embedding")
            self.callback_mod.last_embeddings.append({"num_tokens": len(model_input[0])})
            return
        if mode == self.classes.RKLLMInferMode.RKLLM_INFER_GENERATE:
            self.calls.append("extra")
            # None: no prompt-cache file
            assert model_input == ([0, 0], None) and options == {"max_new_tokens": 1, "top_k": 1}
            tokens, ending = ([], self.extra_token) if isinstance(self.extra_token, str) else ([self.extra_token], "token limit")
        else:
            self.calls.append("run")
            tokens, ending = model_input
        for token in tokens:
            self._generate(token)
        if ending == EXCEPTION:
            raise RuntimeError("the extra run failed")
        if ending == REJECTED:
            self.last_run_error = REJECTED
        elif ending == ERROR:
            self._report(self.classes.LLMCallState.RKLLM_RUN_ERROR)
        elif ending == "token limit":
            self._report(self.classes.LLMCallState.RKLLM_RUN_FINISH)
        else:
            self.partial_sent.set()
            self.aborted.wait(READ_TIMEOUT)

    def abort(self):
        self.aborted.set()

    def clear_cache(self):
        self.calls.append("clear")

    def release(self):
        self.calls.append("release")


def _request(env, task, mode, model_input):
    parent_conn, child_conn = multiprocessing.Pipe()
    input_type = sys.modules["rkllama.api.classes"].RKLLMInputType.RKLLM_INPUT_TOKEN
    env.tasks.put((child_conn, task, mode, input_type, model_input, {}))
    return parent_conn


def _inference(env, tokens, ending):
    return _request(env, env.worker_mod.WORKER_TASK_INFERENCE, "mode", (tokens, ending))


def _answers_after_a_cut_run(env, monkeypatch, ending, extra_token, embedding_between=False):
    """The texts of two requests that follow a run which ends inside a character."""
    callback_mod = _load_real_callback(monkeypatch)
    classes = sys.modules["rkllama.api.classes"]
    runtime = _Runtime(callback_mod, classes, extra_token)
    monkeypatch.setattr(sys.modules["rkllama.api.rkllm"], "RKLLM", lambda *args, **kwargs: runtime)
    cut = _inference(env, [b"Hi ", b"\xf0\x9f"], ending)
    if embedding_between:
        embedding = _request(env, env.worker_mod.WORKER_TASK_EMBEDDING,
                             classes.RKLLMInferMode.RKLLM_INFER_GET_LAST_HIDDEN_LAYER, ([1, 2], None))
    second = _inference(env, CRAB, "token limit")
    third = _inference(env, CRAB, "token limit")
    _start_worker(env)
    assert _recv(cut) == "Hi "
    if ending in ("abort", "client gone"):
        assert runtime.partial_sent.wait(READ_TIMEOUT)
    if ending == "abort":
        cut.send(env.worker_mod.WORKER_TASK_ABORT_REQUEST)
    if ending == "client gone":
        cut.close()
    else:
        _read_answer(env, cut)
    if embedding_between:
        assert _recv(embedding) == {"num_tokens": 2}
    answers = [_read_answer(env, conn) for conn in (second, third)]
    env.worker_thread.join(READ_TIMEOUT)
    assert [answer[-1][0] for answer in answers] == [env.worker_mod.WORKER_TASK_FINISHED] * 2, answers
    # One extra run, directly after the cut run, and none after the clean end of the second and third run
    runs = [call for call in runtime.calls if call != "clear"]
    assert runs == ["run", "extra", *["embedding"] * embedding_between, "run", "run", "release"]
    extra = runtime.calls.index("extra")
    assert runtime.calls[extra - 1:extra + 2] == ["clear", "extra", "clear"]
    return [answer[:-1] for answer in answers]


@pytest.mark.parametrize("ending", ["token limit", "abort", "client gone", ERROR])
def test_an_answer_after_a_cut_character_keeps_its_start(env, monkeypatch, caplog, ending):
    assert _answers_after_a_cut_run(env, monkeypatch, ending, b"!") == [CRAB_ANSWER, CRAB_ANSWER]
    assert "still holds a part of a character" not in caplog.text


def test_the_extra_run_is_before_an_embedding_that_waits(env, monkeypatch):
    answers = _answers_after_a_cut_run(env, monkeypatch, "token limit", b"!", embedding_between=True)
    assert answers == [CRAB_ANSWER, CRAB_ANSWER]


@pytest.mark.parametrize("ending, extra_token, reason", [
    ("token limit", b"\xf0\x9f", "so the next answer can lose its start: the extra run gave no whole character"),
    (ERROR, b"\xf0\x9f", "so the next answer can lose its start: the extra run gave no whole character"),
    ("token limit", ERROR, "so the next answer can lose its start: The RKLLM runtime reported an error for this run (RKLLM_RUN_ERROR)."),
    ("token limit", REJECTED, f"so the next answer can lose its start: {REJECTED}"),
    ("token limit", EXCEPTION, "the extra run failed"),
])
def test_a_failed_extra_run_is_logged_once_and_reaches_no_client(env, monkeypatch, caplog, ending, extra_token, reason):
    assert _answers_after_a_cut_run(env, monkeypatch, ending, extra_token) == [[" ok"], CRAB_ANSWER]
    lines = [record.getMessage() for record in caplog.records
             if "lose its start" in record.getMessage() or "Failed executing" in record.getMessage()]
    assert len(lines) == 1 and lines[0].endswith(reason), lines
