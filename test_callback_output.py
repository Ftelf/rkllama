import ctypes
import importlib.util
import logging
import re
import sys
import types

import pytest

from test_worker_pipe_guard import SRC, _install_fakes

MARKER = "secret-answer-text"


@pytest.fixture
def callback_mod(monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)
    _install_fakes()
    monkeypatch.setitem(sys.modules, "numpy", types.SimpleNamespace(array=list))
    spec = importlib.util.spec_from_file_location("rkllama.api.callback_real", str(SRC / "rkllama" / "api" / "callback.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _send(monkeypatch, callback_mod, status, result=None, null=False):
    """Calls callback_impl through its ctypes type, as the runtime does. ctypes gives an exception that
    leaves the callback only to sys.unraisablehook."""
    classes = sys.modules["rkllama.api.classes"]
    calls_back = classes.LLMResultCallback_type(callback_mod.callback_impl)
    escaped = []
    with monkeypatch.context() as patch:
        patch.setattr(sys, "unraisablehook", lambda info: escaped.append(info.exc_type))
        returned = calls_back(None if null else ctypes.pointer(result or classes.RKLLMResult()), None, status)
    assert (escaped, returned) == ([], 0)


def _assert_no_output(capfd):
    out, err = capfd.readouterr()
    assert (out, err) == ("", "")


def test_an_answer_reaches_the_worker_and_not_the_output(monkeypatch, callback_mod, capfd, caplog):
    classes = sys.modules["rkllama.api.classes"]
    first, second = MARKER.encode() + b"\xc3", b"\xa9"   # a token can end inside a character

    _send(monkeypatch, callback_mod, classes.LLMCallState.RKLLM_RUN_NORMAL, classes.RKLLMResult(text=first))
    _send(monkeypatch, callback_mod, classes.LLMCallState.RKLLM_RUN_NORMAL, classes.RKLLMResult(text=second))
    _send(monkeypatch, callback_mod, classes.LLMCallState.RKLLM_RUN_FINISH)

    assert "".join(callback_mod.global_text) == MARKER + "é"
    assert len(callback_mod.global_metrics) == 4
    assert callback_mod.run_error is None
    _assert_no_output(capfd)
    assert caplog.records == []


def test_an_empty_token_inside_a_character_loses_no_text(monkeypatch, callback_mod, capfd, caplog):
    classes = sys.modules["rkllama.api.classes"]

    for text in (b"\xc3", b"", b"\xa9"):
        _send(monkeypatch, callback_mod, classes.LLMCallState.RKLLM_RUN_NORMAL, classes.RKLLMResult(text=text))

    assert callback_mod.global_text == ["é"]
    _assert_no_output(capfd)
    assert caplog.records == []


@pytest.mark.parametrize("tokens, answer", [
    ([b"Hello", b"\xff", b" world"], "Hello\ufffd world"),
    ([b"Hi \xe4\xbd", b"\xa0 there"], "Hi 你 there"),
    ([b"end \xe4\xbd"], "end "),
    ([b"\xc3"], ""),
], ids=["invalid byte", "split character", "cut character", "only a cut character"])
def test_a_byte_that_does_not_decode_costs_only_its_character(monkeypatch, callback_mod, tokens, answer):
    classes = sys.modules["rkllama.api.classes"]

    for text in tokens:
        _send(monkeypatch, callback_mod, classes.LLMCallState.RKLLM_RUN_NORMAL, classes.RKLLMResult(text=text))
    _send(monkeypatch, callback_mod, classes.LLMCallState.RKLLM_RUN_FINISH)

    assert "".join(callback_mod.global_text) == answer
    assert "" not in callback_mod.global_text
    assert callback_mod.run_error is None


def test_a_token_without_a_result_keeps_the_bytes_of_the_character(monkeypatch, callback_mod):
    classes = sys.modules["rkllama.api.classes"]

    _send(monkeypatch, callback_mod, classes.LLMCallState.RKLLM_RUN_NORMAL, classes.RKLLMResult(text=b"\xc3"))
    _send(monkeypatch, callback_mod, classes.LLMCallState.RKLLM_RUN_NORMAL, null=True)
    _send(monkeypatch, callback_mod, classes.LLMCallState.RKLLM_RUN_NORMAL, classes.RKLLMResult(text=b"\xa9"))

    assert callback_mod.global_text == ["\u00e9"]
    assert callback_mod.run_error is None


def test_an_embedding_reaches_the_worker_and_not_the_output(monkeypatch, callback_mod, capfd, caplog):
    classes = sys.modules["rkllama.api.classes"]
    states = (ctypes.c_float * 4)(1, 2, 3, 4)
    layer = classes.RKLLMResultLastHiddenLayer(
        hidden_states=ctypes.cast(states, ctypes.POINTER(ctypes.c_float)), embd_size=2, num_tokens=2)

    _send(monkeypatch, callback_mod, classes.LLMCallState.RKLLM_RUN_NORMAL, classes.RKLLMResult(last_hidden_layer=layer))

    assert [entry["embedding"] for entry in callback_mod.last_embeddings] == [[3.0, 4.0]]
    _assert_no_output(capfd)
    assert caplog.records == []


def test_a_runtime_error_is_one_error_line_of_the_logger(monkeypatch, callback_mod, capfd, caplog):
    classes = sys.modules["rkllama.api.classes"]

    _send(monkeypatch, callback_mod, classes.LLMCallState.RKLLM_RUN_ERROR)

    assert [(r.name, r.levelno) for r in caplog.records] == [("rkllama.callback", logging.ERROR)]
    assert "RKLLM_RUN_ERROR" in caplog.text
    _assert_no_output(capfd)


def test_a_finish_without_a_result_is_one_error_line(monkeypatch, callback_mod, capfd, caplog):
    classes = sys.modules["rkllama.api.classes"]

    _send(monkeypatch, callback_mod, classes.LLMCallState.RKLLM_RUN_FINISH, null=True)

    assert [(r.name, r.levelno) for r in caplog.records] == [("rkllama.callback", logging.ERROR)]
    assert re.search(r"ValueError at line \d+", caplog.text)
    assert callback_mod.run_error
    _assert_no_output(capfd)


def test_an_exception_is_one_error_line_without_the_answer(monkeypatch, callback_mod, capfd, caplog):
    classes = sys.modules["rkllama.api.classes"]

    class FailingList(list):
        def append(self, text):
            raise ValueError(f"cannot append {text}")

    callback_mod.global_text = FailingList()

    _send(monkeypatch, callback_mod, classes.LLMCallState.RKLLM_RUN_NORMAL, classes.RKLLMResult(text=MARKER.encode()))

    assert [(r.name, r.levelno) for r in caplog.records] == [("rkllama.callback", logging.ERROR)]
    assert re.search(r"ValueError at line \d+", caplog.text)
    assert MARKER not in caplog.text + callback_mod.run_error
    _assert_no_output(capfd)
