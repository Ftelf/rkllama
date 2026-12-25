import ctypes
import importlib.util
import sys
import types

import pytest

from test_worker_pipe_guard import SRC, _install_fakes


def _real_rkllm_module(monkeypatch):
    _install_fakes()
    try:
        import numpy  # the constructor does not use it
    except ImportError:
        monkeypatch.setitem(sys.modules, "numpy", types.ModuleType("numpy"))
    spec = importlib.util.spec_from_file_location("rkllama.api.rkllm_real", str(SRC / "rkllama" / "api" / "rkllm.py"))
    rkllm_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rkllm_mod)
    return rkllm_mod


def _load_model(monkeypatch, tmp_path, options, base_domain_id=0):
    """Runs the real RKLLM.__init__ and returns the RKLLMParam that rkllm_init received."""
    rkllm_mod = _real_rkllm_module(monkeypatch)
    classes = sys.modules["rkllama.api.classes"]
    received = []

    def fake_rkllm_init(handle, param, callback):
        # _obj is the structure behind ctypes.byref(). The copy keeps the values of the time of the call
        received.append(classes.RKLLMParam.from_buffer_copy(param._obj))
        return 0

    monkeypatch.setattr(rkllm_mod, "rkllm_lib", types.SimpleNamespace(
        rkllm_init=fake_rkllm_init,
        **{name: (lambda *args: 0) for name in (
            "rkllm_run", "rkllm_set_chat_template", "rkllm_set_function_tools", "rkllm_destroy",
            "rkllm_clear_kv_cache", "rkllm_abort", "rkllm_load_prompt_cache")},
    ))
    rkllm_mod.RKLLM(classes.LLMResultCallback_type(lambda *args: 0), "m.rkllm", str(tmp_path), options,
                    base_domain_id=base_domain_id)
    [param] = received
    return param


def test_rkllm_init_passes_base_domain_id_to_the_runtime(monkeypatch, tmp_path):
    assert _load_model(monkeypatch, tmp_path, {}, base_domain_id=3).extend_param.base_domain_id == 3


@pytest.mark.parametrize("options, expected", [
    ({"top_k": "7"}, 7),
    ({"top_k": "40.0"}, 40),    # a request can send a float
])
def test_rkllm_init_passes_top_k_as_int32(monkeypatch, tmp_path, options, expected):
    param = _load_model(monkeypatch, tmp_path, options)
    # rkllm.h, RKLLMParam: a pointer and two int32_t stand before int32_t top_k
    assert ctypes.c_int32.from_buffer(param, 16).value == expected
