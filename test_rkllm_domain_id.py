import importlib.util
import sys
import types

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


def test_rkllm_init_passes_base_domain_id_to_the_runtime(monkeypatch, tmp_path):
    rkllm_mod = _real_rkllm_module(monkeypatch)
    classes = sys.modules["rkllama.api.classes"]

    init_domains = []

    def fake_rkllm_init(handle, param, callback):
        # _obj is the structure behind ctypes.byref()
        init_domains.append(param._obj.extend_param.base_domain_id)
        return 0

    monkeypatch.setattr(rkllm_mod, "rkllm_lib", types.SimpleNamespace(
        rkllm_init=fake_rkllm_init,
        **{name: (lambda *args: 0) for name in (
            "rkllm_run", "rkllm_set_chat_template", "rkllm_set_function_tools", "rkllm_destroy",
            "rkllm_clear_kv_cache", "rkllm_abort", "rkllm_load_prompt_cache")},
    ))

    # Domain 3, because 1 is the default of the constructor and can hide a value that got lost
    model = rkllm_mod.RKLLM(classes.LLMResultCallback_type(lambda *args: 0), "m.rkllm", str(tmp_path), {},
                            base_domain_id=3)

    assert init_domains == [3], f"rkllm_init saw base_domain_id {init_domains}, not 3"
    assert model.rkllm_param.extend_param.base_domain_id == 3
