"""
Off-device tests for the context length /api/show reports (issue #58).

rkllama passes no context to llama-server, so for a GGUF model it does not know the
context the server runs with: model_info must carry no "<family>.context_length"
then, neither the Modelfile / default value nor a per-family constant (qwen2 32768,
llama 4096, mistral 8192). An .rkllm model keeps reporting the context it loads with.

The REAL server.py is loaded with the stubbed-import harness of test_gguf_proxy_busy.py;
the model folders live in tmp_path (the harness's models dir).
"""
import json
import types

import pytest

from test_gguf_proxy_busy import FakeManager, _load_server

LOADED_CTX = 2048  # differs from every per-family constant


@pytest.fixture
def server(monkeypatch, tmp_path):
    mod = _load_server(monkeypatch, tmp_path, FakeManager())
    monkeypatch.setattr(mod, "find_rkllm_model_name", lambda model_dir: None)
    monkeypatch.setattr(mod, "extract_model_details", lambda model_file: {})
    monkeypatch.setattr(mod, "modelfile_context_length", lambda model_name, models_dir: LOADED_CTX)
    return mod


def _show(server, monkeypatch, tmp_path, model_name, model_file, modelfile=None):
    model_dir = tmp_path / model_name
    model_dir.mkdir()
    (model_dir / model_file).write_bytes(b"\0" * 16)
    if modelfile is not None:
        (model_dir / "Modelfile").write_text(modelfile)
    body = json.dumps({"model": model_name}).encode()
    monkeypatch.setattr(server, "request", types.SimpleNamespace(get_data=lambda: body))

    response, status = server.show_model_info()

    assert status == 200
    return json.loads(response.response)["model_info"]


@pytest.mark.parametrize("model_name", ["plain-model", "Qwen2.5-3B", "Mistral-7B", "Llama-3-8B"])
def test_gguf_model_reports_no_context_length(server, monkeypatch, tmp_path, model_name):
    model_info = _show(server, monkeypatch, tmp_path, model_name, "model-q4_0.gguf")

    assert [key for key in model_info if key.endswith(".context_length")] == []


def test_gguf_model_with_num_ctx_in_modelfile_reports_no_context_length(server, monkeypatch, tmp_path):
    model_info = _show(server, monkeypatch, tmp_path, "Qwen2.5-3B", "model-q4_0.gguf",
                       modelfile='FROM="model-q4_0.gguf"\nNUM_CTX=8192\n')

    assert [key for key in model_info if key.endswith(".context_length")] == []


@pytest.mark.parametrize("model_name, family", [("plain-model", "llama"), ("Qwen2.5-3B", "qwen2")])
def test_rkllm_model_reports_the_context_it_loads_with(server, monkeypatch, tmp_path, model_name, family):
    model_info = _show(server, monkeypatch, tmp_path, model_name, "model.rkllm")

    assert model_info[f"{family}.context_length"] == LOADED_CTX
