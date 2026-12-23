import json

import pytest

from test_gguf_proxy_busy import FakeManager, FakeRequest, _load_server

LOADED_CTX = 2048  # not one of the fixed values that show_model_info has for some families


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
    monkeypatch.setattr(server, "request", FakeRequest("/api/show", {"model": model_name}))

    response, status = server.show_model_info()

    assert status == 200
    return json.loads(response.response)["model_info"]


# The name selects the family. Each of these families has a fixed context length in show_model_info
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
