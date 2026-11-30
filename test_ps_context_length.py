"""
Off-device tests for the context length /api/ps and /current_models report (issue #59).

Only an RKLLM load sets WorkerModelInfo.num_ctx; GGUF and RKNN workers keep None.
The pinned Ollama spec types Ps.context_length as an integer and does not require it,
so an unknown context is left out instead of sent as null.

The REAL server.py is loaded with the stubbed-import harness of test_gguf_proxy_busy.py;
loaded workers are entries in the fake manager's `workers`.
"""
import datetime
import json
import types

import pytest

from test_gguf_proxy_busy import FakeManager, _load_server


@pytest.fixture
def manager():
    return FakeManager()


@pytest.fixture
def server(monkeypatch, tmp_path, manager):
    mod = _load_server(monkeypatch, tmp_path, manager)
    monkeypatch.setattr(mod, "extract_model_details", lambda model_file: {})
    return mod


def _load(manager, tmp_path, model_name, model_file, num_ctx):
    if model_file:
        model_dir = tmp_path / model_name
        model_dir.mkdir()
        (model_dir / model_file).write_bytes(b"\0" * 16)
    now = datetime.datetime(2026, 11, 30, 12, 0, 0)
    manager.workers[model_name] = types.SimpleNamespace(worker_model_info=types.SimpleNamespace(
        size=16, expires_at=now, loaded_at=now, last_call=now, num_ctx=num_ctx,
        base_domain_id=[1], loaded_by="test"))


def _running(server):
    response, status = server.get_current_models()
    assert status == 200
    return {entry["name"]: entry for entry in json.loads(response.response)["models"]}


@pytest.mark.parametrize("model_name, model_file", [("gguf-model", "model-q4_0.gguf"), ("piper-tts", None)])
def test_unknown_context_length_is_left_out(server, manager, tmp_path, model_name, model_file):
    """GGUF (a .gguf file) and RKNN (no .rkllm/.gguf file) workers have num_ctx None."""
    _load(manager, tmp_path, model_name, model_file, num_ctx=None)

    entry = _running(server)[model_name]

    assert "context_length" not in entry


def test_rkllm_entry_reports_its_loaded_context(server, manager, tmp_path):
    _load(manager, tmp_path, "rkllm-model", "model.rkllm", num_ctx=4096)

    entry = _running(server)["rkllm-model"]

    assert entry["context_length"] == 4096
