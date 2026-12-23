import datetime
import json
import time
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


# piper-tts stands for an RKNN model, which has no .rkllm or .gguf file
@pytest.mark.parametrize("model_name, model_file", [("gguf-model", "model-q4_0.gguf"), ("piper-tts", None)])
def test_unknown_context_length_is_left_out(server, manager, tmp_path, model_name, model_file):
    _load(manager, tmp_path, model_name, model_file, num_ctx=None)

    entry = _running(server)[model_name]

    assert "context_length" not in entry


def test_rkllm_entry_reports_its_loaded_context(server, manager, tmp_path):
    _load(manager, tmp_path, "rkllm-model", "model.rkllm", num_ctx=4096)

    entry = _running(server)["rkllm-model"]

    assert entry["context_length"] == 4096


@pytest.fixture(params=[("Europe/Prague", "+02:00"), ("America/New_York", "-04:00")], ids=["Prague", "New_York"])
def summer_offset(request, monkeypatch):
    zone, offset = request.param
    with monkeypatch.context() as patch:
        patch.setenv("TZ", zone)
        time.tzset()
        yield offset
    time.tzset()


@pytest.mark.parametrize("field", ["expires_at", "loaded_at", "last_call"])
def test_times_are_local_with_their_offset(server, manager, tmp_path, summer_offset, field):
    _load(manager, tmp_path, "rkllm-model", "model.rkllm", num_ctx=4096)
    local_time = datetime.datetime(2026, 7, 1, 12, 30, 5, 250000)
    setattr(manager.workers["rkllm-model"].worker_model_info, field, local_time)

    text = _running(server)["rkllm-model"][field]

    assert text == "2026-07-01T12:30:05.250" + summer_offset


@pytest.mark.parametrize("model_name, model_file", [("rkllm-model", "model.rkllm"), ("gguf-model", "model-q4_0.gguf"),
                                                    ("piper-tts", None)])
def test_size_vram_is_the_size(server, manager, tmp_path, model_name, model_file):
    _load(manager, tmp_path, model_name, model_file, num_ctx=None)

    entry = _running(server)[model_name]

    assert entry["size_vram"] == entry["size"] == 16


def test_an_rknn_entry_has_text_for_its_unknown_values(server, manager, tmp_path):
    _load(manager, tmp_path, "piper-tts", None, num_ctx=None)

    entry = _running(server)["piper-tts"]

    assert entry["digest"] == ""
    assert entry["details"]["parameter_size"] == "Unknown"
    assert entry["details"]["quantization_level"] == "Unknown"
