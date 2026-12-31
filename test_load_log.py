"""The log lines of a load, from the real WorkerManager and Worker. Only the process of the model is fake."""
import logging
import shutil

import pytest

from test_model_loading import env  # noqa: F401 (fixture)
from test_unload_busy import _FakeProcess

LOADED = "Worker for model m created and running..."
FILES = {"rkllm": ["m.rkllm", "vision/encoder.rknn"], "gguf": ["m-Q8_0.gguf"], "rknn": ["encoder.rknn", "decoder/model.onnx"]}


@pytest.fixture
def load(env, monkeypatch, tmp_path, caplog):  # noqa: F811
    """Loads a model of the given type and returns the log lines as (level, text)."""
    mod = env.worker_mod
    caplog.set_level(logging.INFO, logger="rkllama.worker")
    monkeypatch.setattr(mod.rkllama.config, "get_path", lambda *args: str(tmp_path))
    monkeypatch.setattr(env.manager, "is_memory_available_for_model", lambda size: True)
    monkeypatch.setattr(mod, "Process", lambda **kwargs: _FakeProcess())
    monkeypatch.setattr(_FakeProcess, "start", lambda self: None, raising=False)
    monkeypatch.setattr(_FakeProcess, "terminate", lambda self: setattr(self, "alive", False), raising=False)
    clock = [100.0]
    monkeypatch.setattr(mod.time, "monotonic", lambda: clock[0])

    def call(model_type, name="m", loads=True, options=None, domains_needed=1, during=lambda folder: None):
        folder = tmp_path / name
        for file in FILES[model_type]:
            (folder / file).parent.mkdir(parents=True, exist_ok=True)
            (folder / file).write_bytes(b"12345")

        def result(*args):
            during(folder)
            clock[0] += 1.5
            return mod.WORKER_TASK_FINISHED if loads else mod.WORKER_TASK_ERROR

        def llama_server(model_name, model_dir, model_path, port, domains):
            clock[0] += 0.25
            return _FakeProcess() if loads and len(domains) == domains_needed else -1

        monkeypatch.setattr(mod.Worker, "_wait_for_load_result", result)
        monkeypatch.setattr(mod, "run_llama_cpp_model_server", llama_server)
        caplog.clear()
        file = FILES[model_type][0]
        path = None if model_type == "rknn" or "mmproj" in file else str(folder / file)
        assert env.manager.add_worker(name, path, str(folder), options=options) is loads
        lines = [(r.levelname, r.getMessage()) for r in caplog.records if r.name == "rkllama.worker"]
        assert str(tmp_path) not in str(lines)
        return lines

    return call


@pytest.mark.parametrize("model_type, arguments, facts", [
    ("rkllm", {"options": {"num_ctx": "8192"}}, "format=rkllm file=m.rkllm size=10 num_ctx=8192 domains=9 duration_ms=1500"),
    ("gguf", {"domains_needed": 2}, "format=gguf file=m-Q8_0.gguf size=5 domains=9,8 duration_ms=500"),
    ("rknn", {}, "format=rknn file=decoder/model.onnx,encoder.rknn size=5 domains=0 duration_ms=1500"),
])
def test_a_load_writes_its_facts_directly_after_the_line_that_other_tools_read(load, model_type, arguments, facts):
    assert load(model_type, **arguments) == [("INFO", LOADED), ("INFO", f"Loaded model m: {facts}")]


def test_a_failed_load_names_the_model_and_the_loaded_ones(load):
    load("rkllm", "chat", options={"num_ctx": 16384})
    load("rknn", "tts")

    assert load("rkllm", loads=False, options={"num_ctx": 4096}) == [
        ("ERROR", "Could not load model m: format=rkllm file=m.rkllm size=10 num_ctx=4096 domains=8 duration_ms=1500. "
                  "Other loaded models: chat (size=10 num_ctx=16384 domains=9), tts (size=5 domains=0)")]


def test_a_failed_load_without_another_model_names_none(load):
    assert load("gguf", loads=False)[-1] == (
        "ERROR", "Could not load model m: format=gguf file=m-Q8_0.gguf size=5 domains=9,8,7,6,5,4,3,2,1 duration_ms=2250. "
                 "Other loaded models: none")


def test_a_file_name_cannot_forge_a_log_line(load, monkeypatch):
    monkeypatch.setitem(FILES, "rkllm", ["a\nb.rkllm"])
    assert "file=a?b.rkllm " in load("rkllm")[1][1]


def test_a_linked_model_folder_has_the_same_facts(load, tmp_path):
    (tmp_path / "real").mkdir()
    (tmp_path / "m").symlink_to(tmp_path / "real")
    assert load("gguf")[1][1] == "Loaded model m: format=gguf file=m-Q8_0.gguf size=5 domains=9 duration_ms=250"


def test_a_folder_that_is_deleted_during_the_load_changes_nothing(load, env):  # noqa: F811
    lines = load("rknn", during=shutil.rmtree)
    assert lines[1][1].startswith("Loaded model m: format=rknn file=decoder/model.onnx,encoder.rknn size=5 ")
    assert list(env.manager.workers) == ["m"]


def test_a_gguf_folder_without_a_model_file_names_no_file(load, monkeypatch):
    monkeypatch.setitem(FILES, "gguf", ["mmproj.gguf"])
    assert load("gguf", loads=False)[-1][1].startswith("Could not load model m: format=gguf size=5 domains=")
