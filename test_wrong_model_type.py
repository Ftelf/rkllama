"""A request for a task that the type of the model cannot do, at the routes and in the worker loops."""
import json
import logging
import multiprocessing
import queue
import sys

import pytest

import test_empty_prompt
from test_api_errors import assert_api_error
from test_empty_prompt import LOADED, MODEL, UNLOADED, _client
from test_model_path_containment import manager, server, tree  # noqa: F401 (fixtures)
from test_model_path_containment_reads import _call, _rknn_request, rknn_handlers  # noqa: F401 (fixture)
from test_rknn_import_order import _FakeRKNNLite, worker  # noqa: F401 (fixture)

AUDIO_ROUTES = [("generate_speech_openai", "/v1/audio/speech", "speech"),
                ("generate_transcriptions_openai", "/v1/audio/transcriptions", "audio input"),
                ("generate_translations_openai", "/v1/audio/translations", "audio input")]


def test_an_audio_route_refuses_an_rkllm_and_a_gguf_model_before_the_load(server, manager, monkeypatch, tree,
                                                                         rknn_handlers):
    for name in ("chat.rkllm", "chat.gguf"):
        folder = tree / "models" / name
        folder.mkdir()
        # The RKNN files do not make it an audio model
        for file in (name, "vision.rknn", "whisper.ini"):
            (folder / file).write_bytes(b"")
        for route, path, task in AUDIO_ROUTES:
            with pytest.raises(server.ApiError) as info:
                _call(server, monkeypatch, route, _rknn_request(path, f"library/{name}"))
            assert_api_error(info.value, 400, f'"library/{name}" does not support {task}', "invalid_request_error", "model")
    assert manager.begin_calls == 0


def test_an_audio_route_leaves_a_folder_without_a_model_file_to_the_load(server, manager, monkeypatch, tree,
                                                                        rknn_handlers):
    (tree / "models" / "empty").mkdir()
    for route, path, _ in AUDIO_ROUTES[:2]:
        _call(server, monkeypatch, route, _rknn_request(path, "empty"))
    assert manager.begin_calls == 2


@pytest.fixture
def ask(monkeypatch, tmp_path):
    for path in ("/api/embed", "/api/embeddings", "/v1/embeddings"):
        monkeypatch.setitem(test_empty_prompt.ROUTES, path, "embeddings_ollama")
    return _client(monkeypatch, tmp_path)


TEXT = {"prompt": "hi"}
MESSAGES = {"messages": [{"role": "user", "content": "hi"}]}


@pytest.mark.parametrize("file", ["encoder.rknn", "sub/encoder.onnx"])
def test_chat_generate_and_embed_refuse_an_rknn_model_before_the_load(ask, tmp_path, file):
    (tmp_path / MODEL / file).parent.mkdir(exist_ok=True)
    (tmp_path / MODEL / file).write_bytes(b"")
    for path, body, task in [("/api/generate", TEXT, "generate"), ("/api/generate", {}, "generate"),
                             ("/v1/completions", TEXT, "generate"), ("/api/chat", MESSAGES, "chat"),
                             ("/api/chat", {}, "chat"), ("/v1/chat/completions", MESSAGES, "chat"),
                             ("/api/embed", {"input": "hi"}, "embeddings"), ("/api/embeddings", TEXT, "embeddings"),
                             ("/v1/embeddings", {"input": "hi"}, "embeddings")]:
        status, text = ask(path, {**body, "model": f"library/{MODEL}"})
        message = f'"library/{MODEL}" does not support {task}'
        error = message if path.startswith("/api/") else {"message": message, "type": "invalid_request_error",
                                                          "param": "model", "code": None}
        assert (path, status, json.loads(text)) == (path, 400, {"error": error})
    assert ask.manager.events == []

    for path in ("/api/generate", "/api/chat"):
        assert ask(path, {"keep_alive": 0})[0] == 200
    assert ask.manager.events == UNLOADED * 2


@pytest.mark.parametrize("files", [[], ["chat.rkllm", "vision.rknn"]], ids=["no-model-file", "rkllm-with-encoder"])
def test_chat_generate_and_embed_load_any_other_folder(ask, tmp_path, files):
    for file in files:
        (tmp_path / MODEL / file).write_bytes(b"")
    for path in ("/api/generate", "/api/chat", "/api/embed", "/api/embeddings"):
        ask.manager.events.clear()
        assert (path, ask(path, {})[0], ask.manager.events) == (path, 200, LOADED)


class TaskQueue(queue.Queue):
    """An exception in the queue is raised, as for a task that cannot be unpickled."""
    def get(self):
        task = super().get(timeout=10)
        if isinstance(task, Exception):
            raise task
        return task


@pytest.fixture(params=["rkllm", "rknn"])
def run(request, worker, monkeypatch):
    """Runs the worker loop on ``tasks`` and then an unload. Returns the number of tasks that it did not
    take. A task is (pipe, name), and the other elements come from ``shape``."""
    mod = worker.mod
    padding = {"rkllm": 4, "rknn": 1}

    def run_tasks(*tasks, shape=request.param):
        task_queue = TaskQueue()
        for task in tasks:
            task_queue.put(task if isinstance(task, Exception) else (*task, *[None] * padding[shape]))
        task_queue.put((None, mod.WORKER_TASK_UNLOAD_MODEL, *[None] * padding[request.param]))
        if request.param == "rkllm":
            mod.run_rkllm_worker("m", task_queue, queue.Queue(), "m.rkllm", "unused")
        else:
            mod.run_rknn_worker("m", task_queue, queue.Queue(), "unused")
        return task_queue.qsize()

    run_tasks.mod = mod
    run_tasks.kind = request.param
    return run_tasks


def _received(conn):
    messages = []
    while conn.poll(0):
        try:
            messages.append(conn.recv())
        except EOFError:
            break
    return messages


def test_a_worker_survives_a_task_that_it_cannot_read(run):
    reader, writer = multiprocessing.Pipe()
    other = {"rkllm": "rknn", "rknn": "rkllm"}[run.kind]
    assert run((writer, "ANY"), shape=other) == 0
    assert _received(reader) == [run.mod.WORKER_TASK_ERROR]
    assert run(AttributeError("cannot unpickle")) == 0


def test_an_unload_in_the_shape_of_the_other_worker_ends_the_worker(run):
    other = {"rkllm": "rknn", "rknn": "rkllm"}[run.kind]
    assert run((None, run.mod.WORKER_TASK_UNLOAD_MODEL), shape=other) == 1


def test_a_worker_reports_an_unknown_task_as_an_error(run):
    reader, writer = multiprocessing.Pipe()
    assert run((writer, "NO_SUCH_TASK")) == 0
    assert _received(reader) == [run.mod.WORKER_TASK_ERROR]


def test_a_result_whose_reader_left_is_only_a_warning(run, monkeypatch, caplog):
    monkeypatch.setattr(run.mod, "run_encoder", lambda model_input: "vectors")
    monkeypatch.setattr(run.mod, "run_speech_generator", lambda runtimes, model_input: "audio")
    task = run.mod.WORKER_TASK_VISION_ENCODER if run.kind == "rkllm" else run.mod.WORKER_TASK_GENERATE_SPEECH
    reader, writer = multiprocessing.Pipe()
    assert run((writer, task)) == 0
    assert _received(reader) == ["vectors" if run.kind == "rkllm" else "audio"]

    reader, writer = multiprocessing.Pipe()
    reader.close()
    caplog.clear()
    assert run((writer, task)) == 0
    problems = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert [r.levelname for r in problems] == ["WARNING"]
    assert problems[0].getMessage().startswith("Could not deliver ")


def test_a_worker_ends_also_when_the_release_of_its_model_fails(run, monkeypatch):
    runtime = sys.modules["rkllama.api.rkllm"].RKLLM if run.kind == "rkllm" else _FakeRKNNLite
    failures = [RuntimeError("release failed")]

    def release(self):
        if failures:
            raise failures.pop()

    monkeypatch.setattr(runtime, "release", release)
    assert run((None, run.mod.WORKER_TASK_UNLOAD_MODEL)) == 1
    assert failures == []


def test_the_rknn_worker_logs_the_cause_of_a_failed_transcription(worker, monkeypatch, caplog):
    def fail(model_runtime, model_input):
        raise ValueError("The model has no token for the language 'zz' of LANGUAGE in whisper.ini")

    monkeypatch.setattr(worker.mod, "run_transcription_generator", fail)
    reader, writer = multiprocessing.Pipe()
    task_queue = TaskQueue()
    task_queue.put((writer, worker.mod.WORKER_TASK_GENERATE_TRANSCRIPTION, None))
    task_queue.put((None, worker.mod.WORKER_TASK_UNLOAD_MODEL, None))
    worker.mod.run_rknn_worker("m", task_queue, queue.Queue(), "unused")
    assert _received(reader) == [worker.mod.WORKER_TASK_ERROR]
    assert "the language 'zz' of LANGUAGE in whisper.ini" in caplog.text
