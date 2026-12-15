"""
Off-device tests for issue #25: speech, transcription and translation requests to an RKNN
model whose worker died, and the vision-encoder step of a multimodal request.

Before the fix (option A, decided by @Ftelf 2026-12-15):
- the routes checked only that the model was registered (exists_model_loaded), so a dead
  worker was not loaded again until the monitor reaped it (up to 60 s);
- the worker methods returned None for a timeout, a worker error or a dead worker. Speech
  unpacked that None (a TypeError 500), and transcription and translation answered HTTP 200
  with "text": null;
- the vision encoder read a plain pipe, which waits the whole timeout for a dead worker.

Now the routes load through load_and_begin_request_or_error (it loads a dead worker's model
again), the worker raises TimeoutError or RuntimeError, and the handlers turn them into the
worker timeout error (504) or a 500 ApiError. The vision-encoder pipe watches the worker.

Harnesses: the REAL server_utils.py of test_tool_calls.py, the server.py route harness of
test_model_path_containment_reads.py, and the real worker module with real (spawn) child
processes of test_dead_worker.py.
"""
import json
import time

import pytest

from test_dead_worker import _kill, _real_worker, _started_process, env  # noqa: F401 (fixture)
from test_model_path_containment import manager, server, tree  # noqa: F401 (fixtures)
from test_model_path_containment_reads import _call, _rknn_request, rknn_handlers, spies  # noqa: F401
from test_tool_calls import _server_utils, answer_of

# --- the handlers turn worker failures into typed errors --------------------------------------

HANDLERS = [
    pytest.param("GenerateSpeechEndpointHandler", "generate_speech",
                 dict(input="hi", voice="v", response_format="wav", stream_format="audio", speed=None), id="speech"),
    pytest.param("GenerateTranscriptionsEndpointHandler", "generate_transcription",
                 dict(file=b"audio", language="en", response_format="text", stream=False), id="transcription"),
    pytest.param("GenerateTranslationsEndpointHandler", "generate_translation",
                 dict(file=b"audio", language="en", response_format="text"), id="translation"),
]


def _failing_handler(monkeypatch, handler, method, failure):
    server_utils = _server_utils(monkeypatch, [])
    monkeypatch.setattr(server_utils.rkllama.config, "get",
                        lambda section, key, *a, **k: "7" if key == "max_seconds_waiting_worker_response" else None)

    def fail(*args, **kwargs):
        raise failure

    monkeypatch.setattr(server_utils.variables.worker_manager_rkllm, method, fail, raising=False)
    return server_utils, getattr(server_utils, handler)


@pytest.mark.parametrize("handler, method, kwargs", HANDLERS)
def test_a_worker_timeout_answers_the_worker_timeout_error(monkeypatch, handler, method, kwargs):
    server_utils, cls = _failing_handler(monkeypatch, handler, method, TimeoutError("late"))
    response, status = answer_of(server_utils, lambda: cls.handle_request(model_name="tts", **kwargs), openai=True)

    assert status == 504
    error = json.loads(response.get_data())["error"]
    assert (error["type"], error["code"]) == ("api_error", "timeout")
    assert "within 7 seconds" in error["message"]
    assert response.headers["x-should-retry"] == "false"


@pytest.mark.parametrize("handler, method, kwargs", HANDLERS)
def test_a_worker_error_or_a_dead_worker_answers_500(monkeypatch, handler, method, kwargs):
    text = "The worker of model 'tts' failed the task. Check the rkllama server log."
    server_utils, cls = _failing_handler(monkeypatch, handler, method, RuntimeError(text))
    response, status = answer_of(server_utils, lambda: cls.handle_request(model_name="tts", **kwargs), openai=True)

    # Not a TypeError 500 (speech) and not a 200 with "text": null (transcription, translation)
    assert status == 500
    assert json.loads(response.get_data()) == {"error": {"message": text, "type": "api_error", "param": None, "code": None}}


# --- the routes load a dead worker's model again ----------------------------------------------

AUDIO_ROUTES = [
    ("generate_speech_openai", "/v1/audio/speech"),
    ("generate_transcriptions_openai", "/v1/audio/transcriptions"),
    ("generate_translations_openai", "/v1/audio/translations"),
]


@pytest.mark.parametrize("route, path", AUDIO_ROUTES, ids=[p for _, p in AUDIO_ROUTES])
def test_an_audio_route_loads_through_the_busy_marked_loader(server, manager, monkeypatch, spies,
                                                            rknn_handlers, route, path):
    """load_and_begin_request loads the model again when its worker died; a check of the
    registration alone (exists_model_loaded) sees the dead worker as loaded. The busy mark
    is held while the handler runs, and released after it."""
    busy_in_handler = []
    for handler in rknn_handlers.values():
        monkeypatch.setattr(handler, "handle_request", classmethod(
            lambda cls, **kwargs: busy_in_handler.append(manager.busy.get(kwargs["model_name"])) or "handled"))

    _call(server, monkeypatch, route, _rknn_request(path, "good"))

    assert busy_in_handler == [1]
    assert manager.loaded_checks == []
    assert (manager.begin_calls, manager.end_calls, manager.busy) == (1, 1, {"good": 0})


@pytest.mark.parametrize("route, path", AUDIO_ROUTES, ids=[p for _, p in AUDIO_ROUTES])
def test_an_audio_route_releases_the_model_when_the_handler_fails(server, manager, monkeypatch, spies,
                                                                  rknn_handlers, route, path):
    def failing(cls, **kwargs):
        raise server.ApiError(500, "failed")

    for handler in rknn_handlers.values():
        monkeypatch.setattr(handler, "handle_request", classmethod(failing))

    with pytest.raises(server.ApiError, match="failed"):
        _call(server, monkeypatch, route, _rknn_request(path, "good"))
    assert (manager.begin_calls, manager.end_calls, manager.busy) == (1, 1, {"good": 0})


@pytest.mark.parametrize("route, path", AUDIO_ROUTES, ids=[p for _, p in AUDIO_ROUTES])
def test_an_audio_route_answers_a_failed_load_as_an_api_error(server, manager, monkeypatch, spies,
                                                              rknn_handlers, route, path):
    """The load error is an ApiError, so /v1 answers an OpenAI error object, not Ollama's shape."""
    monkeypatch.setattr(manager, "load_and_begin_request", lambda model_name, options=None, request_id=None: "no memory")

    with pytest.raises(server.ApiError) as info:
        _call(server, monkeypatch, route, _rknn_request(path, "good"))
    assert (info.value.status, info.value.message) == (500, "Failed to load model 'good': no memory")
    assert all(h.calls == [] for h in rknn_handlers.values())


# --- the worker side: a dead worker fails at once ---------------------------------------------

RKNN_CALLS = [
    pytest.param(lambda m: m.generate_speech("tts", "dir", "hello", "voice", "wav", "audio", None), id="speech"),
    pytest.param(lambda m: m.generate_transcription("tts", "dir", b"audio", "en", "text"), id="transcription"),
    pytest.param(lambda m: m.generate_translation("tts", "dir", b"audio", "en", "text"), id="translation"),
]

TIMEOUT = 3   # seconds: a reader that does not watch the worker waits this long


@pytest.fixture
def dead_tts(env, monkeypatch):
    real_get = env.worker_mod.rkllama.config.get
    monkeypatch.setattr(env.worker_mod.rkllama.config, "get",
                        lambda section, key, *a, **k: str(TIMEOUT) if key == "max_seconds_waiting_worker_response"
                        else real_get(section, key, *a, **k))
    process = _started_process()
    worker = _real_worker("tts", process)
    try:
        _kill(process)
        env.manager.workers["tts"] = worker
        yield env
    finally:
        worker.task_queue.close()
        if process.is_alive():
            process.kill()
        process.join(10)


@pytest.mark.parametrize("call", RKNN_CALLS)
def test_a_task_to_a_dead_worker_fails_at_once_with_a_typed_error(dead_tts, call):
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="failed the .* task") as info:
        call(dead_tts.manager)
    waited = time.monotonic() - started

    assert waited < 1, f"waited {waited:.1f}s for a worker that is already dead"
    assert isinstance(info.value.__cause__, EOFError)
    assert not dead_tts.manager.is_busy("tts")


def test_the_vision_encoder_wait_ends_at_once_when_its_worker_is_dead(dead_tts, monkeypatch, tmp_path):
    encoder = tmp_path / "encoder.rknn"
    encoder.write_bytes(b"x")
    monkeypatch.setattr(dead_tts.manager, "is_memory_available_for_model", lambda size: True)

    started = time.monotonic()
    result = dead_tts.manager.get_images_embed("tts", str(encoder), ["image"], 448, 448)
    waited = time.monotonic() - started

    assert result is None
    # The pipe saw the worker's exit: proof without timing (a plain pipe would only time out)
    assert dead_tts.manager.workers["tts"].pipe_closed_without_result is True
    assert waited < 1, f"the vision encoder waited {waited:.1f}s for a worker that is already dead"


class _AnsweringQueue:
    """A worker task queue that answers each task at once on the task's own pipe."""

    def __init__(self, answer):
        self.answer = answer
        self.tasks = []

    def put(self, item):
        self.tasks.append(item[1:])
        item[0].send(self.answer)

    def close(self):
        pass


def test_the_vision_encoder_returns_the_answer_of_a_live_worker(env, monkeypatch, tmp_path):
    encoder = tmp_path / "encoder.rknn"
    encoder.write_bytes(b"x")
    monkeypatch.setattr(env.manager, "is_memory_available_for_model", lambda size: True)
    process = _started_process()
    worker = _real_worker("vlm", process)
    worker.task_queue.close()
    worker.task_queue = queue = _AnsweringQueue("embedding")
    try:
        env.manager.workers["vlm"] = worker

        result = env.manager.get_images_embed("vlm", str(encoder), ["image"], 448, 448)

        assert result == "embedding"
        assert queue.tasks == [(env.worker_mod.WORKER_TASK_VISION_ENCODER, None, None,
                                (str(encoder), ["image"], 448, 448), None)]
        assert worker.pipe_closed_without_result is False
    finally:
        process.kill()
        process.join(10)
