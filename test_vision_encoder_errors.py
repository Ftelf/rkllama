"""The errors of a chat or generate request with images before the run of the language model."""
import json
import types

import pytest

from test_model_loading import env, _loaded  # noqa: F401 (fixture)
from test_prefill_drop_kill import MODEL, call
from test_request_log import one_start_and_one_end
from test_stream_timeout import ROUTES, sm  # noqa: F401 (fixture)

MODELFILE = {"IMAGE_WIDTH": "8", "IMAGE_HEIGHT": "16", "N_IMAGE_TOKENS": "4"}


@pytest.fixture
def vlm(env, sm, monkeypatch, tmp_path):  # noqa: F811
    """A loaded model with a vision encoder behind the real WorkerManager, whose worker never answers."""
    (tmp_path / MODEL).mkdir()
    (tmp_path / MODEL / "m.rkllm").touch()
    (tmp_path / MODEL / "encoder.rknn").touch()
    env.write = lambda values: (tmp_path / MODEL / "Modelfile").write_text(
        "".join(f"{key}={value}\n" for key, value in values.items()))
    env.write(MODELFILE)
    real_get = sm.rkllama.config.get
    monkeypatch.setattr(sm.rkllama.config, "get", lambda section, key, *args, **kwargs: (
        0 if key == "max_seconds_waiting_worker_response" else real_get(section, key, *args, **kwargs)))
    monkeypatch.setattr(sm.rkllama.config, "get_path", lambda key: str(tmp_path))
    monkeypatch.setattr(env.manager, "loaded_context_length", lambda model_name: None)
    monkeypatch.setattr(env.manager, "is_memory_available_for_model", lambda size: True)
    _loaded(env, MODEL, 1, 5)
    env.tasks = env.manager.workers[MODEL].task_queue
    sm.variables.worker_manager_rkllm = env.manager
    return env


def ask(vlm, sm, name, openai, stream=False):  # noqa: F811
    """(status, message, headers) of the error answer to a request with an image."""
    response, status = call(sm, name, openai, stream, images=["QUJD"])
    assert not vlm.manager.is_busy(MODEL), (name, openai, stream)
    error = json.loads(response.get_data())["error"]
    return status, error["message"] if openai else error, response.headers


ALL = [(name, openai, stream) for name, openai in ROUTES for stream in (False, True)]


def test_a_vision_encoder_that_does_not_answer_in_time_is_504(vlm, sm, caplog):  # noqa: F811
    for route in ALL:
        caplog.clear()
        vlm.tasks.items.clear()
        status, message, headers = ask(vlm, sm, *route)
        assert (status, headers["x-should-retry"]) == (504, "false"), route
        assert "did not answer within 0 seconds" in message, route
        assert [task[1] for task in vlm.tasks.items] == ["VISION_ENCODER"], route
        assert vlm.tasks.items[0][4][2:] == (8, 16), route
        end = one_start_and_one_end(caplog)[1]
        assert (end["outcome"], end["tokens"]) == ("timed out", "0"), route


@pytest.mark.parametrize("worker, outcome", [(lambda pipe: pipe.send("<RKLLM_TASK_ERROR>"), "error"),
                                             (lambda pipe: pipe.close(), "worker dead")], ids=["error", "dead"])
def test_a_failed_vision_encoder_is_500_that_names_it(vlm, sm, monkeypatch, caplog, worker, outcome):  # noqa: F811
    monkeypatch.setattr(vlm.tasks, "put", lambda task: worker(task[0]))
    for route in ALL:
        caplog.clear()
        assert ask(vlm, sm, *route)[:2] == (
            500, f"The worker of model '{MODEL}' failed the vision encoder task. Check the rkllama server log."), route
        end = one_start_and_one_end(caplog)[1]
        assert (end["outcome"], end["tokens"]) == (outcome, "-"), route


@pytest.mark.parametrize("value, shown", [(None, "null"), ("", '""'), ("wide", '"wide"')], ids=["missing", "empty", "text"])
@pytest.mark.parametrize("key", MODELFILE)
def test_a_wrong_image_line_of_the_modelfile_is_500_that_names_it(vlm, sm, key, value, shown):  # noqa: F811
    vlm.write({k: v for k, v in {**MODELFILE, key: value}.items() if v is not None})
    for name, openai in ROUTES:
        assert ask(vlm, sm, name, openai)[:2] == (
            500, f"Modelfile of model '{MODEL}': {key} must be a whole number, not {shown}"), (name, openai)
    assert vlm.tasks.items == []


def test_a_model_that_goes_away_before_the_vision_encoder_task_is_not_loaded(vlm, sm, monkeypatch):  # noqa: F811
    monkeypatch.setattr(vlm.manager, "is_memory_available_for_model", lambda size: bool(vlm.manager.workers.pop(MODEL)))
    status, message, _ = ask(vlm, sm, "chat", False)
    assert status == 500 and "is not loaded" in message
    assert vlm.tasks.items == []


def test_a_request_with_images_reaches_the_worker_manager_with_its_cache_file_and_id(vlm, sm, monkeypatch):  # noqa: F811
    seen = []
    monkeypatch.setattr(vlm.manager, "multimodal", lambda *args, **kwargs: seen.append((args, kwargs)) or "pipe")
    trace = types.SimpleNamespace(id="request-1")
    assert sm.start_run(MODEL, "prompt", ["QUJD"], "cache", {}, trace) == "pipe"
    assert seen == [((MODEL, "prompt", ["QUJD"], "cache", {}), {"request_id": "request-1"})]
