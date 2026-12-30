import json

import pytest

from test_model_loading import env, _loaded  # noqa: F401
from test_prefill_drop_kill import MODEL, call
from test_stream_timeout import ROUTES, sm  # noqa: F401


def test_an_image_for_a_model_without_a_vision_encoder_is_400_and_sends_no_task(env, sm, monkeypatch, tmp_path):  # noqa: F811
    message = f"{MODEL} does not support images: it has no vision encoder (.rknn file)"
    (tmp_path / MODEL).mkdir()
    (tmp_path / MODEL / "m.rkllm").touch()
    monkeypatch.setattr(sm.rkllama.config, "get_path", lambda key: str(tmp_path))
    monkeypatch.setattr(env.manager, "loaded_context_length", lambda model_name: None)
    _loaded(env, MODEL, 1, 5)
    sm.variables.worker_manager_rkllm = env.manager
    for name, openai in ROUTES:
        error = {"message": message, "type": "invalid_request_error", "param": "model", "code": None} if openai else message
        for stream in (False, True):
            response, status = call(sm, name, openai, stream, images=["QUJD"])
            assert (status, json.loads(response.get_data())) == (400, {"error": error}), (name, openai, stream)
    assert env.manager.workers[MODEL].task_queue.items == []
    assert not env.manager.is_busy(MODEL)


@pytest.mark.parametrize("unloaded", [True, False])
def test_an_encoder_without_a_result_names_an_unloaded_model(env, monkeypatch, tmp_path, unloaded):  # noqa: F811
    (tmp_path / MODEL).mkdir()
    (tmp_path / MODEL / "encoder.rknn").touch()
    (tmp_path / MODEL / "Modelfile").write_text("IMAGE_WIDTH=8\nIMAGE_HEIGHT=8\nN_IMAGE_TOKENS=4\n")
    monkeypatch.setattr(env.worker_mod.rkllama.config, "get_path", lambda key: str(tmp_path))
    _loaded(env, MODEL, 1, 5)

    def worker_ends(task):
        if unloaded:
            del env.manager.workers[MODEL]
        task[0].close()

    monkeypatch.setattr(env.manager.workers[MODEL].task_queue, "put", worker_ends)
    error, text = (env.worker_mod.ApiError, "is not loaded") if unloaded else (RuntimeError, "failed the vision encoder task")
    with pytest.raises(error, match=text):
        env.manager.multimodal(MODEL, "q", ["QUJD"], None, {})
    assert not env.manager.is_busy(MODEL)
