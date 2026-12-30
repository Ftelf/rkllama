"""A failed load of an .rknn file. RKNNLite returns -1 for it and raises nothing (rknn-toolkit-lite2 2.3.2)."""
import queue

import pytest

from test_image_generation import image_generator  # noqa: F401 (fixture)
from test_model_loading import env  # noqa: F401 (fixture)
from test_rknn_budget_gguf import GB, LLM_DOMAIN, RKNN_DOMAIN, _worker, stops  # noqa: F401 (fixture)
from test_rknn_import_order import _FakeRKNNLite, worker  # noqa: F401 (fixture)
from test_vision_encoder_outputs import vision  # noqa: F401 (fixture)

STEPS = pytest.mark.parametrize("step", ["load_rknn", "init_runtime"])


def _failing(step):
    """An RKNNLite whose ``step`` fails. ``calls`` has the later calls."""
    class Runtime(_FakeRKNNLite):
        calls = []

        def inference(self, **kwargs):
            self.calls.append("inference")

        def release(self):
            self.calls.append("release")

    if step:
        setattr(Runtime, step, lambda self, *args: -1)
    return Runtime


@STEPS
def test_a_speech_model_that_does_not_load_is_a_failed_load(worker, monkeypatch, caplog, step):  # noqa: F811
    for method in ("load_rknn", "init_runtime"):
        monkeypatch.setattr(_FakeRKNNLite, method, lambda self, *args, result=-1 if method == step else 0: result)
    tasks, results = queue.Queue(), queue.Queue()
    # Ends the task loop of a worker that did not fail, so that the test cannot hang
    tasks.put((None, worker.mod.WORKER_TASK_UNLOAD_MODEL, None))

    worker.mod.run_rknn_worker("tts", tasks, results, "unused")

    assert results.get_nowait() == worker.mod.WORKER_TASK_ERROR
    assert "model.rknn" in caplog.text and step in caplog.text


@STEPS
def test_an_image_model_that_does_not_load_is_an_error(image_generator, tmp_path, step):  # noqa: F811
    (tmp_path / "model.rknn").touch()
    (tmp_path / "config.json").write_text("{}")
    image_generator.RKNNLite = _failing(step)
    model = image_generator.RKNN2Model(str(tmp_path))

    with pytest.raises(RuntimeError, match=f"{tmp_path}/model.rknn .*{step}"):
        model()

    assert model.loaded is False
    assert model.rknnlite.calls == []


@pytest.mark.parametrize("step, error, calls", [
    ("load_rknn", "encoder.rknn .*load_rknn", ["release"]),
    ("init_runtime", "encoder.rknn .*init_runtime", ["release"]),
    (None, "encoder.rknn gave no output", ["inference", "release"]),
])
def test_a_failed_vision_encoder_is_released(vision, step, error, calls):  # noqa: F811
    runtime = _failing(step)
    with pytest.raises(RuntimeError, match=error):
        vision(runtime).run_vision_encoder("encoder.rknn", ["0", "1"], 8, 8)
    assert runtime.calls == calls


@pytest.mark.parametrize("models, busy, unloaded", [
    ([("tts", 4 * GB, 5)], False, [("tts", "memory")]),
    ([("tts", 4 * GB, 5)], True, []),
    ([("tts", GB, 5)], False, []),
    ([("old", 2 * GB, 10), ("tts", 2 * GB, 5)], False, [("old", "memory")]),
], ids=["full", "full-busy", "room", "one-is-enough"])
def test_a_vision_encoder_makes_room_in_the_domain_of_the_rknn_models(env, stops, monkeypatch, tmp_path,  # noqa: F811
                                                                     models, busy, unloaded):
    _worker(env, "vlm", LLM_DOMAIN, 0, 1)
    for name, size, minutes_ago in models:
        _worker(env, name, RKNN_DOMAIN, size, minutes_ago)
    if busy:
        assert env.manager.begin_request("tts")
    encoder = tmp_path / "encoder.rknn"
    encoder.write_bytes(b"x")
    monkeypatch.setattr(env.manager, "is_memory_available_for_model", lambda size: True)

    class Sent(Exception):
        pass

    def send(*args):
        assert stops == unloaded
        raise Sent

    monkeypatch.setattr(env.manager, "_send_task_to", send)
    with pytest.raises(Sent):
        env.manager.get_images_embed("vlm", str(encoder), ["image"], 8, 8)
