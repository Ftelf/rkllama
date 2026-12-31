import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

from test_model_loading import env, _loaded  # noqa: F401
from test_prefill_drop_kill import MODEL, call
from test_prompt_context import _real_rkllm
from test_rknn_import_order import _FakeRKNNLite
from test_stream_timeout import ROUTES, sm  # noqa: F401
from test_worker_pipe_guard import _install_fakes

SIZE = 3


def load_rknnlite(monkeypatch, runtime_class, **packages):
    """The real rknnlite.py with a fake NPU package. ``packages`` are the attributes of other fake packages."""
    for name, attrs in {"rknnlite": {}, "rknnlite.api": {}, "rknnlite.api.rknn_lite": {"RKNNLite": runtime_class},
                        **packages}.items():
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    path = Path(__file__).parent / "src" / "rkllama" / "api" / "rknnlite.py"
    spec = importlib.util.spec_from_file_location("rkllama.api.rknnlite_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def vision(monkeypatch):
    """The real rknnlite.py with fake packages. The value of each pixel is the number in the image source."""
    np = pytest.importorskip("numpy")
    _install_fakes()

    def load(runtime_class):
        module = load_rknnlite(monkeypatch, runtime_class, cv2={}, PIL={"Image": types.SimpleNamespace(), "ImageFile": types.SimpleNamespace()})
        monkeypatch.setattr(module, "prepare_image", lambda source, width, height: (
            np.full((1, height, width, 3), int(source), np.float32)))
        return module

    return load


@pytest.fixture
def encode(vision):
    """Calls the real run_vision_encoder with one image for each item of ``results``. The fake encoder
    finds the item by the pixels of the image."""
    def run(results):
        class Encoder(_FakeRKNNLite):
            def inference(self, inputs, data_type, data_format):
                return results[int(inputs[0].flat[0])]

        return vision(Encoder).run_vision_encoder("encoder.rknn", [str(i) for i in range(len(results))], 8, 8)

    return run


def _output(shape, start):
    np = pytest.importorskip("numpy")
    return (np.arange(np.prod(shape), dtype=np.float32) + start).reshape(shape)


def _joined_as_the_vendor_demo(outputs):
    """The loop of airockchip/rknn-llm, image_enc.cc, run_imgenc."""
    flat = [output.reshape(-1).tolist() for output in outputs]
    tokens = len(flat[0]) // SIZE
    return [value for i in range(tokens) for output in flat for value in output[i * SIZE:(i + 1) * SIZE]]


@pytest.mark.parametrize("shape", [(4, SIZE), (1, 4, SIZE)])
def test_several_outputs_are_joined_for_each_token(encode, shape):
    outputs = [_output(shape, start) for start in (0, 100, 200, 300)]
    result = encode([outputs])
    assert result.dtype == "float32"
    assert result.shape == (*shape[:-1], 4 * SIZE)
    assert result.flatten().tolist() == _joined_as_the_vendor_demo(outputs)


@pytest.mark.parametrize("shape", [(4, SIZE), (1, 4, SIZE)])
def test_one_output_stays_as_it_is(encode, shape):
    output = _output(shape, 0)
    result = encode([[output]])
    assert (result.shape, result.dtype, result.tobytes()) == (output.shape, output.dtype, output.tobytes())


@pytest.mark.parametrize("shape", [(4, SIZE), (1, 4, SIZE)])
def test_the_tokens_of_the_first_image_come_first(encode, shape):
    first = [_output(shape, start) for start in (0, 100)]
    second = [_output(shape, start) for start in (1000, 1100)]
    assert encode([first, second]).flatten().tolist() == (
        _joined_as_the_vendor_demo(first) + _joined_as_the_vendor_demo(second))


@pytest.fixture
def vision_model(env, monkeypatch, tmp_path):  # noqa: F811
    """A loaded model with N_IMAGE_TOKENS=4. ``embed`` sets the shape of the joined
    embedding of all images."""
    (tmp_path / MODEL).mkdir()
    for name in ("m.rkllm", "encoder.rknn"):
        (tmp_path / MODEL / name).touch()
    (tmp_path / MODEL / "Modelfile").write_text("IMAGE_WIDTH=8\nIMAGE_HEIGHT=16\nN_IMAGE_TOKENS=4\n")
    monkeypatch.setattr(env.worker_mod.rkllama.config, "get_path", lambda key: str(tmp_path))
    monkeypatch.setattr(env.manager, "loaded_context_length", lambda model_name: None)
    _loaded(env, MODEL, 1, 5)

    def embed(*shape):
        size = 1
        for dimension in shape:
            size *= dimension
        result = types.SimpleNamespace(shape=shape, size=size)
        monkeypatch.setattr(env.manager, "get_images_embed", lambda *args: result)
        return result

    return types.SimpleNamespace(manager=env.manager, queue=env.manager.workers[MODEL].task_queue, embed=embed,
                                 ApiError=env.worker_mod.ApiError)


@pytest.mark.parametrize("shape, images", [((4, SIZE), 1), ((1, 4, SIZE), 1), ((8, SIZE), 2), ((2, 4, SIZE), 2)])
def test_a_matching_token_count_runs_the_model(vision_model, shape, images):
    embedding = vision_model.embed(*shape)
    conn = vision_model.manager.multimodal(MODEL, "q", ["QUJD"] * images, None, {})
    assert [task[1] for task in vision_model.queue.items] == ["INFERENCE", "CLEAR_CACHE"]
    assert vision_model.queue.items[0][4][1] is embedding
    conn.close()


def test_the_runtime_gets_the_images_and_the_numbers_of_the_model(vision_model, monkeypatch, tmp_path):
    embedding = _output((2, 4, SIZE), 1)
    monkeypatch.setattr(vision_model.manager, "get_images_embed", lambda *args: embedding)
    vision_model.manager.multimodal(MODEL, "describe", ["QUJD"] * 2, None, {}).close()
    _, mode, input_type, model_input, options = vision_model.queue.items[0][1:6]

    runtime, _, _ = _real_rkllm(monkeypatch, tmp_path, max_context=4096)
    seen = []

    def run(handle, rkllm_input, infer_params, userdata):
        data = rkllm_input._obj.input_data.multimodal_input
        seen.append((data.prompt, data.image.n_image_tokens, data.image.n_image, data.image.image_width,
                     data.image.image_height, data.image.image_embed[:embedding.size]))
        return 0

    runtime.rkllm_run = run
    runtime.set_chat_template = lambda *args: 0
    runtime.run(mode, input_type, model_input, options)
    assert seen == [(b"describe", 4, 2, 8, 16, embedding.flatten().tolist())]


@pytest.mark.parametrize("shape, images, tokens, needed", [
    ((3, SIZE), 1, 3, 4), ((1, 5, SIZE), 1, 5, 4), ((4, SIZE), 2, 4, 8)])
def test_another_token_count_is_an_error_with_both_numbers(vision_model, shape, images, tokens, needed):
    vision_model.embed(*shape)
    with pytest.raises(vision_model.ApiError) as raised:
        vision_model.manager.multimodal(MODEL, "q", ["QUJD"] * images, None, {})
    assert raised.value.status == 500
    assert raised.value.message == (
        f"The vision encoder of model '{MODEL}' gave {tokens} image tokens for {images} image(s), but N_IMAGE_TOKENS=4 "
        f"in the Modelfile needs {needed}")
    assert vision_model.queue.items == []
    assert not vision_model.manager.is_busy(MODEL)


def test_the_error_reaches_the_client_on_each_route(vision_model, sm, monkeypatch):  # noqa: F811
    real_get = sm.rkllama.config.get
    monkeypatch.setattr(sm.rkllama.config, "get", lambda section, key, *args, **kwargs: (
        1 if key == "max_seconds_waiting_worker_response" else real_get(section, key, *args, **kwargs)))
    sm.variables.worker_manager_rkllm = vision_model.manager
    vision_model.embed(3, SIZE)
    for name, openai in ROUTES:
        for stream in (False, True):
            response, status = call(sm, name, openai, stream, images=["QUJD"])
            error = json.loads(response.get_data())["error"]
            assert status == 500, (name, openai, stream)
            assert "gave 3 image tokens" in (error["message"] if openai else error), (name, openai, stream)
    assert vision_model.queue.items == []
    assert not vision_model.manager.is_busy(MODEL)
