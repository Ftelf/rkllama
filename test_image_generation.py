import importlib.util
import json
import logging
import multiprocessing
import multiprocessing.connection
import multiprocessing.util
import os
import sys
import time
import types

import pytest

from test_dead_worker import env  # noqa: F401 (fixture)
from test_gguf_proxy_busy import FakeRequest
from test_model_path_containment import manager, server, tree  # noqa: F401 (fixtures)
from test_tool_calls import _server_utils, answer_of
from test_worker_pipe_guard import SRC, _install_fakes
from test_worker_signals import _wait_until_single_threaded

FORK = multiprocessing.get_context("fork")
MODEL = "sd-model"


@pytest.fixture
def generate(env, monkeypatch):
    """Sends an image request through the real handler and WorkerManager, with a fake image generator
    in the forked process. ``generate.processes`` has each process that was started."""
    server_utils = _server_utils(monkeypatch, [])
    monkeypatch.setattr(server_utils.variables, "worker_manager_rkllm", env.manager)
    processes = []

    def process(**kwargs):
        _wait_until_single_threaded()
        processes.append(FORK.Process(**kwargs))
        return processes[-1]

    monkeypatch.setattr(env.worker_mod, "Process", process)

    def call(generate_image, timeout, response_format="b64_json"):
        monkeypatch.setattr(env.worker_mod.rkllama.config, "get", lambda *a, **k: str(timeout))
        monkeypatch.setitem(sys.modules, "rkllama.api.image_generator",
                            types.SimpleNamespace(generate_image=generate_image))
        response, status = answer_of(server_utils, lambda: server_utils.GenerateImageEndpointHandler.handle_request(
            model_name=MODEL, prompt="a cat", stream=False, size="512x512", response_format=response_format,
            output_format="png", num_images=1, seed=1, num_inference_steps=4, guidance_scale=7.5,
            base_url="http://rkllama:8080/"), openai=True)
        return response, status, json.loads(response.get_data())

    call.processes = processes
    yield call
    for started in processes:
        started.kill()
        started.join(10)


@pytest.fixture
def log_file(tmp_path):
    """The log file of the worker module, which the image process reopens."""
    handler = logging.FileHandler(tmp_path / "server.log")
    logging.getLogger("rkllama.worker").addHandler(handler)
    yield tmp_path / "server.log"
    logging.getLogger("rkllama.worker").removeHandler(handler)
    handler.close()


class FakeImage:
    def save(self, target, format):
        target.write(b"image")


def test_a_failed_image_process_answers_500_without_the_wait_for_the_timeout(generate, caplog, log_file):
    def fail(*args):
        raise RuntimeError("no\noutputs")

    # A process whose death is not seen gives a 504 after these 20 seconds
    _, status, body = generate(fail, timeout=20)

    assert status == 500
    assert body == {"error": {"message": f"The image generation of model '{MODEL}' failed. Check the rkllama server log.",
                              "type": "api_error", "param": None, "code": None}}
    assert f"The image generation of model {MODEL} failed: its process exited (exitcode=1)" in caplog.text
    assert [p.exitcode for p in generate.processes] == [1]
    assert log_file.read_text().splitlines()[0] == "The image process failed: RuntimeError: no?outputs"


def test_a_failed_image_process_is_seen_while_a_copy_of_its_pipe_end_is_open(generate, env, monkeypatch):
    copies = []

    def pipe():
        parent, child = multiprocessing.Pipe()
        copies.append(multiprocessing.connection.Connection(os.dup(child.fileno())))
        return parent, child

    def fail(*args):
        raise RuntimeError("no outputs")

    monkeypatch.setattr(env.worker_mod, "Pipe", pipe)
    _, status, _ = generate(fail, timeout=20)
    copies[0].close()

    assert status == 500


def test_a_slow_image_process_answers_504_and_is_stopped(generate, caplog):
    response, status, body = generate(lambda *args: time.sleep(60), timeout=1)

    assert status == 504
    assert (body["error"]["type"], body["error"]["code"]) == ("api_error", "timeout")
    assert response.headers["x-should-retry"] == "false"
    assert f"No image received from the process of the model {MODEL} in 1 seconds" in caplog.text
    assert not generate.processes[0].is_alive()


def test_an_image_process_that_hangs_after_its_image_is_stopped(generate):
    def hang_at_exit(*args):
        multiprocessing.util.Finalize(None, time.sleep, args=(60,), exitpriority=1)
        return FakeImage()

    _, status, body = generate(hang_at_exit, timeout=20)

    assert status == 200
    assert [image["b64_json"] for image in body["data"]] == ["aW1hZ2U="]
    assert not generate.processes[0].is_alive()


@pytest.mark.parametrize("seed, seeds", [(7, [7, 8, 9]), (2**32 - 1, [2**32 - 1, 0, 1]), (-1, [2**32 - 1, 0, 1])])
def test_each_image_of_a_request_has_its_own_seed_that_follows_the_given_one(env, monkeypatch, seed, seeds):
    used = []
    monkeypatch.setattr(env.worker_mod, "run_rknn_process",
                        lambda name, task, model_input: used.append(model_input[3]) or "image")

    images = env.manager.generate_image(MODEL, "dir", "a cat", "512x512", 3, seed, 4, 7.5)

    assert images == ["image"] * 3
    assert used == seeds


@pytest.fixture
def route(server, monkeypatch):
    """Calls the image route and returns the arguments that its handler gets."""
    calls = []
    handler = types.SimpleNamespace(handle_request=lambda **kwargs: calls.append(kwargs) or "handled")
    monkeypatch.setattr(sys.modules["rkllama.api.server_utils"], "GenerateImageEndpointHandler", handler, raising=False)

    def call(**fields):
        request = FakeRequest("/v1/images/generations", {"model": "good", "prompt": "a cat", **fields})
        monkeypatch.setattr(server, "request", request)
        assert server.generate_image_openai() == "handled"
        return calls[-1]

    call.calls = calls
    return call


@pytest.mark.parametrize("fields", [{}, {"seed": None}], ids=["missing", "null"])
def test_a_request_without_a_seed_gets_a_random_one_of_32_bits(route, server, monkeypatch, fields):
    monkeypatch.setattr(server.random, "randrange", lambda stop: ("random below", stop))
    assert route(**fields)["seed"] == ("random below", 2**32)


@pytest.mark.parametrize("seed", [0, 7])
def test_a_given_seed_reaches_the_handler(route, seed):
    assert route(seed=seed)["seed"] == seed


class AnyModule(types.ModuleType):
    __path__ = []

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        value = type(name, (), {"__init__": lambda self, *args, **kwargs: None})
        setattr(self, name, value)
        return value


@pytest.fixture
def image_generator(monkeypatch):
    """The real image_generator.py with fake packages."""
    _install_fakes()
    for name in ("numpy", "PIL", "torch", "transformers", "diffusers", "diffusers.schedulers",
                 "diffusers.pipelines", "diffusers.pipelines.pipeline_utils", "rknnlite", "rknnlite.api"):
        monkeypatch.setitem(sys.modules, name, AnyModule(name))
    sys.modules["torch"].no_grad = lambda: lambda function: function
    sys.modules["numpy"].random = types.SimpleNamespace(RandomState=lambda seed: ("RandomState", seed))
    spec = importlib.util.spec_from_file_location("rkllama.api.image_generator_under_test",
                                                  SRC / "rkllama" / "api" / "image_generator.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def pipeline(image_generator, tmp_path):
    """Calls the real generate_image and returns the arguments of the pipeline call, with the seed
    that torch had before it."""
    module, torch_seeds, seen = image_generator, [None], {}
    sys.modules["torch"].manual_seed = torch_seeds.append
    module.LCMScheduler = types.SimpleNamespace(from_config=lambda config: None)
    module.RKNN2Model = lambda *args: None
    module.CLIPTokenizer = types.SimpleNamespace(from_pretrained=lambda *args, **kwargs: None)

    def run(**kwargs):
        seen.update(kwargs, torch_seed=torch_seeds[-1])
        return ["image"]

    module.RKNNLatentConsistencyModelPipeline = lambda **kwargs: run
    (tmp_path / "scheduler").mkdir()
    (tmp_path / "scheduler" / "scheduler_config.json").write_text("{}")

    def call(size="512x512", seed=7):
        assert module.generate_image(str(tmp_path), "a cat", size, seed, 4, 7.5) == "image"
        return seen

    return call


def test_the_seed_sets_the_first_latents_and_the_noise_between_the_steps(pipeline):
    seen = pipeline(seed=7)
    assert seen["generator"] == ("RandomState", 7)
    assert seen["torch_seed"] == 7


TOKENIZER_FILES = ("merges.txt", "vocab.json", "tokenizer_config.json")
XL, DREAMSHAPER = "stabilityai/stable-diffusion-xl-base-1.0", "SimianLuo/LCM_Dreamshaper_v7"


@pytest.mark.parametrize("folders, expected", [
    ([], [(DREAMSHAPER, "tokenizer")]),
    (["tokenizer"], ["tokenizer"]),
    (["text_encoder_2"], [(XL, "tokenizer"), (XL, "tokenizer_2")]),
    (["text_encoder_2", "tokenizer"], ["tokenizer", (XL, "tokenizer_2")]),
    (["text_encoder_2", "tokenizer", "tokenizer_2"], ["tokenizer", "tokenizer_2"]),
])
def test_the_tokenizer_of_the_model_folder_goes_before_hugging_face(pipeline, image_generator, tmp_path, folders, expected):
    for folder in folders:
        (tmp_path / folder).mkdir()
        for name in TOKENIZER_FILES:
            (tmp_path / folder / name).touch()
    loaded, used = [], {}

    def from_pretrained(source, subfolder=None):
        loaded.append((source, subfolder) if subfolder else os.path.relpath(source, tmp_path))
        return loaded[-1]

    image_generator.CLIPTokenizer.from_pretrained = from_pretrained
    run = image_generator.RKNNLatentConsistencyModelPipeline()
    image_generator.RKNNLatentConsistencyModelPipeline = lambda **kwargs: used.update(kwargs) or run
    pipeline()
    assert loaded == expected
    assert [used["tokenizer"], used["tokenizer_2"]] == (expected + [None])[:2]


@pytest.mark.parametrize("name", TOKENIZER_FILES)
def test_an_incomplete_tokenizer_folder_names_the_missing_file(pipeline, tmp_path, name):
    (tmp_path / "tokenizer").mkdir()
    for other in set(TOKENIZER_FILES) - {name}:
        (tmp_path / "tokenizer" / other).touch()
    with pytest.raises(FileNotFoundError, match=f"^The folder tokenizer of the image model has no {name}$"):
        pipeline()


def test_the_size_is_width_x_height(pipeline):
    seen = pipeline(size="768x512")
    assert (seen["width"], seen["height"]) == (768, 512)


@pytest.mark.parametrize("field, value, message", [
    *[("n", value, "n must be an integer from 1 to 10") for value in (0, 11, -1, True, 2.0, "2", [2])],
    *[("output_format", value, "output_format must be one of png, jpeg, webp, gif")
      for value in ("svg", "jpg", "x/y", "", 1, ["png"])],
    *[("seed", value, "seed must be an integer or null") for value in ("7", 1.5, True, [7])],
])
def test_an_invalid_field_answers_400_before_the_generation(route, server, field, value, message):
    with pytest.raises(server.ApiError) as info:
        route(**{field: value})
    error = info.value
    assert (error.status, error.message, error.type, error.param) == (400, message, "invalid_request_error", field)
    assert route.calls == []


def refusal(server, route, **fields):
    """The status, type, param and message of the error that the route raises."""
    with pytest.raises(server.ApiError) as info:
        route(**fields)
    return info.value.status, info.value.type, info.value.param, info.value.message


@pytest.mark.parametrize("field, values, message", [
    ("prompt", (None, 5, ["a cat"]), "prompt must be a string"),
    ("size", (512, "512", "", "0x512", "512x0", "-512x512", "512x512x3", "512x512\n", "0512x512", "512X512", "a 512x512",
              [512, 512]), "size must be <width>x<height>, auto or null"),
    ("num_inference_steps", (0, -1, 4.0, "4", True, [4]), "num_inference_steps must be a positive integer or null"),
    ("guidance_scale", ("7.5", True, [7.5]), "guidance_scale must be a number or null"),
])
def test_wrong_values_answer_400_before_the_generation(route, server, field, values, message):
    expected = (400, "invalid_request_error", field, message)
    for value in values:
        assert (value, refusal(server, route, **{field: value})) == (value, expected)
    assert refusal(server, route, model="missing", **{field: values[0]}) == expected
    assert route.calls == []


def test_a_request_without_a_prompt_answers_400_and_an_empty_prompt_is_valid(route, server, monkeypatch):
    assert route(prompt="")["prompt"] == ""
    monkeypatch.setattr(server, "request", FakeRequest("/v1/images/generations", {"model": "good"}))
    with pytest.raises(server.ApiError) as info:
        server.generate_image_openai()
    assert (info.value.status, info.value.param) == (400, "prompt")


def test_valid_steps_and_a_valid_scale_reach_the_handler(route):
    for fields, expected in [
        ({}, (4, 7.5)),
        ({"num_inference_steps": None, "guidance_scale": None}, (4, 7.5)),
        ({"num_inference_steps": 1, "guidance_scale": 0}, (1, 0)),
        ({"num_inference_steps": 8, "guidance_scale": 1.5}, (8, 1.5)),
    ]:
        call = route(**fields)
        assert (call["num_inference_steps"], call["guidance_scale"]) == expected


def rknn_file(*sizes, start=b"RKNN"):
    """A file as rknn-toolkit2 2.3.2 writes it: much data, then a JSON text at the end."""
    # The JSON text of a real decoder has about 1000 bytes
    text = json.dumps({"connection": [], "graph": "x" * 2000, "norm_tensor": [{"size": size} for size in sizes]},
                      separators=(",", ":"))
    return start + bytes(2**21) + text.encode()


def write_decoder(model_dir, content):
    (model_dir / "vae_decoder").mkdir(exist_ok=True)
    (model_dir / "vae_decoder" / "model.rknn").write_bytes(content)


LATENT, IMAGE = [1, 4, 64, 96], [1, 3, 512, 768]
SEVERAL_SIZES = rknn_file(LATENT, IMAGE, start=b"RKNN" + bytes(70000) + b"dynamic_shape\0")


def test_the_model_size_is_the_default_and_the_only_valid_size(route, server, tree):
    write_decoder(tree / "models" / "good", rknn_file(LATENT, IMAGE))

    for fields in ({}, {"size": None}, {"size": "auto"}, {"size": "768x512"}):
        assert (fields, route(**fields)["size"]) == (fields, "768x512")
    route.calls.clear()
    for size in ("512x768", "512x512"):
        assert refusal(server, route, size=size) == (
            400, "invalid_request_error", "size", "size must be 768x512 for the model 'good'")
    assert route.calls == []


def test_a_model_of_unknown_size_takes_each_size_and_defaults_to_512x512(route, tree):
    write_decoder(tree / "models" / "good", SEVERAL_SIZES)
    assert [route(size=size)["size"] for size in (None, "auto", "256x1024")] == ["512x512", "512x512", "256x1024"]


def test_a_decoder_that_does_not_show_one_size_gives_none(server, tmp_path, caplog):
    assert server.image_model_size(tmp_path) is None
    assert "Cannot read the image size of" in caplog.text

    for content in (
        b"",
        rknn_file(LATENT, IMAGE)[:-9],
        b"RKNN" + bytes(2**21),
        b'{"connection":[]}',
        b'{"connection":[],"norm_tensor":[5]}',
        rknn_file(LATENT),
        rknn_file(IMAGE, [1, 3, 512, 512]),
        rknn_file([1, 3, 0, 0]),
        rknn_file([1, 3, "a", "b"]),
        rknn_file([1, 3, 512.0, 512.0]),
        b'{"connection":' + b"[" * 50000,
    ):
        caplog.clear()
        write_decoder(tmp_path, content)
        assert (content[-60:], server.image_model_size(tmp_path)) == (content[-60:], None)
        assert "Cannot read the image size of" in caplog.text

    caplog.clear()
    write_decoder(tmp_path, SEVERAL_SIZES)
    assert server.image_model_size(tmp_path) is None
    assert caplog.text == ""


@pytest.mark.parametrize("fields, expected", [
    ({}, (1, "png")),
    ({"n": None, "output_format": None}, (1, "png")),
    ({"n": 1, "output_format": "jpeg"}, (1, "jpeg")),
    ({"n": 10, "output_format": "webp"}, (10, "webp")),
    ({"output_format": "gif"}, (1, "gif")),
])
def test_a_valid_count_and_format_reach_the_handler(route, fields, expected):
    call = route(**fields)
    assert (call["num_images"], call["output_format"]) == expected


class FileOnlyImage:
    """The base64 path calls save with a format, so it raises TypeError here."""

    def save(self, path):
        with open(path, "wb") as f:
            f.write(b"image")


def test_a_url_answer_saves_the_image_and_builds_no_base64(generate, env, monkeypatch, tmp_path):
    monkeypatch.setattr(env.worker_mod.rkllama.config, "get_path", lambda key: str(tmp_path / key))

    _, status, body = generate(lambda *args: FileOnlyImage(), timeout=20, response_format="url")

    assert status == 200
    [saved] = (tmp_path / "models" / MODEL / "images").iterdir()
    assert body["data"] == [{"url": f"http://rkllama:8080/files/{MODEL}/images/{saved.name}"}]
    assert saved.read_bytes() == b"image"


def test_the_image_url_starts_with_the_host_of_the_request(route, monkeypatch):
    monkeypatch.setattr(FakeRequest, "host_url", "http://rkllama:8080/")
    assert route(response_format="url")["base_url"] == "http://rkllama:8080/"
