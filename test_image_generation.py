import importlib.util
import json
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
from test_worker_pipe_guard import SRC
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


class FakeImage:
    def save(self, target, format):
        target.write(b"image")


def test_a_failed_image_process_answers_500_without_the_wait_for_the_timeout(generate, caplog):
    def fail(*args):
        raise RuntimeError("no outputs")

    # A process whose death is not seen gives a 504 after these 20 seconds
    _, status, body = generate(fail, timeout=20)

    assert status == 500
    assert body == {"error": {"message": f"The image generation of model '{MODEL}' failed. Check the rkllama server log.",
                              "type": "api_error", "param": None, "code": None}}
    assert f"The image generation of model {MODEL} failed: its process exited (exitcode=1)" in caplog.text
    assert [p.exitcode for p in generate.processes] == [1]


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
def pipeline(monkeypatch, tmp_path):
    """Calls the real generate_image and returns the arguments of the pipeline call, with the seed
    that torch had before it."""
    for name in ("numpy", "PIL", "torch", "transformers", "diffusers", "diffusers.image_processor",
                 "diffusers.loaders", "diffusers.models", "diffusers.models.lora", "diffusers.schedulers",
                 "diffusers.utils", "diffusers.utils.torch_utils", "diffusers.pipelines",
                 "diffusers.pipelines.pipeline_utils", "diffusers.pipelines.stable_diffusion",
                 "diffusers.pipelines.stable_diffusion_xl",
                 "diffusers.pipelines.stable_diffusion_xl.pipeline_output", "rknnlite", "rknnlite.api"):
        monkeypatch.setitem(sys.modules, name, AnyModule(name))
    torch_seeds, seen = [None], {}
    sys.modules["diffusers.utils"].is_torch_xla_available = lambda: False
    sys.modules["diffusers.utils"].replace_example_docstring = lambda doc: lambda function: function
    sys.modules["torch"].no_grad = lambda: lambda function: function
    sys.modules["torch"].manual_seed = torch_seeds.append
    sys.modules["numpy"].random = types.SimpleNamespace(RandomState=lambda seed: ("RandomState", seed))

    spec = importlib.util.spec_from_file_location("_test_image_generator",
                                                  SRC / "rkllama" / "api" / "image_generator.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.LCMScheduler = types.SimpleNamespace(from_config=lambda config: None)
    module.RKNN2Model = lambda *args: None
    module.CLIPTokenizer = types.SimpleNamespace(from_pretrained=lambda *args, **kwargs: None)

    def run(**kwargs):
        seen.update(kwargs, torch_seed=torch_seeds[-1])
        return {"images": ["image"]}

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
