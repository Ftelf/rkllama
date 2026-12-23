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
from test_tool_calls import _server_utils, answer_of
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

    def call(generate_image, timeout):
        monkeypatch.setattr(env.worker_mod.rkllama.config, "get", lambda *a, **k: str(timeout))
        monkeypatch.setitem(sys.modules, "rkllama.api.image_generator",
                            types.SimpleNamespace(generate_image=generate_image))
        response, status = answer_of(server_utils, lambda: server_utils.GenerateImageEndpointHandler.handle_request(
            model_name=MODEL, prompt="a cat", stream=False, size="512x512", response_format="b64_json",
            output_format="png", num_images=1, seed=1, num_inference_steps=4, guidance_scale=7.5), openai=True)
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
