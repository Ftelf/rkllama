import json
import os
import signal
import socket
import threading
import time

import pytest

from test_dead_worker import env  # noqa: F401 (fixture)
from test_image_generation import FakeImage, MODEL, generate  # noqa: F401 (fixture)
from test_tool_calls import _server_utils, answer_of


@pytest.fixture
def images(env, monkeypatch):  # noqa: F811
    """Sends an image request through the real handler and WorkerManager. ``images.run`` stands for the
    image process: it gets the model name and the seed."""
    server_utils = _server_utils(monkeypatch, [])
    monkeypatch.setattr(server_utils.variables, "worker_manager_rkllm", env.manager)

    class Images:
        sm = server_utils

        def limit(self, seconds):
            monkeypatch.setattr(env.worker_mod.rkllama.config, "get", lambda *a, **k: str(seconds))

        def run(self, name, seed):
            self.runs.append((name, seed))
            return FakeImage()

        def __call__(self, model=MODEL, n=1):
            response, status = answer_of(server_utils, lambda: server_utils.GenerateImageEndpointHandler.handle_request(
                model_name=model, prompt="a cat", stream=False, size="512x512", response_format="b64_json",
                output_format="png", num_images=n, seed=1, num_inference_steps=4, guidance_scale=7.5,
                base_url="http://rkllama:8080/"), openai=True)
            return response, status, json.loads(response.get_data())

    call = Images()
    call.runs = []
    call.limit(20)
    monkeypatch.setattr(env.worker_mod, "run_rknn_process",
                        lambda name, task, model_input: call.run(name, model_input[3]))
    return call


def test_a_second_image_request_starts_after_the_last_image_of_the_first(images, env, monkeypatch):  # noqa: F811
    first_runs, overlap = threading.Event(), threading.Event()
    log, answers = [], {}

    def run(name, seed):
        log.append(f"{name} {seed} start")
        if name == "first":
            first_runs.set()
            overlap.wait(0.5)
        else:
            overlap.set()
        log.append(f"{name} {seed} end")
        return FakeImage()

    images.run = run
    monkeypatch.setattr(env.manager, "unload_all_rknn_models_from_memory",
                        lambda: log.append("unload"))

    def request(name):
        answers[name] = images(name, n=2)[1]

    threads = [threading.Thread(target=request, args=(name,), daemon=True) for name in ("first", "second")]
    threads[0].start()
    assert first_runs.wait(10)
    threads[1].start()
    for thread in threads:
        thread.join(10)

    assert answers == {"first": 200, "second": 200}
    assert log == [line for name in ("first", "second") for line in (
        "unload", f"{name} 1 start", f"{name} 1 end", f"{name} 2 start", f"{name} 2 end")]


def test_a_request_that_waits_too_long_for_another_image_request_answers_504(images, env):  # noqa: F811
    images.limit(1)
    env.manager.image_lock.acquire()
    # Without a limit, the request gets the lock after 5 s and answers 200
    release = threading.Timer(5, env.manager.image_lock.release)
    release.start()
    response, status, body = images()
    release.cancel()

    assert status == 504
    assert (body["error"]["type"], body["error"]["code"]) == ("api_error", "timeout")
    assert "waited 1 seconds" in body["error"]["message"] and "another image request" in body["error"]["message"]
    assert response.headers["x-should-retry"] == "false"
    assert images.runs == []


@pytest.mark.parametrize("busy", [True, False], ids=["lock-held", "lock-free"])
def test_a_client_that_left_gets_no_image(images, env, monkeypatch, busy):  # noqa: F811
    images.limit(5)
    server_end, client_end = socket.socketpair()
    monkeypatch.setattr(images.sm, "_client_socket", lambda: server_end)
    with server_end, client_end:
        if busy:
            env.manager.image_lock.acquire()
            threading.Timer(0.4, client_end.close).start()
        else:
            client_end.close()
        _, status, _ = images()

    assert status == 499
    assert images.runs == []
    assert env.manager.image_lock.locked() is busy


def test_a_failed_image_frees_the_lock(images):
    def fail(name, seed):
        raise RuntimeError("no image")

    images.run = fail
    assert images()[1] == 500
    del images.run
    assert images()[1] == 200


def test_an_unload_of_all_models_does_not_turn_images_off(images, env):  # noqa: F811
    env.manager.stop_all(reason="api")
    assert images()[1] == 200


def test_a_server_stop_starts_no_image_for_a_request_that_waits(images, env, monkeypatch):  # noqa: F811
    answers = []
    waiting = threading.Thread(target=lambda: answers.append(images()[1]), daemon=True)

    def kill():
        # As the request whose image process was killed
        env.manager.image_lock.release()
        waiting.join(10)
        return set()

    monkeypatch.setattr(env.worker_mod, "_kill_child_processes", kill)
    env.manager.image_lock.acquire()
    waiting.start()
    env.manager.stop_all()

    assert answers == [500]
    assert images.runs == []


def _ignore_sigterm(seconds, close_files=False):
    def run(*args):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        if close_files:
            os.closerange(3, 256)
        time.sleep(seconds)
        os._exit(0)
    return run


def test_the_answer_of_a_timeout_waits_for_the_exit_of_a_slow_image_process(generate, env, monkeypatch, caplog):  # noqa: F811
    monkeypatch.setattr(env.worker_mod, "DEAD_WORKER_EXIT_WAIT_SECONDS", 0.2)
    _, status, _ = generate(_ignore_sigterm(2), timeout=1)

    assert status == 504
    assert generate.processes[0].exitcode == 0
    assert "still alive" not in caplog.text


@pytest.mark.parametrize("close_files, expected", [(False, 504), (True, 500)], ids=["runs-on", "closed-its-files"])
def test_an_image_process_that_does_not_exit_is_logged_with_its_pid(generate, env, monkeypatch, caplog, close_files, expected):  # noqa: F811
    monkeypatch.setattr(env.worker_mod, "DEAD_WORKER_EXIT_WAIT_SECONDS", 0.2)
    monkeypatch.setattr(env.worker_mod, "IMAGE_EXIT_WAIT_SECONDS", 0.3)
    _, status, _ = generate(_ignore_sigterm(5, close_files), timeout=1)

    assert status == expected
    [warning] = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert f"pid {generate.processes[0].pid}" in warning and "0.3 s" in warning
    assert not env.manager.image_lock.locked()
