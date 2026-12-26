"""The launch of llama-server with a real child process. The stand-in for llama-server is a script with
the name taskset, because rkllama starts llama-server through taskset."""
import logging
import signal
import socket
import subprocess
import sys
import threading
import time
import types

import pytest
import requests

from test_model_loading import _fresh_worker_module

MODEL = "tiny-gguf"

# Logs 100 KB before it listens and 100 KB for each request
SERVER = f"""#!{sys.executable} -IS
import os, socket, sys
def log(text):
    for fd in (1, 2):
        os.write(fd, (text + b" " + b"x" * 1000 + b"\\n") * 50)
log(b"loading")
server = socket.create_server(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])))
while True:
    client, _ = server.accept()
    client.recv(65536)
    log(b"prompt text")
    client.sendall(b"HTTP/1.1 200 OK\\r\\nContent-Length: 0\\r\\nConnection: close\\r\\n\\r\\n")
    client.close()
"""

MEMORY_ERROR = r"""#!/bin/sh
printf '\377\n'
echo 'RKNPU ERROR: Out of memory in allowed IOMMU domains' >&2
i=0
while [ $i -lt 3000 ]; do echo "line $i"; i=$((i+1)); done
exit 1
"""

BAD_ARGUMENT = """#!/bin/sh
echo 'error: invalid argument: --no-such-flag' >&2
exit 1
"""

HANGING = """#!/bin/sh
echo 'loading the model'
exec /bin/sleep 60
"""


@pytest.fixture
def launch(monkeypatch, tmp_path):
    _, worker_mod = _fresh_worker_module()
    import rkllama.api.model_utils as model_utils
    started = []
    settings = {"max_seconds_waiting_worker_response": 20}

    class RecordedPopen(subprocess.Popen):
        def __init__(self, cmd, env=None, **kwargs):
            super().__init__(cmd, env=env, **kwargs)
            self.domains = env["RKNPU_DOMAINS"]
            started.append(self)

    monkeypatch.setattr(worker_mod, "subprocess", types.SimpleNamespace(
        Popen=RecordedPopen, PIPE=subprocess.PIPE, STDOUT=subprocess.STDOUT, TimeoutExpired=subprocess.TimeoutExpired))
    monkeypatch.setattr(worker_mod, "time", types.SimpleNamespace(sleep=lambda seconds: None, monotonic=time.monotonic))
    monkeypatch.setattr(model_utils, "time", types.SimpleNamespace(sleep=lambda seconds: time.sleep(0.02), time=time.time))
    monkeypatch.setattr(worker_mod, "get_model_size", lambda name: 0)
    monkeypatch.setattr(worker_mod, "is_gguf_model", lambda name: True)
    real_get = worker_mod.rkllama.config.get
    monkeypatch.setattr(worker_mod.rkllama.config, "get",
                        lambda section, key, *args: settings[key] if key in settings else real_get(section, key, *args))
    monkeypatch.setattr(worker_mod.rkllama.config, "get_path", lambda *args, **kwargs: "/fake/bin")
    # Popen looks for taskset in the PATH of the environment that it passes on
    (tmp_path / "config.ini").write_text(f"[ENV]\nPATH = {tmp_path}\n")

    worker = worker_mod.Worker(MODEL, 9)
    with socket.create_server(("127.0.0.1", 0)) as free:
        worker.worker_model_info.llama_cpp_port = free.getsockname()[1]

    def load(script, domains=(9,)):
        if script is not None:
            (tmp_path / "taskset").write_text(script)
            (tmp_path / "taskset").chmod(0o755)
        return worker.create_worker_process(list(domains), str(tmp_path / "m.gguf"), str(tmp_path))

    yield types.SimpleNamespace(load=load, worker=worker, module=worker_mod, started=started, settings=settings)
    for process in started:
        process.kill()
        process.wait()
    worker.task_queue.close()
    worker.task_queue.join_thread()


def _errors(caplog):
    """The ERROR lines, each with its exception."""
    return [record.getMessage() + (f": {record.exc_info[1]}" if record.exc_info else "")
            for record in caplog.records if record.levelno == logging.ERROR]


def test_a_llama_server_that_logs_much_loads_and_answers_each_request(launch, caplog):
    caplog.set_level(logging.DEBUG, logger="rkllama")

    assert launch.load(SERVER) is True
    [reader] = [thread for thread in threading.enumerate() if isinstance(thread, launch.module.LlamaServerOutput)]
    for _ in range(12):
        url = f"http://localhost:{launch.worker.worker_model_info.llama_cpp_port}/"
        assert requests.get(url, timeout=10).status_code == 200

    launch.worker.process.kill()
    reader.join(10)
    assert not reader.is_alive()
    assert {record.levelno for record in caplog.records if "prompt text" in record.getMessage()} == {logging.DEBUG}


def test_a_memory_error_before_many_lines_gives_a_try_with_one_more_domain(launch, caplog):
    assert launch.load(MEMORY_ERROR, domains=[9, 8]) is False

    assert [process.domains for process in launch.started] == ["9", "9,8"]
    assert any("do not fit the NPU domains [9, 8]" in message for message in _errors(caplog))


def test_a_llama_server_that_exits_is_logged_with_its_output(launch, caplog):
    assert launch.load(BAD_ARGUMENT) is False

    assert _errors(caplog) == [
        "Unexpected exception in llama-server process: error: invalid argument: --no-such-flag\n",
        f"Cannot load the GGUF model {MODEL}: Llama.cpp worker not initialized."]


def test_a_missing_taskset_is_named_in_the_log(launch, caplog):
    assert launch.load(None) is False

    [error] = _errors(caplog)
    assert error.startswith(f"Cannot load the GGUF model {MODEL}: ") and "'taskset'" in error


def test_an_error_after_the_start_leaves_no_llama_server(launch, caplog):
    launch.settings["max_seconds_waiting_worker_response"] = 0

    assert launch.load(HANGING) is False

    assert _errors(caplog) == [f"Cannot load the GGUF model {MODEL}: max_wait must be a positive number"]
    assert [process.returncode for process in launch.started] == [-signal.SIGKILL]


def test_a_llama_server_that_never_answers_is_logged_as_a_timeout_and_killed(launch, caplog):
    launch.settings["max_seconds_waiting_worker_response"] = 1

    assert launch.load(HANGING) is False

    assert _errors(caplog) == [
        "Timeout waiting for llama-server process to start: loading the model\n",
        f"Cannot load the GGUF model {MODEL}: Llama.cpp worker not initialized."]
    assert [process.returncode for process in launch.started] == [-signal.SIGKILL]
