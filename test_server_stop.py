"""SIGTERM and SIGINT to a server that has real child processes. This file is also the program of that
server: _serve() builds the real WorkerManager and brings it into the state of the test case. The stand-ins
for the models never end by themselves. A server gets its own process group, so a test finds and kills
also the processes that the server left behind."""
import logging
import multiprocessing
import os
import signal
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import psutil
import pytest

from test_model_loading import env
from test_worker_pipe_guard import _install_fakes, _load_worker_module

FOREVER = 1000


def _wait_for(condition, what, timeout=20):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, f"no {what} within {timeout} s"
        time.sleep(0.01)


# ---- the server process ----

class _Server:
    def __init__(self, folder):
        self.folder = Path(folder)
        multiprocessing.set_start_method("fork")  # the children need the fake modules of this process
        logging.basicConfig(level=logging.INFO, filename=self.folder / "log", format="%(levelname)s %(message)s")
        FakeRKLLM = _install_fakes()
        self.worker_mod = _load_worker_module()
        self.worker_mod._kill_orphaned_workers = lambda: None
        self.worker_mod.is_rkllm_model = lambda name: name.endswith("rkllm")
        self.worker_mod.is_gguf_model = lambda name: name.endswith("gguf")
        self.worker_mod.get_model_size = lambda name: 0
        self._fake_runtime(FakeRKLLM)
        self.manager = self.worker_mod.WorkerManager()

    def _fake_runtime(self, FakeRKLLM):
        def load(runtime, callback, model_path, *args, **kwargs):
            if model_path == "slow":
                self.mark("loading")
                time.sleep(FOREVER)
            if model_path == "with a child that ignores SIGTERM":
                subprocess.Popen(["sleep", str(FOREVER)],
                                 preexec_fn=lambda: signal.signal(signal.SIGTERM, signal.SIG_IGN))

        def run(runtime, *args):
            self.mark("running")
            time.sleep(FOREVER)

        FakeRKLLM.__init__ = load
        FakeRKLLM.run = run
        FakeRKLLM.abort = lambda runtime: self.mark("aborted")
        FakeRKLLM.release = lambda runtime: self.mark("released")

        image_generator = types.ModuleType("rkllama.api.image_generator")
        image_generator.generate_image = run
        sys.modules["rkllama.api.image_generator"] = image_generator

    def mark(self, name):
        (self.folder / name).touch()

    def wait_for_mark(self, name):
        _wait_for((self.folder / name).exists, name)

    def load(self, name, model_path="fast"):
        assert self.manager.add_worker(name, model_path, str(self.folder))

    def start_load(self, name, model_path="slow"):
        threading.Thread(target=self.manager.add_worker, args=(name, model_path, str(self.folder)), daemon=True).start()

    def start_run(self):
        self.load("a.rkllm")
        connection = self.manager.inference("a.rkllm", [1, 2], None, None)
        self.wait_for_mark("running")
        return connection

    def llama_server(self):
        """Use a shell script as llama-server. Its PATH has a taskset that only starts the command."""
        for name, script in {"taskset": 'shift 2; exec "$@"',
                             "llama-server": f'touch "{self.folder}/loading"; exec sleep {FOREVER}'}.items():
            path = self.folder / name
            path.write_text(f"#!/bin/sh\n{script}\n")
            path.chmod(0o755)
        (self.folder / "config.ini").write_text(f"[ENV]\nPATH={self.folder}:/bin:/usr/bin\n")
        self.worker_mod.rkllama.config.set("platform", "processor", "rk3588")
        real_get_path = self.worker_mod.rkllama.config.get_path
        self.worker_mod.rkllama.config.get_path = lambda key, *args: \
            str(self.folder) if key == "llamacpp" else real_get_path(key, *args)

    # Each case returns with the server in the state of the test

    def case_idle(self):
        self.load("a.rkllm", "with a child that ignores SIGTERM")
        self.load("b.rkllm")

    def case_busy(self):
        self.connection = self.start_run()

    def case_aborted_run(self):
        connection = self.start_run()
        connection.request_abort()
        connection.close()
        self.wait_for_mark("aborted")
        assert not self.manager.is_busy("a.rkllm")

    def case_rkllm_load(self):
        self.start_load("a.rkllm")
        self.wait_for_mark("loading")

    def case_rkllm_load_next_to_a_loaded_model(self):
        self.load("b.rkllm")
        self.case_rkllm_load()

    def case_gguf_load(self):
        self.llama_server()
        self.start_load("a.gguf")
        self.wait_for_mark("loading")

    def case_image(self):
        threading.Thread(target=self.manager.generate_image, args=("sd", "dir", "a cat", "512x512", 1, 1, 1, 7.5),
                         daemon=True).start()
        self.wait_for_mark("running")

    def case_dead_worker_with_a_full_queue(self):
        self.connection = self.start_run()
        self.manager.inference("a.rkllm", list(range(200_000)), None, None)
        process = self.manager.workers["a.rkllm"].process
        process.kill()
        process.join(20)
        self.manager.reap_dead_workers()
        assert not self.manager.workers

    def case_load_that_starts_during_the_stop(self):
        self.load("b.rkllm")
        real_wait_procs = psutil.wait_procs

        def wait_procs(*args, **kwargs):
            if not (self.folder / "loading").exists():
                self.case_rkllm_load()
            return real_wait_procs(*args, **kwargs)

        psutil.wait_procs = wait_procs

    def case_survivor(self):
        self.load("a.rkllm")
        pid = self.manager.workers["a.rkllm"].process.pid
        (self.folder / "pid").write_text(str(pid))
        self.worker_mod.KILL_EXIT_WAIT_SECONDS = 1
        psutil.Process.kill = lambda process: None


def _serve(case, folder):
    server = _Server(folder)
    getattr(server, f"case_{case}")()
    server.mark("ready")
    while not (server.folder / "exit").exists():
        time.sleep(0.01)
    sys.exit(3)


# ---- the tests ----

def _group(pgid):
    """The processes of a process group. A zombie has already ended."""
    found = []
    for pid in psutil.pids():
        try:
            if os.getpgid(pid) == pgid and psutil.Process(pid).status() != psutil.STATUS_ZOMBIE:
                found.append(pid)
        except (OSError, psutil.Error):
            continue
    return found


@pytest.fixture
def start(tmp_path):
    servers = []

    def start_server(case):
        with open(tmp_path / "output", "w") as output:
            process = subprocess.Popen([sys.executable, __file__, case, str(tmp_path)], start_new_session=True,
                                       stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT)
        servers.append(process)
        _wait_for(lambda: (tmp_path / "ready").exists() or process.poll() is not None, "start of the server")
        assert process.poll() is None, (tmp_path / "output").read_text()
        return types.SimpleNamespace(process=process, folder=tmp_path)

    yield start_server
    for process in servers:
        for pid in _group(process.pid):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        process.wait(20)


def _ends(server, limit=2):
    """Wait for the end of the server and return its log lines."""
    try:
        server.process.wait(limit)
    except subprocess.TimeoutExpired:
        pytest.fail(f"the server still runs after {limit} s:\n{(server.folder / 'log').read_text()}")
    return (server.folder / "log").read_text().splitlines()


@pytest.mark.parametrize("case, signum, loaded", [
    ("idle", signal.SIGTERM, ["a.rkllm", "b.rkllm"]),
    ("busy", signal.SIGTERM, ["a.rkllm"]),
    ("aborted_run", signal.SIGINT, ["a.rkllm"]),
    ("rkllm_load", signal.SIGINT, []),
    ("rkllm_load_next_to_a_loaded_model", signal.SIGTERM, ["b.rkllm"]),
    ("gguf_load", signal.SIGTERM, []),
    ("image", signal.SIGTERM, []),
    ("dead_worker_with_a_full_queue", signal.SIGTERM, []),
    ("load_that_starts_during_the_stop", signal.SIGTERM, ["b.rkllm"]),
])
def test_a_signal_ends_the_server_and_all_its_children_at_once(start, case, signum, loaded):
    server = start(case)

    server.process.send_signal(signum)
    lines = _ends(server)

    assert server.process.returncode == 0
    assert _group(server.process.pid) == []
    assert f"INFO Received signal {int(signum)}, killing all child processes..." in lines
    assert [line for line in lines if "reason: shutdown" in line] == [
        f"INFO Unloading model {name} (reason: shutdown)" for name in loaded]
    assert lines[-1] == "INFO All child processes are gone."
    assert not (server.folder / "released").exists(), "a worker got an unload task"


def test_a_normal_exit_kills_a_busy_worker_and_keeps_the_exit_code(start):
    server = start("busy")
    (server.folder / "exit").touch()
    _ends(server)
    assert server.process.returncode == 3
    assert _group(server.process.pid) == []


def test_a_request_releases_its_model_except_while_python_exits(monkeypatch):
    _install_fakes()
    worker_mod = _load_worker_module()
    released = []
    connection = worker_mod.TrackedConnection(multiprocessing.Pipe()[0], lambda: released.append(1),
                                              types.SimpleNamespace(process=None))
    with monkeypatch.context() as exiting:
        exiting.setattr(sys, "is_finalizing", lambda: True)
        connection.close()
        assert released == []
    connection.close()
    assert released == [1]


def test_a_process_that_survives_the_kill_is_named_and_the_server_ends(start):
    server = start("survivor")
    pid = (server.folder / "pid").read_text()

    server.process.send_signal(signal.SIGTERM)
    lines = _ends(server)

    assert [line for line in lines if line.startswith("WARNING")] == [
        f"WARNING Child process(es) pid={pid} still alive 1 s after SIGKILL. "
        "They keep their memory and their NPU domain."]
    assert "INFO All child processes are gone." not in lines


class _FakeProcess:
    def __init__(self, kills_to_end=1):
        self.kills = 0
        self.kills_to_end = kills_to_end

    def kill(self):
        if self.kills >= self.kills_to_end:
            raise psutil.NoSuchProcess(1)
        self.kills += 1


def _use_fake_processes(env, monkeypatch, searches):
    """Each search for child processes returns the next list of `searches`, and then nothing."""
    monkeypatch.setattr(env.worker_mod, "psutil", types.SimpleNamespace(
        Error=psutil.Error,
        Process=lambda: types.SimpleNamespace(children=lambda recursive: searches.pop(0) if searches else []),
        wait_procs=lambda processes, timeout: ([], [p for p in processes if p.kills < p.kills_to_end])))


def test_a_grandchild_that_outlives_its_parent_is_killed_again(env, monkeypatch):
    worker, grandchild = _FakeProcess(), _FakeProcess(kills_to_end=2)
    _use_fake_processes(env, monkeypatch, [[worker, grandchild]])

    assert env.worker_mod._kill_child_processes() == set()
    assert (worker.kills, grandchild.kills) == (1, 2)


def test_a_process_that_already_ended_does_not_stop_the_kill_of_the_others(env, monkeypatch):
    ended, others = _FakeProcess(kills_to_end=0), [_FakeProcess(), _FakeProcess()]
    _use_fake_processes(env, monkeypatch, [[ended, *others]])

    assert env.worker_mod._kill_child_processes() == set()
    assert [p.kills for p in others] == [1, 1]


def test_an_error_in_the_stop_is_logged_and_the_server_ends(env, monkeypatch, caplog):
    def fail():
        raise RuntimeError("no process list")

    exits = []
    monkeypatch.setattr(env.worker_mod, "_kill_child_processes", fail)
    monkeypatch.setattr(env.worker_mod.os, "_exit", exits.append)

    env.manager._handle_shutdown_signal(signal.SIGTERM, None)

    assert exits == [0]
    assert "The kill of the child processes failed" in caplog.text and "no process list" in caplog.text


if __name__ == "__main__":
    _serve(*sys.argv[1:])
