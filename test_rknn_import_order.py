"""
Off-device regression test for issue #215: the RKNN worker must import the
audio models (whisper, transformers, torch) before rknnlite.

On the board the level name WARNING is missing in the worker once rknnlite is
in use (which rknnlite step removes it is unverified), and torch's import-time
logger.setLevel('WARNING') then raises ValueError, so every speech request of
an MMS-TTS worker failed with HTTP 500. The fakes below replay that mechanism:
importing the fake rknnlite removes the name WARNING, importing the fake audio
package calls setLevel('WARNING'). Import order is recorded too.

Uses the fake-module harness from test_worker_pipe_guard.py; the worker runs
in-process (its fork-only setup steps are no-ops here).
"""
import importlib.abc
import importlib.util
import logging
import queue
import sys
import types

import pytest

from test_worker_pipe_guard import _install_fakes, _load_worker_module


class _FakeRKNNLite:
    def __init__(self, verbose=False):
        pass

    def load_rknn(self, path):
        pass

    def init_runtime(self):
        pass

    def release(self):
        pass


def _exec_audio(module, imported):
    imported.append(module.__name__)
    # What torch/fx/passes/utils/matcher_utils.py does at import time
    logging.getLogger("fake.torch.matcher_utils").setLevel("WARNING")


def _exec_rknn_lite(module, imported):
    imported.append(module.__name__)
    # What the board shows once rknnlite is in use: the level name WARNING is gone
    logging._nameToLevel.pop("WARNING", None)
    module.RKNNLite = _FakeRKNNLite


class _Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Serves the two modules whose import order matters and records it."""

    def __init__(self, imported):
        self.imported = imported
        self.execs = {
            "rkllama.api.models.audio": _exec_audio,
            "rknnlite.api.rknn_lite": _exec_rknn_lite,
        }

    def find_spec(self, name, path=None, target=None):
        if name in self.execs:
            return importlib.util.spec_from_loader(name, self)
        return None

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        self.execs[module.__name__](module, self.imported)


@pytest.fixture
def worker(monkeypatch):
    _install_fakes()
    worker_mod = _load_worker_module()
    for step in ("_reopen_inherited_streams", "_reset_inherited_signal_handlers", "_set_parent_death_signal"):
        monkeypatch.setattr(worker_mod, step, lambda: None)
    monkeypatch.setattr(worker_mod, "get_rknn_onnx_files_from_model", lambda model_dir: ["model.rknn"])

    # Own copy of the level-name table, so the fake rewrite cannot leak into other tests
    monkeypatch.setattr(logging, "_nameToLevel", dict(logging._nameToLevel))

    models_pkg = types.ModuleType("rkllama.api.models")
    models_pkg.__path__ = []
    rknnlite_pkg = types.ModuleType("rknnlite")
    rknnlite_pkg.__path__ = []
    rknnlite_api = types.ModuleType("rknnlite.api")
    rknnlite_api.__path__ = []
    for name, module in {
        "rkllama.api.models": models_pkg,
        "rknnlite": rknnlite_pkg,
        "rknnlite.api": rknnlite_api,
        "onnxruntime": types.ModuleType("onnxruntime"),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    # setitem first, so teardown also removes the fakes the finder puts there
    # (delitem with raising=False records no undo for an absent key)
    for name in ("rkllama.api.models.audio", "rknnlite.api.rknn_lite"):
        monkeypatch.setitem(sys.modules, name, None)
        monkeypatch.delitem(sys.modules, name)

    imported = []
    finder = _Finder(imported)
    monkeypatch.setattr(sys, "meta_path", [finder] + sys.meta_path)
    return types.SimpleNamespace(mod=worker_mod, imported=imported, finder=finder)


def test_rknn_worker_imports_audio_models_before_rknnlite(worker):
    task_queue, result_queue = queue.Queue(), queue.Queue()
    task_queue.put((None, worker.mod.WORKER_TASK_UNLOAD_MODEL, None))

    # Without the early import the order assertion fails; with the import after rknnlite
    # the fake audio import raises ValueError: Unknown level: 'WARNING' (the board's error)
    # and the worker reports WORKER_TASK_ERROR
    worker.mod.run_rknn_worker("mms-tts-eng", task_queue, result_queue, "unused")

    assert worker.imported == ["rkllama.api.models.audio", "rknnlite.api.rknn_lite"]
    assert result_queue.get_nowait() == worker.mod.WORKER_TASK_FINISHED


def test_rknn_worker_reports_a_failed_audio_import_at_once(worker):
    """A missing audio dependency must end the load with WORKER_TASK_ERROR, not kill the
    process silently and leave the server waiting for the load timeout."""
    def broken_audio(module, imported):
        raise ImportError("No module named 'whisper'")

    worker.finder.execs["rkllama.api.models.audio"] = broken_audio
    task_queue, result_queue = queue.Queue(), queue.Queue()
    # Lets a worker that did not fail leave its task loop, so the test cannot hang
    task_queue.put((None, worker.mod.WORKER_TASK_UNLOAD_MODEL, None))

    worker.mod.run_rknn_worker("mms-tts-eng", task_queue, result_queue, "unused")

    assert result_queue.get_nowait() == worker.mod.WORKER_TASK_ERROR
