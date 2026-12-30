"""The fakes copy two imports of the board. The import of rknnlite replaces the level name tables of
logging with tables of one-letter names. The import of torch calls setLevel("WARNING"), which raises
ValueError with those tables."""
import importlib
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
        return 0

    def init_runtime(self):
        return 0

    def release(self):
        pass


def _exec_audio(module, imported):
    imported.append(module.__name__)
    # As torch/fx/passes/utils/matcher_utils.py, _init_logger, which runs at the import of torch
    logging.getLogger("fake.torch.matcher_utils").setLevel("WARNING")
    # As models/audio/whisper.py, after its import of torch
    importlib.import_module("rknnlite.api.rknn_lite")


def _exec_rknn_lite(module, imported):
    imported.append(module.__name__)
    logging._nameToLevel = {"C": 50, "E": 40, "W": 30, "I": 20, "D": 10}
    logging._levelToName = {level: name for name, level in logging._nameToLevel.items()}
    module.RKNNLite = _FakeRKNNLite


def _exec_vision_encoder(module, imported):
    importlib.import_module("rknnlite.api.rknn_lite")
    module.run_vision_encoder = lambda *args: "embeddings"
    module.BadImage = type("BadImage", (ValueError,), {})


def _exec_image_generator(module, imported):
    importlib.import_module("rknnlite.api.rknn_lite")
    module.generate_image = lambda *args: "image"


class _Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def __init__(self, imported):
        self.imported = imported
        self.execs = {
            "rkllama.api.models.audio": _exec_audio,
            "rknnlite.api.rknn_lite": _exec_rknn_lite,
            "rkllama.api.rknnlite": _exec_vision_encoder,
            "rkllama.api.image_generator": _exec_image_generator,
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

    # The same objects: only the teardown matters, it undoes the change of the fake rknnlite
    for table in ("_levelToName", "_nameToLevel"):
        monkeypatch.setattr(logging, table, getattr(logging, table))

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
    imported = []
    finder = _Finder(imported)
    # setitem first, so that the teardown also removes the fakes that the finder adds: delitem with
    # raising=False records no undo for an absent key
    for name in finder.execs:
        monkeypatch.setitem(sys.modules, name, None)
        monkeypatch.delitem(sys.modules, name)

    monkeypatch.setattr(sys, "meta_path", [finder] + sys.meta_path)
    return types.SimpleNamespace(mod=worker_mod, imported=imported, finder=finder)


def _assert_standard_level_names(worker):
    assert "rknnlite.api.rknn_lite" in worker.imported
    assert logging.getLevelName(logging.INFO) == "INFO"
    logging.getLogger("test.level_names").setLevel("INFO")


def test_rknn_worker_imports_audio_models_before_rknnlite(worker):
    task_queue, result_queue = queue.Queue(), queue.Queue()
    task_queue.put((None, worker.mod.WORKER_TASK_UNLOAD_MODEL, None))

    worker.mod.run_rknn_worker("mms-tts-eng", task_queue, result_queue, "unused")

    assert worker.imported == ["rkllama.api.models.audio", "rknnlite.api.rknn_lite"]
    assert result_queue.get_nowait() == worker.mod.WORKER_TASK_FINISHED


def test_rknn_worker_reports_a_failed_audio_import_at_once(worker):
    """Without an answer, the load waits until max_seconds_waiting_worker_response, also if the process
    is dead."""
    def broken_audio(module, imported):
        raise ImportError("No module named 'whisper'")

    worker.finder.execs["rkllama.api.models.audio"] = broken_audio
    task_queue, result_queue = queue.Queue(), queue.Queue()
    # Ends the task loop of a worker that did not fail, so that the test cannot hang
    task_queue.put((None, worker.mod.WORKER_TASK_UNLOAD_MODEL, None))

    worker.mod.run_rknn_worker("mms-tts-eng", task_queue, result_queue, "unused")

    assert result_queue.get_nowait() == worker.mod.WORKER_TASK_ERROR


def test_rknn_worker_keeps_the_log_level_names(worker):
    task_queue, result_queue = queue.Queue(), queue.Queue()
    task_queue.put((None, worker.mod.WORKER_TASK_UNLOAD_MODEL, None))

    worker.mod.run_rknn_worker("mms-tts-eng", task_queue, result_queue, "unused")

    assert result_queue.get_nowait() == worker.mod.WORKER_TASK_FINISHED
    _assert_standard_level_names(worker)


def test_vision_encoder_keeps_the_log_level_names(worker):
    assert worker.mod.run_encoder(("encoder.rknn", ["image.png"], 448, 448)) == "embeddings"
    _assert_standard_level_names(worker)


def test_image_generator_keeps_the_log_level_names(worker):
    sent = []
    child_conn = types.SimpleNamespace(send=sent.append, close=lambda: None)

    worker.mod.run_image_generator(("sd-model", "a cat", "512x512", 1, 1, 7.5), child_conn)

    assert sent == ["image"]
    _assert_standard_level_names(worker)


def test_a_failed_import_keeps_the_log_level_names(worker):
    def broken_encoder(module, imported):
        importlib.import_module("rknnlite.api.rknn_lite")
        raise ImportError("No module named 'cv2'")

    worker.finder.execs["rkllama.api.rknnlite"] = broken_encoder

    with pytest.raises(ImportError, match="cv2"):
        worker.mod.run_encoder(("encoder.rknn", ["image.png"], 448, 448))
    _assert_standard_level_names(worker)
