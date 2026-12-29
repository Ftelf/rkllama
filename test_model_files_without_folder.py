import json
import threading
import types

import pytest

from test_model_path_containment import _answer, _snapshot, manager, server, tree  # noqa: F401 (fixtures)


@pytest.fixture
def models(tree):
    """The model `good`, model files without a folder, and names that only look like model files."""
    models = tree / "models"
    (models / "b.gguf").write_bytes(b"b")
    (models / "a.rkllm").write_bytes(b"a")
    (models / "linked.gguf").symlink_to(tree / "victim" / "keep.txt")
    (models / "notes.txt").write_text("")
    (models / "folder.gguf").mkdir()
    (models / "folder.gguf" / "x.gguf").write_bytes(b"")
    return models


def _list(server, monkeypatch):
    response, status = _answer(server, monkeypatch, "list_models", "/models", {})
    return status, sorted(json.loads(response.response)["models"])


def _join_cleanup():
    for thread in threading.enumerate():
        if thread.name == "part-file-cleanup":
            thread.join(10)


def _start(server, monkeypatch, at_run=_join_cleanup):
    """Run main() of the server up to app.run, and return the warnings that it logged before."""
    import rkllama.config
    warnings = []
    runs = []
    settings = {"processor": "rk3588"}
    monkeypatch.setattr("sys.argv", ["rkllama_server"])
    monkeypatch.setattr(rkllama.config, "load_args", lambda args: None)
    monkeypatch.setattr(rkllama.config, "validate", lambda: True)
    monkeypatch.setattr(rkllama.config, "get", lambda section, key, default=None: settings.get(key, default))
    monkeypatch.setattr(server.os, "getuid", lambda: 1000)
    monkeypatch.setattr(server.logger, "warning", lambda message: warnings.append(message))
    monkeypatch.setattr(server, "app", types.SimpleNamespace(run=lambda **kwargs: (at_run(), runs.append(list(warnings)))))
    server.main()
    [before_run] = runs
    assert warnings == before_run
    return warnings


def test_the_model_list_changes_no_file(server, monkeypatch, tree, models):
    before = _snapshot(tree)
    assert _list(server, monkeypatch) == (200, ["folder.gguf", "good"])
    assert _snapshot(tree) == before


def test_two_model_lists_at_the_same_time_are_both_200(server, monkeypatch, models):
    listdir = server.os.listdir
    second = []

    def listdir_then_second_request(path):
        names = listdir(path)
        monkeypatch.setattr(server.os, "listdir", listdir)
        second.append(_list(server, monkeypatch))
        return names

    monkeypatch.setattr(server.os, "listdir", listdir_then_second_request)
    first = _list(server, monkeypatch)
    assert [first] == second == [(200, ["folder.gguf", "good"])]


def test_the_start_logs_one_warning_for_the_files_without_a_folder(server, monkeypatch, tree, models):
    before = _snapshot(tree)
    [warning] = _start(server, monkeypatch)
    assert "['a.rkllm', 'b.gguf', 'linked.gguf']" in warning
    assert f"{models}/<model name>/<file>" in warning
    assert _snapshot(tree) == before


@pytest.mark.parametrize("missing", [False, True], ids=["only-folders", "no-models-directory"])
def test_the_start_without_such_files_logs_no_warning(server, monkeypatch, tree, missing):
    if missing:
        (tree / "models").rename(tree / "moved")
    assert _start(server, monkeypatch) == []


def test_a_models_directory_that_cannot_be_listed_does_not_stop_the_start(server, monkeypatch, models):
    def listdir(path):
        raise PermissionError(13, "Permission denied", path)

    monkeypatch.setattr(server.os, "listdir", listdir)
    [warning] = _start(server, monkeypatch)
    assert "cannot be listed" in warning and str(models) in warning


def test_the_start_without_a_models_path_logs_no_warning(server, monkeypatch, tree):
    import rkllama.config
    monkeypatch.setattr(rkllama.config, "get_path", lambda key: None)
    assert _start(server, monkeypatch) == []
