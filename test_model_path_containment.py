"""A bad check must not touch files outside the test: no bad name leads out of tmp_path. So the tests
compare the whole tmp_path tree, with a victim directory next to the models directory."""
import json
import logging

import pytest

from test_gguf_proxy_busy import FakeManager, FakeRequest, flask_answer, _load_server


class ManagerSpy(FakeManager):
    def __init__(self):
        super().__init__()
        self.loaded_checks = []

    def exists_model_loaded(self, model_name):
        self.loaded_checks.append(model_name)
        return False

    def unload_when_idle(self, model_name, reason):
        self.loaded_checks.append(model_name)


@pytest.fixture
def manager():
    return ManagerSpy()


@pytest.fixture
def tree(tmp_path):
    root = tmp_path / "root"
    (root / "models" / "good").mkdir(parents=True)
    (root / "models" / "good" / "good.rkllm").write_bytes(b"")
    (root / "victim").mkdir()
    (root / "victim" / "keep.txt").write_text("keep")
    return root


@pytest.fixture
def server(monkeypatch, tmp_path, manager, tree):
    mod = _load_server(monkeypatch, tmp_path, manager)
    import rkllama.config
    models = str(tree / "models")
    monkeypatch.setattr(rkllama.config, "get_path", lambda key: models if key == "models" else str(tmp_path / key))
    return mod


def _snapshot(path):
    return sorted(str(p.relative_to(path)) for p in path.rglob("*"))


def _fill_disk(server, monkeypatch):
    """Let the server write only the first bytes of each text file."""
    def full_disk_open(path, mode="r", *args, **kwargs):
        file = open(path, mode, *args, **kwargs)
        if mode == "w":
            write = file.write

            def write_part(text):
                write(text[:5])
                raise OSError(28, "No space left on device")

            file.write = write_part
        return file

    monkeypatch.setattr(server, "open", full_disk_open, raising=False)


def _call(server, monkeypatch, route, path, body):
    monkeypatch.setattr(server, "request", FakeRequest(path, body))
    return getattr(server, route)()


def _answer(server, monkeypatch, route, path, body):
    return flask_answer(server, lambda: _call(server, monkeypatch, route, path, body))


def assert_invalid_name(err):
    assert (err.status, err.message, err.type, err.param) == (400, "Invalid model name", "invalid_request_error", "model")


def _victim_abs(tree):
    return str(tree / "victim")


# Two names above the limit of 255 bytes ("é" has 2 bytes in UTF-8), and a lone surrogate, which has no
# UTF-8 form. Some filesystem calls raise an exception on them, and on a NUL byte
LONG_BAD = ["a" * 256, "é" * 128, "\ud800"]

# The namespace ends at the first "/", so "a/../.." is the model "../..", and "x/{victim}" is an
# absolute path, for which os.path.join drops the models directory
API_BAD = [".", "..", "ns/.", "ns/..", "a/../..", "a/../victim", "ns/../nope", "x/{victim}",
           "a\0b", "ns/a\0b"] + LONG_BAD
# /rm has no namespaces
RM_BAD = ["", ".", "..", "../victim", "../nope", "{victim}", "a/b", 5, "a\0b"] + LONG_BAD


def _ids(values):
    return [ascii(v)[:6] for v in values]


def _name(template, tree):
    return template.format(victim=_victim_abs(tree)) if isinstance(template, str) else template


@pytest.mark.parametrize("name", API_BAD, ids=_ids(API_BAD))
def test_api_delete_rejects_a_name_outside_the_models_dir(server, monkeypatch, tmp_path, tree, manager, name):
    before = _snapshot(tmp_path)
    with pytest.raises(server.ApiError) as info:
        _call(server, monkeypatch, "delete_model_ollama", "/api/delete", {"name": _name(name, tree)})
    assert_invalid_name(info.value)
    assert _snapshot(tmp_path) == before
    assert manager.loaded_checks == []


@pytest.mark.parametrize("name", RM_BAD, ids=_ids(RM_BAD))
def test_rm_rejects_a_name_outside_the_models_dir(server, monkeypatch, tmp_path, tree, manager, name):
    before = _snapshot(tmp_path)
    with pytest.raises(server.ApiError) as info:
        _call(server, monkeypatch, "rm_model", "/rm", {"model": _name(name, tree)})
    assert_invalid_name(info.value)
    assert _snapshot(tmp_path) == before
    assert manager.loaded_checks == []


MODELFILE = 'FROM="a.rkllm"\nHUGGINGFACE_PATH="o/r"'


@pytest.mark.parametrize("name", API_BAD, ids=_ids(API_BAD))
def test_api_create_rejects_a_name_outside_the_models_dir(server, monkeypatch, tmp_path, tree, name):
    before = _snapshot(tmp_path)
    with pytest.raises(server.ApiError) as info:
        _call(server, monkeypatch, "create_model", "/api/create", {"name": _name(name, tree), "modelfile": MODELFILE})
    assert_invalid_name(info.value)
    assert _snapshot(tmp_path) == before


# Without the namespace, most of these names are the valid model "good", so an unchecked namespace
# would delete or replace that model with status 200
NAMESPACE_BAD = ["../good", "./good", "/good", "ns/", "./"]
WRITE_ROUTES = [("create_model", "/api/create"), ("delete_model_ollama", "/api/delete")]


def _snapshot_with_content(path):
    return sorted((str(p.relative_to(path)), p.read_bytes() if p.is_file() else None) for p in path.rglob("*"))


@pytest.mark.parametrize("field", ["model", "name"])
@pytest.mark.parametrize("name", NAMESPACE_BAD)
@pytest.mark.parametrize("route, path", WRITE_ROUTES, ids=[p for _, p in WRITE_ROUTES])
def test_create_and_delete_reject_a_bad_namespace(server, monkeypatch, tmp_path, tree, manager, route, path, name,
                                                  field):
    (tree / "models" / "good" / "Modelfile").write_text('FROM="good.rkllm"\nHUGGINGFACE_PATH="o/good"')
    before = _snapshot_with_content(tmp_path)
    with pytest.raises(server.ApiError) as info:
        _call(server, monkeypatch, route, path, {field: name, "modelfile": MODELFILE})
    assert_invalid_name(info.value)
    assert _snapshot_with_content(tmp_path) == before
    assert manager.loaded_checks == []


PULL_BAD = [{"model": "o/r/f.rkllm", "model_name": n}
            for n in ("", ".", "..", "../victim", "{victim}", "a\0b", *LONG_BAD)] + \
           [{"model": "o/r/.."}, {"model": "o/r/."}, {"model": "o/r/a\0b"}]


@pytest.fixture
def hf_spy(server, monkeypatch):
    calls = []

    def hf_file_system(**kwargs):
        calls.append(True)
        raise RuntimeError("no network in tests")

    monkeypatch.setattr(server, "HfFileSystem", hf_file_system)
    monkeypatch.setattr(server, "hf_hub_url", lambda repo_id, filename: None)
    return calls


@pytest.mark.parametrize("body", PULL_BAD, ids=_ids([b.get("model_name", b["model"]) for b in PULL_BAD]))
def test_pull_rejects_a_name_outside_the_models_dir(server, monkeypatch, tmp_path, tree, hf_spy, body):
    body = {k: _name(v, tree) for k, v in body.items()}
    before = _snapshot(tmp_path)
    stream = _call(server, monkeypatch, "pull_model", "/pull", body)
    assert list(stream.response) == ["Error: Invalid model name\n"]
    assert hf_spy == []
    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize("body", PULL_BAD, ids=_ids([b.get("model_name", b["model"]) for b in PULL_BAD]))
def test_api_pull_rejects_a_name_outside_the_models_dir(server, monkeypatch, tmp_path, tree, hf_spy, body):
    before = _snapshot(tmp_path)
    with pytest.raises(server.ApiError) as info:
        _call(server, monkeypatch, "pull_model_ollama", "/api/pull", {k: _name(v, tree) for k, v in body.items()})
    assert_invalid_name(info.value)
    assert hf_spy == []
    assert _snapshot(tmp_path) == before


LOAD_BAD = ["", ".", "..", "../victim", "{victim}", 5, "a\0b", *LONG_BAD]


@pytest.mark.parametrize("name", LOAD_BAD, ids=_ids(LOAD_BAD))
def test_load_model_rejects_a_name_outside_the_models_dir(server, monkeypatch, tmp_path, tree, manager, name):
    before = _snapshot(tmp_path)
    with pytest.raises(server.ApiError) as info:
        _call(server, monkeypatch, "load_model_route", "/load_model",
              {"model_name": _name(name, tree), "from": "a.rkllm", "huggingface_path": "o/r"})
    assert_invalid_name(info.value)
    assert _snapshot(tmp_path) == before
    assert manager.loaded_checks == []


@pytest.mark.parametrize("name", ["a" * 255, "é" * 127], ids=["255 bytes", "127 chars 254 bytes"])
def test_a_name_of_up_to_255_bytes_passes_and_one_more_char_does_not(server, monkeypatch, tree, name):
    assert server._model_dir(name) == str(tree / "models" / name)
    _, status = _answer(server, monkeypatch, "rm_model", "/rm", {"model": name})
    assert status == 404
    with pytest.raises(server.ApiError) as info:
        server._model_dir(name + name[0])  # 256 bytes in both cases
    assert_invalid_name(info.value)


@pytest.mark.parametrize("name", ["good", "library/good"])
def test_api_delete_still_deletes_a_model(server, monkeypatch, tree, name):
    _, status = _call(server, monkeypatch, "delete_model_ollama", "/api/delete", {"name": name})
    assert status == 200
    assert not (tree / "models" / "good").exists()
    assert (tree / "victim" / "keep.txt").exists()


def test_rm_still_deletes_a_model(server, monkeypatch, tree):
    _, status = _call(server, monkeypatch, "rm_model", "/rm", {"model": "good"})
    assert status == 200
    assert not (tree / "models" / "good").exists()


@pytest.mark.parametrize("route, path", [("rm_model", "/rm"), ("delete_model_ollama", "/api/delete")])
def test_a_delete_of_a_linked_model_removes_only_the_link(server, monkeypatch, tree, manager, route, path):
    link = tree / "models" / "linked"
    for target in (tree / "victim", tree / "not-mounted"):
        link.symlink_to(target)
        response, status = _answer(server, monkeypatch, route, path, {"model": "linked"})
        assert (status, json.loads(response.response)) == (
            200, {"message": "The model has been successfully deleted!"})
        assert not link.is_symlink()
        assert manager.loaded_checks.pop() == "linked"
        assert (tree / "victim" / "keep.txt").read_text() == "keep"


@pytest.mark.parametrize("linked", [False, True], ids=["folder", "link"])
@pytest.mark.parametrize("route, path", [("rm_model", "/rm"), ("delete_model_ollama", "/api/delete")])
def test_a_failed_delete_is_a_fixed_500_and_a_traceback_in_the_log(server, monkeypatch, caplog, tree, route, path,
                                                                   linked):
    error = PermissionError(13, "Permission denied", "/abs/models/good")

    def fail(model_path):
        raise error

    if linked:
        (tree / "models" / "good").rename(tree / "moved")
        (tree / "models" / "good").symlink_to(tree / "moved")
        monkeypatch.setattr(server.os, "unlink", fail)
    else:
        monkeypatch.setattr(server.shutil, "rmtree", fail)
    response, status = _answer(server, monkeypatch, route, path, {"model": "good"})
    assert (status, json.loads(response.response)) == (
        500, {"error": "Failed to delete model; details are in the rkllama server log"})
    [record] = [r for r in caplog.records if r.name == "rkllama.server"]
    assert (record.levelno, record.getMessage()) == (logging.ERROR, "Failed to delete model 'good'")
    assert record.exc_info[1] is error


def test_a_missing_models_directory_is_a_500_with_its_path_only_in_the_log(server, monkeypatch, caplog, tree):
    (tree / "models").rename(tree / "moved")
    response, status = _answer(server, monkeypatch, "list_models", "/models", {})
    assert (status, json.loads(response.response)) == (500, {"error": "The models directory is not found."})
    [record] = [r for r in caplog.records if r.name == "rkllama.server"]
    assert record.levelno == logging.ERROR and str(tree / "models") in record.getMessage()


@pytest.mark.parametrize("route, path, body, status, message", [
    ("rm_model", "/rm", {}, 400, "Please specify a model."),
    ("rm_model", "/rm", {"model": "missing"}, 404, "Model directory for 'missing' not found"),
    ("delete_model_ollama", "/api/delete", {"model": "missing"}, 404, "Model directory for 'missing' not found"),
    ("load_model_route", "/load_model", {}, 400, "Please enter the name of the model to be loaded."),
    ("unload_model_route", "/unload_model", {}, 400, "Please enter the name of the model to be unloaded."),
    ("unload_model_route", "/unload_model", {"model": "good"}, 400, "No model good are currently loaded."),
])
def test_the_error_answer_of_a_management_route(server, monkeypatch, tmp_path, manager, route, path, body, status,
                                                message):
    before = _snapshot(tmp_path)
    response, answered = _answer(server, monkeypatch, route, path, body)
    assert (answered, json.loads(response.response)) == (status, {"error": message})
    assert _snapshot(tmp_path) == before
    assert manager.loaded_checks == ([body["model"]] if path == "/unload_model" and body else [])


@pytest.mark.parametrize("route, path", [("rm_model", "/rm"), ("delete_model_ollama", "/api/delete")])
def test_a_delete_unloads_a_loaded_model_before_it_deletes_the_files(server, monkeypatch, manager, tree, route, path):
    events = []
    manager.unload_when_idle = lambda name, reason: events.append((name, (tree / "models" / "good").exists()))
    response, status = _call(server, monkeypatch, route, path, {"model": "good"})
    assert (status, json.loads(response.response)) == (200, {"message": "The model has been successfully deleted!"})
    assert events == [("good", True)]
    assert not (tree / "models" / "good").exists()


def test_api_delete_of_a_missing_model_is_still_404(server, monkeypatch):
    _, status = _answer(server, monkeypatch, "delete_model_ollama", "/api/delete", {"name": "missing"})
    assert status == 404


def test_api_create_still_writes_a_namespaced_tagged_model(server, monkeypatch, tree):
    _, status = _call(server, monkeypatch, "create_model", "/api/create", {"name": "ns/new:tag", "modelfile": MODELFILE})
    assert status == 200
    assert (tree / "models" / "new:tag" / "Modelfile").read_text() == MODELFILE


def test_pull_still_reaches_the_download_for_a_valid_name(server, monkeypatch, hf_spy):
    stream = _call(server, monkeypatch, "pull_model", "/pull", {"model": "o/r/f.rkllm", "model_name": "new:tag"})
    assert list(stream.response) == [f"Error: {server.INTERNAL_ERROR_MESSAGE}\n"]
    assert hf_spy == [True]
