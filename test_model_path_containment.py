"""Model names on write and delete paths must name a directory directly inside the models dir (issue #122).

/api/delete, legacy /rm, /api/create, /pull + /api/pull and legacy /load_model join the
request's model name onto the models dir. A name that is not a single directory name
(".", "..", a "/" left after the namespace strip, "", a NUL byte) must answer 400 before any filesystem
access, and nothing may be deleted, created or written anywhere.

Layout: tmp_path/root/models/good and a sibling tmp_path/root/victim/keep.txt. Every name
used here resolves inside tmp_path, so even a broken check only touches the test's own tree.
Each bad case snapshots the whole tmp_path tree before and after the request.

Off-device: the server module is loaded with the fake-module pattern of test_gguf_proxy_busy.
"""

import pytest

from test_gguf_proxy_busy import FakeManager, FakeRequest, _load_server


class ManagerSpy(FakeManager):
    def __init__(self):
        super().__init__()
        self.loaded_checks = []

    def exists_model_loaded(self, model_name):
        self.loaded_checks.append(model_name)
        return False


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


def _call(server, monkeypatch, route, path, body):
    monkeypatch.setattr(server, "request", FakeRequest(path, body))
    return getattr(server, route)()


def assert_invalid_name(err):
    assert (err.status, err.message, err.type, err.param) == (400, "Invalid model name", "invalid_request_error", "model")


def _victim_abs(tree):
    return str(tree / "victim")


# Names over the filesystem limit of 255 bytes (counted in UTF-8, "é" is 2 bytes) and a name
# that cannot be encoded at all (a lone surrogate) would make the filesystem call raise (issue #137).
LONG_BAD = ["a" * 256, "é" * 128, "\ud800"]

# Names as sent. The /api routes strip a namespace first (everything up to the first "/"),
# so "ns/.." reaches the path code as "..", "a/../.." as "../..", and "x/<abs>" as an absolute
# path (os.path.join would drop the models dir).
API_BAD = [".", "..", "ns/.", "ns/..", "a/../..", "a/../victim", "ns/../nope", "x/{victim}",
           "a\0b", "ns/a\0b"] + LONG_BAD  # a NUL byte would crash the filesystem call (issue #128)
# /rm takes the name raw.
RM_BAD = ["", ".", "..", "../victim", "../nope", "{victim}", "a/b", 5, "a\0b"] + LONG_BAD


def _ids(values):
    """Short, ascii node ids: the long-name cases would otherwise make ids of hundreds of characters."""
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


# Issue #138: create and delete stripped the namespace with a raw regex and never checked it,
# so "../good" reached the models dir as "good": delete removed models/good and create replaced
# its Modelfile, both with 200. They now check it like the read routes (_request_model_name).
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

    def hf_file_system():
        calls.append(True)
        raise RuntimeError("no network in tests")

    monkeypatch.setattr(server, "HfFileSystem", hf_file_system)
    return calls


@pytest.mark.parametrize("route, path", [("pull_model", "/pull"), ("pull_model_ollama", "/api/pull")])
@pytest.mark.parametrize("body", PULL_BAD, ids=_ids([b.get("model_name", b["model"]) for b in PULL_BAD]))
def test_pull_rejects_a_name_outside_the_models_dir(server, monkeypatch, tmp_path, tree, hf_spy, route, path, body):
    body = {k: _name(v, tree) for k, v in body.items()}
    before = _snapshot(tmp_path)
    stream = _call(server, monkeypatch, route, path, body)
    assert list(stream.response) == ["Error: Invalid model name\n"]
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


# --- controls: valid names behave as before ----------------------------------------------

# Issue #137: the limit is 255 bytes, not 255 characters.
@pytest.mark.parametrize("name", ["a" * 255, "é" * 127], ids=["255 bytes", "127 chars 254 bytes"])
def test_a_name_of_up_to_255_bytes_passes_and_one_more_char_does_not(server, monkeypatch, tree, name):
    assert server._model_dir(name) == str(tree / "models" / name)
    _, status = _call(server, monkeypatch, "rm_model", "/rm", {"model": name})
    assert status == 404  # the normal answer for a missing model
    with pytest.raises(server.ApiError) as info:
        server._model_dir(name + name[0])  # one character more: 256 bytes ("é" * 128 is 128 characters)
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


def test_api_delete_of_a_missing_model_is_still_404(server, monkeypatch):
    _, status = _call(server, monkeypatch, "delete_model_ollama", "/api/delete", {"name": "missing"})
    assert status == 404


def test_api_create_still_writes_a_namespaced_tagged_model(server, monkeypatch, tree):
    _, status = _call(server, monkeypatch, "create_model", "/api/create", {"name": "ns/new:tag", "modelfile": MODELFILE})
    assert status == 200
    assert (tree / "models" / "new:tag" / "Modelfile").read_text() == MODELFILE


def test_pull_still_reaches_the_download_for_a_valid_name(server, monkeypatch, hf_spy):
    stream = _call(server, monkeypatch, "pull_model", "/pull", {"model": "o/r/f.rkllm", "model_name": "new:tag"})
    assert list(stream.response) == ["Error: no network in tests\n"]
    assert hf_spy == [True]
