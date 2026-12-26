import json
import sys
import types

import pytest

from test_gguf_proxy_busy import FakeRequest, flask_answer, _real_model_utils
from test_model_path_containment import _fill_disk, _snapshot, _snapshot_with_content, manager, server, tree

PAIR = {"from": "good.rkllm", "huggingface_path": "o/good"}


@pytest.fixture
def load_spy(server, monkeypatch):
    calls = []

    def load_model(model_name, **kwargs):
        calls.append((model_name, kwargs))
        return None, None

    monkeypatch.setattr(server, "load_model", load_model)
    return calls


def _load(server, monkeypatch, body):
    monkeypatch.setattr(server, "request", FakeRequest("/load_model", body))
    resp, status = flask_answer(server, server.load_model_route)
    return status, json.loads(resp.response)


@pytest.mark.parametrize("value", ["set", None], ids=["value", "null"])
@pytest.mark.parametrize("sent, missing", [("from", "huggingface_path"), ("huggingface_path", "from")])
def test_one_key_of_the_pair_answers_400_naming_the_missing_key(server, monkeypatch, tmp_path, manager, load_spy,
                                                                sent, missing, value):
    # The route checks only whether the key is in the body, so a key with a null value counts as sent
    before = _snapshot(tmp_path)
    status, body = _load(server, monkeypatch, {"model_name": "good", sent: PAIR[sent] if value else None})
    assert status == 400
    assert body == {"error": f"Missing '{missing}': send both 'from' and 'huggingface_path', or neither."}
    assert load_spy == []
    assert manager.loaded_checks == []
    assert _snapshot(tmp_path) == before


def test_both_keys_reach_load_model(server, monkeypatch, manager, load_spy):
    status, body = _load(server, monkeypatch, {"model_name": "good", **PAIR})
    assert (status, body) == (200, {"message": "Model good loaded successfully."})
    assert load_spy == [("good", {"From": "good.rkllm", "huggingface_path": "o/good"})]
    assert manager.loaded_checks == ["good"]


def test_neither_key_reaches_load_model_without_them(server, monkeypatch, manager, load_spy):
    status, body = _load(server, monkeypatch, {"model_name": "good"})
    assert (status, body) == (200, {"message": "Model good loaded successfully."})
    assert load_spy == [("good", {})]
    assert manager.loaded_checks == ["good"]


def test_one_key_answers_400_even_when_the_model_is_already_loaded(server, monkeypatch, manager, load_spy):
    monkeypatch.setattr(manager, "exists_model_loaded", lambda name: True)
    status, body = _load(server, monkeypatch, {"model_name": "good", "from": "good.rkllm"})
    assert status == 400
    assert body["error"].startswith("Missing 'huggingface_path'")
    assert load_spy == []


def test_a_load_of_a_loaded_model_answers_200_and_loads_nothing(server, monkeypatch, manager, load_spy):
    monkeypatch.setattr(manager, "exists_model_loaded", lambda name: True)
    assert _load(server, monkeypatch, {"model_name": "good"}) == (
        200, {"error": "A model is already loaded. Nothing to do."})
    assert load_spy == []


BAD_VALUES = [None, "", "  ", 5, ["x"], 'a"b', "a\\b", "a\nNUM_CTX=16", "a\0b", "\ud800"]


@pytest.fixture
def modelfile(tree):
    path = tree / "models" / "good" / "Modelfile"
    path.write_text('FROM="good.rkllm"\nHUGGINGFACE_PATH="o/good"\nSYSTEM="keep"\n')
    return path


@pytest.mark.parametrize("key", ["from", "huggingface_path"])
@pytest.mark.parametrize("value", BAD_VALUES, ids=repr)
def test_a_bad_value_answers_400_naming_its_key_and_keeps_the_modelfile(server, monkeypatch, manager, load_spy, modelfile,
                                                                        key, value):
    before = modelfile.read_bytes()
    status, body = _load(server, monkeypatch, {"model_name": "good", **PAIR, key: value})
    assert (status, body["error"].split(":")[0]) == (400, f"Invalid '{key}'")
    assert load_spy == []
    assert manager.loaded_checks == []
    assert modelfile.read_bytes() == before


def test_two_null_values_count_as_neither(server, monkeypatch, load_spy):
    status, _ = _load(server, monkeypatch, {"model_name": "good", "from": None, "huggingface_path": None})
    assert status == 200
    assert load_spy == [("good", {"From": None, "huggingface_path": None})]


@pytest.fixture
def added(server, monkeypatch, manager):
    calls = []
    model_utils = _real_model_utils()
    for name in ("is_rkllm_model", "get_property_modelfile", "get_model_full_options"):
        monkeypatch.setattr(server, name, getattr(model_utils, name))
    monkeypatch.setattr(server.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(sys.modules["flask"], "request", types.SimpleNamespace(headers={}))
    manager.add_worker = lambda model_name, model_path, *args, **kwargs: calls.append(model_path) or True
    return calls


@pytest.mark.parametrize("source", ["argument", "modelfile"])
@pytest.mark.parametrize("name", ["typo.rkllm", "vision.rknn", "Modelfile", "folder.rkllm", "../other.rkllm",
                                  "folder.rkllm/../good.rkllm", "{outside}"])
def test_a_from_that_is_no_rkllm_file_of_the_model_answers_400_and_keeps_the_modelfile(server, monkeypatch, modelfile,
                                                                                       added, name, source):
    outside = modelfile.parent.parent / "other.rkllm"
    outside.write_bytes(b"")
    name = name.format(outside=outside)
    (modelfile.parent / "vision.rknn").write_bytes(b"")
    (modelfile.parent / "folder.rkllm").mkdir()
    if source == "modelfile":
        modelfile.write_text(f'FROM="{name}"\nHUGGINGFACE_PATH="o/good"\n')
    before = modelfile.read_bytes()
    status, body = _load(server, monkeypatch, {"model_name": "good", **({**PAIR, "from": name} if source == "argument" else {})})
    assert (status, body) == (400, {"error": f"No .rkllm file '{name}' in 'good' directory."})
    assert modelfile.read_bytes() == before
    assert added == []


@pytest.mark.parametrize("name", ["good.rkllm", "sub/v1..2.rkllm"])
def test_a_valid_pair_replaces_the_modelfile_and_loads(server, monkeypatch, tree, modelfile, added, name):
    (modelfile.parent / "sub").mkdir()
    (modelfile.parent / "sub" / "v1..2.rkllm").write_bytes(b"")
    status, _ = _load(server, monkeypatch, {"model_name": "good", "from": name, "huggingface_path": "o/ném"})
    assert status == 200
    assert 'HUGGINGFACE_PATH="o/ném"' in modelfile.read_text()
    assert added == [str(tree / "models" / "good" / name)]


def test_a_load_with_a_pair_on_a_full_disk_keeps_the_modelfile(server, monkeypatch, tmp_path, modelfile, added):
    before = _snapshot_with_content(tmp_path)
    _fill_disk(server, monkeypatch)
    assert _load(server, monkeypatch, {"model_name": "good", **PAIR}) == (500, {"error": server.INTERNAL_ERROR_MESSAGE})
    assert _snapshot_with_content(tmp_path) == before
    assert added == []


@pytest.mark.parametrize("name", ["sub/v1..2.rkllm", "linked.rkllm"])
def test_a_modelfile_can_name_a_file_in_a_subfolder_and_a_linked_file(server, monkeypatch, tree, modelfile, added, name):
    (modelfile.parent / "sub").mkdir()
    (modelfile.parent / "sub" / "v1..2.rkllm").write_bytes(b"")
    (tree / "shared.rkllm").write_bytes(b"")
    (modelfile.parent / "linked.rkllm").symlink_to(tree / "shared.rkllm")
    modelfile.write_text(f'FROM="{name}"\nHUGGINGFACE_PATH="o/good"\n')
    status, _ = _load(server, monkeypatch, {"model_name": "good"})
    assert status == 200
    assert added == [str(modelfile.parent / name)]


@pytest.mark.parametrize("pair", [{}, PAIR], ids=["no-pair", "pair"])
def test_a_model_without_a_directory_answers_404_and_writes_nothing(server, monkeypatch, tmp_path, manager, pair):
    monkeypatch.setattr(sys.modules["flask"], "request", types.SimpleNamespace(headers={}))
    before = _snapshot(tmp_path)
    status, body = _load(server, monkeypatch, {"model_name": "unknown", **pair})
    assert (status, body) == (404, {"error": "model 'unknown' not found"})
    assert _snapshot(tmp_path) == before


def test_a_model_directory_that_does_not_load_still_answers_400(server, monkeypatch, manager):
    monkeypatch.setattr(sys.modules["flask"], "request", types.SimpleNamespace(headers={}))
    monkeypatch.setattr(server, "is_rkllm_model", lambda name: True)
    assert _load(server, monkeypatch, {"model_name": "good"}) == (
        400, {"error": "Modelfile not found in 'good' directory."})
