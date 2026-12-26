import json

import pytest

from test_gguf_proxy_busy import FakeRequest, flask_answer
from test_model_path_containment import (MODELFILE, _fill_disk, _snapshot, _snapshot_with_content,  # noqa: F401 (fixtures)
                                         manager, server, tree)

BAD_MODELFILES = {
    "junk": {"modelfile": "x"},
    "empty": {"modelfile": ""},
    "from-only": {"modelfile": 'FROM="a.rkllm"'},
    "hf-only": {"modelfile": 'HUGGINGFACE_PATH="o/r"'},
    "no-modelfile-key": {},
    "int": {"modelfile": 1},
    "null": {"modelfile": None},
    "list": {"modelfile": ['FROM="a.rkllm"', 'HUGGINGFACE_PATH="o/r"']},
    "object": {"modelfile": {"a": 1}},
    "bool": {"modelfile": True},
    "float": {"modelfile": 1.5},
    "empty-values": {"modelfile": "FROM=\nHUGGINGFACE_PATH="},
    "from-empty": {"modelfile": 'FROM=\nHUGGINGFACE_PATH="o/r"'},
    "hf-empty": {"modelfile": 'FROM="a.rkllm"\nHUGGINGFACE_PATH='},
    "from-double-quoted-empty": {"modelfile": 'FROM=""\nHUGGINGFACE_PATH="o/r"'},
    "hf-single-quoted-empty": {"modelfile": "FROM=\"a.rkllm\"\nHUGGINGFACE_PATH=''"},
    "from-whitespace": {"modelfile": 'FROM=   \nHUGGINGFACE_PATH="o/r"'},
    "hf-quoted-whitespace": {"modelfile": 'FROM="a.rkllm"\nHUGGINGFACE_PATH=" "'},
    "last-from-empty": {"modelfile": 'FROM="a.rkllm"\nHUGGINGFACE_PATH="o/r"\nFROM='},
    "last-hf-empty": {"modelfile": 'FROM="a.rkllm"\nHUGGINGFACE_PATH="o/r"\nHUGGINGFACE_PATH=""'},
}


def _create(server, monkeypatch, body):
    monkeypatch.setattr(server, "request", FakeRequest("/api/create", body))
    return server.create_model()


def _create_answer(server, monkeypatch, body):
    return flask_answer(server, lambda: _create(server, monkeypatch, body))


def _assert_invalid_modelfile(answer):
    resp, status = answer
    assert status == 400
    assert json.loads(resp.response) == {"error": "Invalid Modelfile: missing FROM or HUGGINGFACE_PATH"}


@pytest.mark.parametrize("extra", BAD_MODELFILES.values(), ids=BAD_MODELFILES.keys())
def test_a_rejected_create_of_a_new_model_writes_nothing(server, monkeypatch, tmp_path, extra):
    before = _snapshot(tmp_path)
    _assert_invalid_modelfile(_create_answer(server, monkeypatch, {"model": "alpaca", **extra}))
    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize("extra", BAD_MODELFILES.values(), ids=BAD_MODELFILES.keys())
def test_a_rejected_create_keeps_the_modelfile_of_an_existing_model(server, monkeypatch, tmp_path, tree, extra):
    modelfile = tree / "models" / "good" / "Modelfile"
    modelfile.write_text(MODELFILE)
    before = _snapshot(tmp_path)
    _assert_invalid_modelfile(_create_answer(server, monkeypatch, {"model": "good", **extra}))
    assert modelfile.read_text() == MODELFILE
    assert _snapshot(tmp_path) == before


def test_a_valid_create_still_writes_the_modelfile(server, monkeypatch, tree):
    resp, status = _create(server, monkeypatch, {"model": "alpaca", "modelfile": MODELFILE})
    assert status == 200
    assert json.loads(resp.response) == {"status": "success", "model": "alpaca"}
    assert (tree / "models" / "alpaca" / "Modelfile").read_text() == MODELFILE


@pytest.mark.parametrize("name", ["alpaca", "good"], ids=["new", "existing"])
@pytest.mark.parametrize("value", ["/models/a.rkllm", "../a.rkllm", "sub/../a.rkllm"])
def test_a_from_that_leaves_the_model_directory_answers_400_and_writes_nothing(server, monkeypatch, tmp_path, tree,
                                                                               name, value):
    (tree / "models" / "good" / "Modelfile").write_text(MODELFILE)
    before = _snapshot_with_content(tmp_path)
    resp, status = _create_answer(server, monkeypatch, {
        "model": name, "modelfile": f'FROM="{value}"\nHUGGINGFACE_PATH="o/r"'})
    assert (status, json.loads(resp.response)) == (
        400, {"error": "Invalid Modelfile: FROM must name a file in the model directory"})
    assert _snapshot_with_content(tmp_path) == before


@pytest.mark.parametrize("value", ["missing.rkllm", "sub/a..b.rkllm"])
def test_create_accepts_a_file_that_does_not_exist_yet(server, monkeypatch, tree, value):
    _, status = _create(server, monkeypatch, {
        "model": "alpaca", "modelfile": f'FROM="{value}"\nHUGGINGFACE_PATH="o/r"'})
    assert status == 200
    assert value in (tree / "models" / "alpaca" / "Modelfile").read_text()


@pytest.mark.parametrize("name", ["alpaca", "good"], ids=["new", "existing"])
def test_a_text_that_utf_8_cannot_encode_answers_400_and_writes_nothing(server, monkeypatch, tmp_path, tree, name):
    (tree / "models" / "good" / "Modelfile").write_text(MODELFILE)
    before = _snapshot_with_content(tmp_path)
    resp, status = _create_answer(server, monkeypatch, {"model": name, "modelfile": f'{MODELFILE}\nSYSTEM="\ud800"'})
    assert (status, json.loads(resp.response)) == (
        400, {"error": "Invalid Modelfile: the text cannot be encoded as UTF-8"})
    assert _snapshot_with_content(tmp_path) == before


def test_a_create_on_a_full_disk_keeps_the_modelfile(server, monkeypatch, tmp_path, tree):
    (tree / "models" / "good" / "Modelfile").write_text(MODELFILE)
    before = _snapshot_with_content(tmp_path)
    _fill_disk(server, monkeypatch)
    with pytest.raises(server.ApiError) as info:
        _create(server, monkeypatch, {"model": "good", "modelfile": f"{MODELFILE}\nTOP_K=1"})
    assert isinstance(info.value.__cause__, OSError)
    assert _snapshot_with_content(tmp_path) == before


def test_a_modelfile_that_cannot_be_replaced_leaves_no_temporary_file(server, monkeypatch, tmp_path, tree):
    (tree / "models" / "good" / "Modelfile").mkdir()
    before = _snapshot(tmp_path)
    with pytest.raises(server.ApiError) as info:
        _create(server, monkeypatch, {"model": "good", "modelfile": MODELFILE})
    assert isinstance(info.value.__cause__, OSError)
    assert _snapshot(tmp_path) == before


def test_a_failed_replace_is_the_error_if_the_temporary_file_is_gone(server, monkeypatch):
    def replace(source, target):
        server.os.remove(source)
        raise PermissionError(target)

    monkeypatch.setattr(server.os, "replace", replace)
    with pytest.raises(server.ApiError) as info:
        _create(server, monkeypatch, {"model": "good", "modelfile": MODELFILE})
    assert isinstance(info.value.__cause__, PermissionError)


def test_two_writes_for_one_model_use_different_temporary_files(server, tmp_path):
    assert server._write_modelfile_part(tmp_path, "a") != server._write_modelfile_part(tmp_path, "b")


def test_a_filled_last_line_wins_over_an_earlier_empty_one(server, monkeypatch, tree):
    modelfile = 'FROM=\nHUGGINGFACE_PATH=\nFROM="a.rkllm"\nHUGGINGFACE_PATH=o/r'
    resp, status = _create(server, monkeypatch, {"model": "alpaca", "modelfile": modelfile})
    assert status == 200
    assert (tree / "models" / "alpaca" / "Modelfile").read_text() == modelfile


# The properties of CreateRequest in Ollama docs/openapi.yaml, except model and stream. The order is
# that of _UNSUPPORTED_CREATE_FIELDS (server.py), because the 400 names the first field in that order
UNSUPPORTED_FIELDS = {
    "from": "llama3.2",
    "files": {"test.gguf": "sha256:432f"},
    "template": "{{ .Prompt }}",
    "system": "You are Mario.",
    "parameters": {"temperature": 0.5},
    "messages": [{"role": "user", "content": "hi"}],
    "license": "MIT",
    "quantize": "int4",
    "renderer": "qwen3",
    "parser": "qwen3",
    "draft_files": {"draft.gguf": "sha256:9a1b"},
    "draft_quantize": "q8_0",
    "requires": "0.12.0",
    "capabilities": ["tools"],
}

FALSY_FIELDS = {name: type(value)() for name, value in UNSUPPORTED_FIELDS.items()}

NO_MODELFILE = {"absent": {}, "empty": {"modelfile": ""}, "whitespace": {"modelfile": " \n"},
                "null": {"modelfile": None}, "int": {"modelfile": 1}}


def _assert_unsupported_field(answer, name):
    resp, status = answer
    assert status == 400
    assert json.loads(resp.response) == {"error": f"Unsupported field: {name}"}


@pytest.mark.parametrize("no_modelfile", NO_MODELFILE.values(), ids=NO_MODELFILE.keys())
@pytest.mark.parametrize("name", UNSUPPORTED_FIELDS.keys())
def test_an_unsupported_field_without_a_modelfile_answers_400_and_writes_nothing(
        server, monkeypatch, tmp_path, name, no_modelfile):
    before = _snapshot(tmp_path)
    body = {"model": "alpaca", name: UNSUPPORTED_FIELDS[name], **no_modelfile}
    _assert_unsupported_field(_create_answer(server, monkeypatch, body), name)
    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize("name", UNSUPPORTED_FIELDS.keys())
def test_an_unsupported_field_keeps_the_modelfile_of_an_existing_model(server, monkeypatch, tmp_path, tree, name):
    modelfile = tree / "models" / "good" / "Modelfile"
    modelfile.write_text(MODELFILE)
    before = _snapshot(tmp_path)
    _assert_unsupported_field(_create_answer(server, monkeypatch, {"model": "good", name: UNSUPPORTED_FIELDS[name]}), name)
    assert modelfile.read_text() == MODELFILE
    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize("first,later", [("from", "quantize"), ("files", "system"), ("license", "quantize")])
def test_two_unsupported_fields_name_the_first_in_the_fixed_order(server, monkeypatch, tmp_path, first, later):
    before = _snapshot(tmp_path)
    # The body has the later field first, so its order would give the wrong name
    body = {"model": "alpaca", later: UNSUPPORTED_FIELDS[later], first: UNSUPPORTED_FIELDS[first]}
    _assert_unsupported_field(_create_answer(server, monkeypatch, body), first)
    assert _snapshot(tmp_path) == before


def test_all_unsupported_fields_in_reverse_body_order_name_from(server, monkeypatch):
    body = {"model": "alpaca", **dict(reversed(list(UNSUPPORTED_FIELDS.items())))}
    _assert_unsupported_field(_create_answer(server, monkeypatch, body), "from")


def test_a_null_unsupported_field_counts_as_absent(server, monkeypatch, tmp_path):
    before = _snapshot(tmp_path)
    _assert_invalid_modelfile(_create_answer(server, monkeypatch, {"model": "alpaca", "from": None, "system": None}))
    assert _snapshot(tmp_path) == before


def test_a_missing_model_name_comes_before_an_unsupported_field(server, monkeypatch, tmp_path):
    before = _snapshot(tmp_path)
    with pytest.raises(server.ApiError) as info:
        _create(server, monkeypatch, {"from": "llama3.2"})
    assert (info.value.status, info.value.message) == (400, "Missing model name")
    assert _snapshot(tmp_path) == before


def test_a_modelfile_with_unsupported_fields_still_writes_it(server, monkeypatch, tree):
    body = {"model": "alpaca", "modelfile": MODELFILE, **UNSUPPORTED_FIELDS}
    resp, status = _create(server, monkeypatch, body)
    assert status == 200
    assert json.loads(resp.response) == {"status": "success", "model": "alpaca"}
    assert (tree / "models" / "alpaca" / "Modelfile").read_text() == MODELFILE


@pytest.mark.parametrize("name", UNSUPPORTED_FIELDS.keys())
def test_a_falsy_unsupported_field_still_answers_400(server, monkeypatch, tmp_path, name):
    before = _snapshot(tmp_path)
    _assert_unsupported_field(_create_answer(server, monkeypatch, {"model": "alpaca", name: FALSY_FIELDS[name]}), name)
    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize("start", range(len(UNSUPPORTED_FIELDS)))
def test_the_full_fixed_order_names_the_earliest_field_present(server, monkeypatch, start):
    names = list(UNSUPPORTED_FIELDS)[start:]
    body = {"model": "alpaca", **{name: UNSUPPORTED_FIELDS[name] for name in reversed(names)}}
    _assert_unsupported_field(_create_answer(server, monkeypatch, body), names[0])


def test_an_invalid_model_name_comes_before_an_unsupported_field(server, monkeypatch, tmp_path):
    before = _snapshot(tmp_path)
    with pytest.raises(server.ApiError) as info:
        _create(server, monkeypatch, {"model": "..", "from": "llama3.2"})
    assert (info.value.status, info.value.message) == (400, "Invalid model name")
    assert _snapshot(tmp_path) == before
