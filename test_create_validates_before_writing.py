"""/api/create checks the Modelfile before it writes anything (issue #129).

create_model wrote models/<name>/Modelfile and only then checked for FROM= and
HUGGINGFACE_PATH=: a rejected create answered 400 but left a stray directory, and on an
existing model it replaced the good Modelfile with the rejected one. The answer stays the
same 400; nothing on disk may change.

Off-device: fake-module pattern; fixtures from test_model_path_containment (tmp models dir).
"""
import json

import pytest

from test_gguf_proxy_busy import FakeRequest
from test_model_path_containment import MODELFILE, _snapshot, manager, server, tree  # noqa: F401 (fixtures)

BAD_MODELFILES = {
    "junk": {"modelfile": "x"},
    "empty": {"modelfile": ""},
    "from-only": {"modelfile": 'FROM="a.rkllm"'},
    "hf-only": {"modelfile": 'HUGGINGFACE_PATH="o/r"'},
    "no-modelfile-key": {},
    # A non-string modelfile counts as missing (issue #134)
    "int": {"modelfile": 1},
    "null": {"modelfile": None},
    "list": {"modelfile": ['FROM="a.rkllm"', 'HUGGINGFACE_PATH="o/r"']},
    "object": {"modelfile": {"a": 1}},
    "bool": {"modelfile": True},
    "float": {"modelfile": 1.5},
    # A FROM= or HUGGINGFACE_PATH= line without a value counts as missing; the load path
    # (python-dotenv) reads these as empty and takes the last duplicate (issue #147)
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


def _assert_invalid_modelfile(answer):
    resp, status = answer
    assert status == 400
    assert json.loads(resp.response) == {"error": "Invalid Modelfile: missing FROM or HUGGINGFACE_PATH"}


@pytest.mark.parametrize("extra", BAD_MODELFILES.values(), ids=BAD_MODELFILES.keys())
def test_a_rejected_create_of_a_new_model_writes_nothing(server, monkeypatch, tmp_path, extra):
    before = _snapshot(tmp_path)
    _assert_invalid_modelfile(_create(server, monkeypatch, {"model": "alpaca", **extra}))
    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize("extra", BAD_MODELFILES.values(), ids=BAD_MODELFILES.keys())
def test_a_rejected_create_keeps_the_modelfile_of_an_existing_model(server, monkeypatch, tmp_path, tree, extra):
    modelfile = tree / "models" / "good" / "Modelfile"
    modelfile.write_text(MODELFILE)
    before = _snapshot(tmp_path)
    _assert_invalid_modelfile(_create(server, monkeypatch, {"model": "good", **extra}))
    assert modelfile.read_text() == MODELFILE
    assert _snapshot(tmp_path) == before


def test_a_valid_create_still_writes_the_modelfile(server, monkeypatch, tree):
    resp, status = _create(server, monkeypatch, {"model": "alpaca", "modelfile": MODELFILE})
    assert status == 200
    assert json.loads(resp.response) == {"status": "success", "model": "alpaca"}
    assert (tree / "models" / "alpaca" / "Modelfile").read_text() == MODELFILE


def test_a_filled_last_line_wins_over_an_earlier_empty_one(server, monkeypatch, tree):
    # The last duplicate counts, as in the load path (issue #147)
    modelfile = 'FROM=\nHUGGINGFACE_PATH=\nFROM="a.rkllm"\nHUGGINGFACE_PATH=o/r'
    resp, status = _create(server, monkeypatch, {"model": "alpaca", "modelfile": modelfile})
    assert status == 200
    assert (tree / "models" / "alpaca" / "Modelfile").read_text() == modelfile


# Ollama CreateRequest fields rkllama does not implement (issue #146): every property of
# CreateRequest in docs/specs ollama docs/openapi.yaml except model and stream, in the fixed
# order of the check. Ollama's `from` names an existing model to create from, not rkllama's
# FROM= (a .rkllm file), so it is not mapped.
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

# A falsy but non-null value of each field (same JSON type as above): still a sent field
FALSY_FIELDS = {name: type(value)() for name, value in UNSUPPORTED_FIELDS.items()}

# No usable modelfile: absent or not a string (issue #134), or empty / only whitespace (issue #146)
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
    _assert_unsupported_field(_create(server, monkeypatch, body), name)
    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize("name", UNSUPPORTED_FIELDS.keys())
def test_an_unsupported_field_keeps_the_modelfile_of_an_existing_model(server, monkeypatch, tmp_path, tree, name):
    modelfile = tree / "models" / "good" / "Modelfile"
    modelfile.write_text(MODELFILE)
    before = _snapshot(tmp_path)
    _assert_unsupported_field(_create(server, monkeypatch, {"model": "good", name: UNSUPPORTED_FIELDS[name]}), name)
    assert modelfile.read_text() == MODELFILE
    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize("first,later", [("from", "quantize"), ("files", "system"), ("license", "quantize")])
def test_two_unsupported_fields_name_the_first_in_the_fixed_order(server, monkeypatch, tmp_path, first, later):
    before = _snapshot(tmp_path)
    # The later field comes first in the body: the fixed order decides, not the body order
    body = {"model": "alpaca", later: UNSUPPORTED_FIELDS[later], first: UNSUPPORTED_FIELDS[first]}
    _assert_unsupported_field(_create(server, monkeypatch, body), first)
    assert _snapshot(tmp_path) == before


def test_all_unsupported_fields_in_reverse_body_order_name_from(server, monkeypatch):
    body = {"model": "alpaca", **dict(reversed(list(UNSUPPORTED_FIELDS.items())))}
    _assert_unsupported_field(_create(server, monkeypatch, body), "from")


def test_a_null_unsupported_field_counts_as_absent(server, monkeypatch, tmp_path):
    # JSON null is an unset field: without a modelfile the answer stays the invalid-Modelfile 400
    before = _snapshot(tmp_path)
    _assert_invalid_modelfile(_create(server, monkeypatch, {"model": "alpaca", "from": None, "system": None}))
    assert _snapshot(tmp_path) == before


def test_a_missing_model_name_comes_before_an_unsupported_field(server, monkeypatch, tmp_path):
    before = _snapshot(tmp_path)
    with pytest.raises(server.ApiError) as info:
        _create(server, monkeypatch, {"from": "llama3.2"})
    assert (info.value.status, info.value.message) == (400, "Missing model name")
    assert _snapshot(tmp_path) == before


def test_a_modelfile_with_unsupported_fields_still_writes_it(server, monkeypatch, tree):
    # With a modelfile the spec fields are ignored, as before issue #146
    body = {"model": "alpaca", "modelfile": MODELFILE, **UNSUPPORTED_FIELDS}
    resp, status = _create(server, monkeypatch, body)
    assert status == 200
    assert json.loads(resp.response) == {"status": "success", "model": "alpaca"}
    assert (tree / "models" / "alpaca" / "Modelfile").read_text() == MODELFILE


@pytest.mark.parametrize("name", UNSUPPORTED_FIELDS.keys())
def test_a_falsy_unsupported_field_still_answers_400(server, monkeypatch, tmp_path, name):
    # "" or [] is a sent field, unlike null: the check must not test truthiness
    before = _snapshot(tmp_path)
    _assert_unsupported_field(_create(server, monkeypatch, {"model": "alpaca", name: FALSY_FIELDS[name]}), name)
    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize("start", range(len(UNSUPPORTED_FIELDS)))
def test_the_full_fixed_order_names_the_earliest_field_present(server, monkeypatch, start):
    # Fields from position `start` on, sent in reverse order: the earliest in the fixed order wins
    names = list(UNSUPPORTED_FIELDS)[start:]
    body = {"model": "alpaca", **{name: UNSUPPORTED_FIELDS[name] for name in reversed(names)}}
    _assert_unsupported_field(_create(server, monkeypatch, body), names[0])


def test_an_invalid_model_name_comes_before_an_unsupported_field(server, monkeypatch, tmp_path):
    before = _snapshot(tmp_path)
    with pytest.raises(server.ApiError) as info:
        _create(server, monkeypatch, {"model": "..", "from": "llama3.2"})
    assert (info.value.status, info.value.message) == (400, "Invalid model name")
    assert _snapshot(tmp_path) == before
