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
