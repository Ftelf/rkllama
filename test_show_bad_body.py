"""The statuses are those of Ollama docs/api/errors.mdx, "Status codes". `name` is the deprecated field
for the model name (Ollama api/types.go, ShowRequest)."""
import json

import pytest

from test_gguf_proxy_busy import FakeRequest, flask_answer
from test_model_path_containment import ManagerSpy, manager, server, tree  # noqa: F401 (fixtures)


class RawRequest(FakeRequest):
    """As get_json(force=True, silent=True) of Flask: None for a body that does not parse."""

    def __init__(self, parsed):
        super().__init__("/api/show", parsed)

    def get_json(self, force=False, silent=False):
        return self._body


@pytest.fixture
def listed(server, monkeypatch, tree):
    calls = []

    def find(model_name):
        calls.append(model_name)
        return str(tree / "models" / "good" / "good.rkllm")

    monkeypatch.setattr(server, "find_model_file", find)
    monkeypatch.setattr(server, "extract_model_details", lambda model_file: {})
    monkeypatch.setattr(server, "modelfile_context_length", lambda model_name, models_dir: 2048)
    return calls


def _show(server, monkeypatch, body):
    monkeypatch.setattr(server, "request", RawRequest(body))
    return server.show_model_info()


@pytest.mark.parametrize("body", [None, [], "text", 5, True], ids=["invalid-or-empty", "list", "string", "number", "bool"])
def test_show_rejects_a_body_that_is_not_an_object(server, monkeypatch, listed, body):
    with pytest.raises(server.ApiError) as info:
        _show(server, monkeypatch, body)
    assert info.value.status == 400
    assert info.value.message == "Request body must be a JSON object"
    assert listed == []


@pytest.mark.parametrize("body", [{}, {"model": None}, {"model": ""}, {"model": 5}, {"model": ["a"]},
                                  {"model": 0, "name": "good"}, {"model": [], "name": "good"},
                                  {"name": ""}, {"name": None, "model": None}, {"verbose": True}])
def test_show_rejects_a_body_without_a_usable_model(server, monkeypatch, listed, body):
    with pytest.raises(server.ApiError) as info:
        _show(server, monkeypatch, body)
    assert info.value.status == 400
    assert info.value.message == "Missing model name"
    assert listed == []


@pytest.mark.parametrize("body, shown", [({"model": "good"}, "good"), ({"name": "good"}, "good"),
                                         ({"model": "", "name": "good"}, "good"),
                                         ({"model": "good", "name": "other"}, "good"),
                                         ({"model": "library/good", "name": "other"}, "good")])
def test_show_looks_up_model_first_then_the_legacy_name(server, monkeypatch, tree, listed, body, shown):
    (tree / "models" / "other").mkdir()
    (tree / "models" / "other" / "other.rkllm").write_bytes(b"\0")
    (tree / "models" / "good" / "good.rkllm").write_bytes(b"\0")

    response, status = _show(server, monkeypatch, body)

    assert status == 200
    assert listed == [shown]


def test_show_answers_404_for_a_missing_model_before_listing_anything(server, monkeypatch, listed):
    response, status = flask_answer(server, lambda: _show(server, monkeypatch, {"model": "nope"}))

    assert status == 404
    assert json.loads(response.response) == {"error": "model 'nope' not found"}
    assert listed == []


def test_show_answers_404_for_a_plain_file_named_like_a_model(server, monkeypatch, tree, listed):
    (tree / "models" / "stray").write_text("not a model dir")

    response, status = flask_answer(server, lambda: _show(server, monkeypatch, {"model": "stray"}))

    assert status == 404
    assert json.loads(response.response) == {"error": "model 'stray' not found"}
    assert listed == []
