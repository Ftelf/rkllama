"""POST /api/show answers 400 / 404 in Ollama's error shape, never Flask's HTML 500 (issue #120).

Ollama docs/api/errors.mdx:10: 400 for invalid JSON; ShowRequest is an object that requires
`model` (docs/openapi.yaml:607-608). Decisions of issue #120: the body goes through
_json_object_body (the old quote replacement is gone); `model` wins and the legacy `name` is the
fallback (same as /api/create and /api/delete, _model_or_name); the existence check is isdir and
runs before the dir is listed, so a missing model, or a plain file of that name, is a 404.

The REAL server.py is loaded with the stubbed-import harness of test_gguf_proxy_busy.
"""
import json

import pytest

from test_gguf_proxy_busy import FakeRequest
from test_model_path_containment import ManagerSpy, manager, server, tree  # noqa: F401 (fixtures)


class RawRequest(FakeRequest):
    """get_json as Flask's request.get_json(force=True, silent=True): a body that does not parse is None."""

    def __init__(self, parsed):
        super().__init__("/api/show", parsed)

    def get_json(self, force=False, silent=False):
        return self._body


@pytest.fixture
def listed(server, monkeypatch):
    """find_rkllm_model_name spy: records the dirs it is asked to list."""
    calls = []

    def find(model_dir):
        calls.append(model_dir)
        return "good.rkllm"

    monkeypatch.setattr(server, "find_rkllm_model_name", find)
    monkeypatch.setattr(server, "extract_model_details", lambda model_file: {})
    monkeypatch.setattr(server, "modelfile_context_length", lambda model_name, models_dir: 2048)
    return calls


def _show(server, monkeypatch, body):
    monkeypatch.setattr(server, "request", RawRequest(body))
    return server.show_model_info()


# Flask's get_json(silent=True) gives None for invalid JSON or an empty body
@pytest.mark.parametrize("body", [None, [], "text", 5, True], ids=["invalid-or-empty", "list", "string", "number", "bool"])
def test_show_rejects_a_body_that_is_not_an_object(server, monkeypatch, listed, body):
    with pytest.raises(server.ApiError) as info:
        _show(server, monkeypatch, body)
    assert info.value.status == 400
    assert info.value.message == "Request body must be a JSON object"
    assert listed == []


@pytest.mark.parametrize("body", [{}, {"model": None}, {"model": ""}, {"model": 5}, {"model": ["a"]},
                                  {"name": ""}, {"name": None, "model": None}, {"verbose": True}])
def test_show_rejects_a_body_without_a_usable_model(server, monkeypatch, listed, body):
    with pytest.raises(server.ApiError) as info:
        _show(server, monkeypatch, body)
    assert info.value.status == 400
    assert info.value.message == "Missing model name"
    assert listed == []


@pytest.mark.parametrize("body, shown", [({"model": "good"}, "good"), ({"name": "good"}, "good"),
                                         ({"model": "good", "name": "other"}, "good"),
                                         ({"model": "ns/good", "name": "other"}, "good")])
def test_show_looks_up_model_first_then_the_legacy_name(server, monkeypatch, tree, listed, body, shown):
    (tree / "models" / "other").mkdir()
    (tree / "models" / "other" / "other.rkllm").write_bytes(b"\0")
    (tree / "models" / "good" / "good.rkllm").write_bytes(b"\0")

    response, status = _show(server, monkeypatch, body)

    assert status == 200
    assert listed == [str(tree / "models" / shown)]


def test_show_answers_404_for_a_missing_model_before_listing_anything(server, monkeypatch, listed):
    response, status = _show(server, monkeypatch, {"model": "nope"})

    assert status == 404
    assert json.loads(response.response) == {"error": "Model 'nope' not found"}
    assert listed == []


def test_show_answers_404_for_a_plain_file_named_like_a_model(server, monkeypatch, tree, listed):
    (tree / "models" / "stray").write_text("not a model dir")

    response, status = _show(server, monkeypatch, {"model": "stray"})

    assert status == 404
    assert listed == []
