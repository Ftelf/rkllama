"""/api/create, /api/pull and /api/delete: spec body and bad bodies (issue #121).

Ollama's CreateRequest and DeleteRequest require ``model`` (docs/specs ollama docs/openapi.yaml);
these routes read only the legacy ``name``, so a spec body crashed in the namespace strip (500).
Now ``model`` wins, ``name`` is the fallback, and a missing, null, empty or non-string value
answers 400 "Missing model name". Invalid JSON or a body that is not an object answers 400 on
all three routes (issue #118's body check) instead of Flask's HTML 400 / 500. Nothing on disk
changes for a rejected request.

Off-device: fake-module pattern; fixtures from test_model_path_containment (tmp models dir).
"""
import pytest

from test_api_errors import BAD_BODIES, RawBodyRequest
from test_gguf_proxy_busy import FakeRequest
from test_model_path_containment import (MODELFILE, _snapshot, hf_spy, manager, server,  # noqa: F401 (fixtures)
                                         tree)

ROUTES = [("create_model", "/api/create"), ("pull_model_ollama", "/api/pull"), ("delete_model_ollama", "/api/delete")]


def _call(server, monkeypatch, route, req):
    monkeypatch.setattr(server, "request", req)
    return getattr(server, route)()


def _assert_api_error(err, message, param):
    assert (err.status, err.message, err.type, err.param) == (400, message, "invalid_request_error", param)


@pytest.mark.parametrize("bad_id, raw", BAD_BODIES, ids=[b[0] for b in BAD_BODIES])
@pytest.mark.parametrize("route, path", ROUTES, ids=[p for _, p in ROUTES])
def test_a_body_that_is_not_a_json_object_is_400(server, monkeypatch, tmp_path, manager, hf_spy,
                                                 route, path, bad_id, raw):
    before = _snapshot(tmp_path)
    with pytest.raises(server.ApiError) as info:
        _call(server, monkeypatch, route, RawBodyRequest(path, raw))
    _assert_api_error(info.value, "Request body must be a JSON object", None)
    assert _snapshot(tmp_path) == before
    assert manager.loaded_checks == [] and hf_spy == []


MISSING = [{}, {"model": None}, {"name": None}, {"model": None, "name": None}, {"model": ""}, {"name": ""},
           {"model": 5}, {"name": 5}, {"model": ["good"]}, {"model": {"x": 1}}]


@pytest.mark.parametrize("body", MISSING, ids=[str(b) for b in MISSING])
@pytest.mark.parametrize("route, path", [ROUTES[0], ROUTES[2]], ids=["/api/create", "/api/delete"])
def test_a_missing_or_non_string_model_is_400(server, monkeypatch, tmp_path, manager, route, path, body):
    before = _snapshot(tmp_path)
    with pytest.raises(server.ApiError) as info:
        _call(server, monkeypatch, route, FakeRequest(path, {**body, "modelfile": MODELFILE}))
    _assert_api_error(info.value, "Missing model name", "model")
    assert _snapshot(tmp_path) == before
    assert manager.loaded_checks == []


# --- the spec body works; model wins over name --------------------------------------------------

@pytest.mark.parametrize("body", [{"model": "good"}, {"model": "library/good"}, {"model": "good", "name": "missing"},
                                  {"model": None, "name": "good"}])
def test_delete_takes_model_and_falls_back_to_name(server, monkeypatch, tree, body):
    _, status = _call(server, monkeypatch, "delete_model_ollama", FakeRequest("/api/delete", body))
    assert status == 200
    assert not (tree / "models" / "good").exists()


def test_delete_prefers_model_over_name(server, monkeypatch, tree):
    _, status = _call(server, monkeypatch, "delete_model_ollama",
                      FakeRequest("/api/delete", {"model": "missing", "name": "good"}))
    assert status == 404
    assert (tree / "models" / "good").exists()


@pytest.mark.parametrize("body, written", [({"model": "ns/new:tag"}, "new:tag"),
                                           ({"model": "new", "name": "other"}, "new"),
                                           ({"name": "legacy"}, "legacy")])
def test_create_takes_model_and_falls_back_to_name(server, monkeypatch, tree, body, written):
    _, status = _call(server, monkeypatch, "create_model", FakeRequest("/api/create", {**body, "modelfile": MODELFILE}))
    assert status == 200
    assert (tree / "models" / written / "Modelfile").read_text() == MODELFILE
    assert sorted(p.name for p in (tree / "models").iterdir()) == sorted({"good", written})


def test_pull_with_an_object_body_still_reaches_the_download(server, monkeypatch, hf_spy):
    stream = _call(server, monkeypatch, "pull_model_ollama", FakeRequest("/api/pull", {"model": "o/r/f.rkllm"}))
    assert list(stream.response) == ["Error: no network in tests\n"]
    assert hf_spy == [True]
