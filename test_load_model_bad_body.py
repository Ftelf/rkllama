"""Legacy POST /load_model answers 400 for a body that is not a JSON object (issue #174).

The route read request.get_json(force=True) and then called data.get, so `null`, a list, a
string or a number raised AttributeError (a 500), and invalid JSON or an empty body gave
Werkzeug's HTML 400. The body now goes through the shared _json_object_body (issue #118):
400 `Request body must be a JSON object` before the name is checked, before the manager is
asked and before anything is loaded or written. No pinned spec covers this legacy route; the
answer follows _json_object_body by analogy (Ollama docs/api/errors.mdx:10, 400 for invalid JSON).

Off-device: fake-module pattern; fixtures from test_model_path_containment (tmp models dir),
the raw-body request of test_api_errors.
"""
import json

import pytest

from test_api_errors import RawBodyRequest
from test_model_path_containment import _snapshot, manager, server, tree  # noqa: F401 (fixtures)

BAD_BODIES = [("invalid", b'{"model":'), ("empty", b""), ("null", b"null"), ("list", b"[]"),
              ("string", b'"x"'), ("number", b"5")]


@pytest.fixture
def load_spy(server, monkeypatch):
    calls = []

    def load_model(model_name, **kwargs):
        calls.append((model_name, kwargs))
        return None, None

    monkeypatch.setattr(server, "load_model", load_model)
    return calls


@pytest.fixture
def model_dir_spy(server, monkeypatch):
    """_model_dir spy: records the names it is asked to resolve, then resolves them as before."""
    calls = []
    real = server._model_dir

    def model_dir(model_name):
        calls.append(model_name)
        return real(model_name)

    monkeypatch.setattr(server, "_model_dir", model_dir)
    return calls


def _load(server, monkeypatch, raw):
    monkeypatch.setattr(server, "request", RawBodyRequest("/load_model", raw))
    return server.load_model_route()


@pytest.mark.parametrize("raw", [b[1] for b in BAD_BODIES], ids=[b[0] for b in BAD_BODIES])
def test_a_body_that_is_not_a_json_object_is_400_before_anything_runs(server, monkeypatch, tmp_path, manager,
                                                                      load_spy, model_dir_spy, raw):
    before = _snapshot(tmp_path)
    with pytest.raises(server.ApiError) as info:
        _load(server, monkeypatch, raw)
    assert info.value.status == 400
    assert info.value.message == "Request body must be a JSON object"
    assert info.value.type == "invalid_request_error"
    assert model_dir_spy == []
    assert manager.loaded_checks == []
    assert load_spy == []
    assert _snapshot(tmp_path) == before


def test_an_object_body_still_reaches_the_load(server, monkeypatch, manager, load_spy, model_dir_spy):
    resp, status = _load(server, monkeypatch, b'{"model_name": "good"}')
    assert (status, json.loads(resp.response)) == (200, {"message": "Model good loaded successfully."})
    assert model_dir_spy == ["good"]
    assert manager.loaded_checks == ["good"]
    assert load_spy == [("good", {})]
