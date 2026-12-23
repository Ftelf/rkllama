import json

import pytest

from test_api_errors import BAD_BODIES, RawBodyRequest, assert_api_error
from test_load_model_from_pair import load_spy
from test_model_path_containment import _snapshot, manager, server, tree


@pytest.mark.parametrize("raw", [raw for _, raw in BAD_BODIES] + [b"5"], ids=[bad_id for bad_id, _ in BAD_BODIES] + ["number"])
def test_a_body_that_is_not_a_json_object_answers_400_before_any_load(server, monkeypatch, tmp_path, manager,
                                                                      load_spy, raw):
    monkeypatch.setattr(server, "request", RawBodyRequest("/load_model", raw))
    before = _snapshot(tmp_path)
    with pytest.raises(server.ApiError) as info:
        server.load_model_route()
    assert_api_error(info.value, 400, "Request body must be a JSON object", "invalid_request_error")
    assert load_spy == []
    assert manager.loaded_checks == []
    assert _snapshot(tmp_path) == before


def test_a_raw_json_object_body_still_loads_the_model(server, monkeypatch, manager, load_spy):
    monkeypatch.setattr(server, "request", RawBodyRequest("/load_model", b'{"model_name": "good"}'))
    resp, status = server.load_model_route()
    assert (status, json.loads(resp.response)) == (200, {"message": "Model good loaded successfully."})
    assert load_spy == [("good", {})]
