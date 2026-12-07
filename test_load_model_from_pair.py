"""Legacy /load_model takes "from" and "huggingface_path" as a pair: both or neither (issue #152).

The route checked `"from" in data or "huggingface_path" in data` and then indexed both keys,
so a body with only one of them raised KeyError: a 500 with a traceback instead of a 400.
Exactly one key now answers 400 naming the missing key, before the manager is asked and
before anything is loaded or written. Both keys or neither: unchanged.

Off-device: fake-module pattern; fixtures from test_model_path_containment (tmp models dir).
"""
import json

import pytest

from test_gguf_proxy_busy import FakeRequest
from test_model_path_containment import _snapshot, manager, server, tree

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
    resp, status = server.load_model_route()
    return status, json.loads(resp.response)


@pytest.mark.parametrize("value", ["set", None], ids=["value", "null"])
@pytest.mark.parametrize("sent, missing", [("from", "huggingface_path"), ("huggingface_path", "from")])
def test_one_key_of_the_pair_answers_400_naming_the_missing_key(server, monkeypatch, tmp_path, manager, load_spy,
                                                                sent, missing, value):
    # "Present" means the key is in the body, whatever its value (a null value is issue #173's)
    before = _snapshot(tmp_path)
    status, body = _load(server, monkeypatch, {"model_name": "good", sent: PAIR[sent] if value else None})
    assert status == 400
    assert body == {"error": f"Missing '{missing}': send both 'from' and 'huggingface_path', or neither."}
    assert load_spy == []
    assert manager.loaded_checks == []
    assert _snapshot(tmp_path) == before


# --- controls: both keys or neither behave as before -------------------------------------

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
    # The check runs before the already-loaded check (decision on issue #152): before the fix this
    # body answered 200 "Nothing to do" for a loaded model, now it is the same 400 as for any model.
    monkeypatch.setattr(manager, "exists_model_loaded", lambda name: True)
    status, body = _load(server, monkeypatch, {"model_name": "good", "from": "good.rkllm"})
    assert status == 400
    assert body["error"].startswith("Missing 'huggingface_path'")
    assert load_spy == []
