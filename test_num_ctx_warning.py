"""The warning about a num_ctx that differs from the one the model is loaded with, at the real routes."""
import pytest

from test_answer_at_route import ROUTES, EmbedWorker, _request, _route
from test_gguf_proxy_busy import FakeRequest
from test_request_log import ScriptedManager

LOADED = 8192
MODELFILE = "4096"
ONLY_LOAD = {"chat": {"messages": []}, "generate": {"prompt": ""}, "embed": {"input": ""}}


def _warnings(monkeypatch, tmp_path, caplog, endpoint, fields, loaded=LOADED):
    worker = (EmbedWorker if endpoint == "embed" else lambda **kwargs: ScriptedManager(["a"], "finished", **kwargs))(
        context_length=loaded)
    server, _ = _route(monkeypatch, tmp_path, worker)
    monkeypatch.setattr(server, "get_model_full_options", lambda name, path, options: {"num_ctx": MODELFILE, **options})
    route, path, _ = ROUTES[endpoint]
    monkeypatch.setattr(server, "request", FakeRequest(path, {**_request(endpoint, False), **fields}))
    _, status = getattr(server, route)()
    assert status == 200
    return [r.getMessage() for r in caplog.records if "num_ctx" in r.getMessage()]


@pytest.mark.parametrize("only_load", [False, True], ids=["run", "only-load"])
@pytest.mark.parametrize("endpoint", ROUTES)
def test_another_num_ctx_in_the_request_gives_one_warning(monkeypatch, tmp_path, caplog, endpoint, only_load):
    fields = {"options": {"NUM_CTX": 2048.0}, **(ONLY_LOAD[endpoint] if only_load else {})}
    assert _warnings(monkeypatch, tmp_path, caplog, endpoint, fields) == [
        "Request asks for num_ctx=2048, but the model is loaded with 8192; using 8192 (unload the model to load it "
        "with another context length)"]


def test_the_last_spelling_of_num_ctx_in_the_request_counts(monkeypatch, tmp_path, caplog):
    fields = {"options": {"num_ctx": 4096, " NUM_CTX ": 2048}}
    warning, = _warnings(monkeypatch, tmp_path, caplog, "chat", fields)
    assert warning.startswith("Request asks for num_ctx=2048, ")


@pytest.mark.parametrize("options, loaded", [({}, LOADED), ({"num_ctx": None}, LOADED), ({"num_ctx": LOADED}, LOADED),
                                             ({"num_ctx": 2048}, None)],
                         ids=["not-sent", "null", "the-same", "loaded-length-not-known"])
def test_no_warning_without_another_num_ctx_in_the_request(monkeypatch, tmp_path, caplog, options, loaded):
    assert _warnings(monkeypatch, tmp_path, caplog, "chat", {"options": options}, loaded) == []
