import json
import sys
import types

from test_api_errors import assert_fixed_500_and_traceback, path_error
from test_gguf_proxy_busy import FakeRequest, flask_answer
from test_model_path_containment import MODELFILE, _answer, manager, server, tree  # noqa: F401 (fixtures)

MANAGEMENT_ROUTES = ["/api/create", "/api/show", "/api/tags", "/api/ps", "/api/delete", "/api/pull", "/v1/models",
                     "/v1/models/<model_name>", "/load_model"]


def test_an_unexpected_exception_on_a_management_route_is_a_fixed_500(server, manager, monkeypatch, caplog):
    import rkllama.config
    error = path_error()

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(rkllama.config, "get_path", fail)
    monkeypatch.setattr(server, "_model_or_name", fail)
    monkeypatch.setattr(server, "_model_dir", fail)
    manager.workers = types.SimpleNamespace(items=fail)
    for path in MANAGEMENT_ROUTES:
        caplog.clear()
        monkeypatch.setattr(server, "request", FakeRequest(path, {"model_name": "m"}))
        route = server.app.routes[path]
        args = ["m"] if "<model_name>" in path else []
        record = assert_fixed_500_and_traceback(server, caplog, path, lambda: route(*args), error)
        assert record.getMessage() == f"Error in {route.__name__}"


def test_a_body_that_the_client_cut_off_is_400(server, monkeypatch):
    """Werkzeug raises ClientDisconnected for it, also with silent=True. Any other exception stays a 500."""
    disconnected = Exception("400 Bad Request")
    disconnected.code = 400
    for path in ("/api/delete", "/api/chat"):
        for error, expected in ((disconnected, (400, {"error": "Request body must be a JSON object"})),
                                (MemoryError(), (500, {"error": server.INTERNAL_ERROR_MESSAGE}))):
            def get_json(force=False, silent=False, error=error):
                raise error

            monkeypatch.setattr(server, "request", types.SimpleNamespace(path=path, get_json=get_json))
            response, status = flask_answer(server, server.app.routes[path])
            assert (status, json.loads(response.response)) == expected


def test_create_for_a_name_that_is_a_plain_file_is_500(server, monkeypatch, tree):
    (tree / "models" / "plain").write_text("not a model dir")
    response, status = _answer(server, monkeypatch, "create_model", "/api/create", {"model": "plain", "modelfile": MODELFILE})
    assert (status, json.loads(response.response)) == (500, {"error": server.INTERNAL_ERROR_MESSAGE})


def test_show_for_a_modelfile_that_is_not_utf8_is_500(server, monkeypatch, tree):
    (tree / "models" / "good" / "Modelfile").write_bytes(b'SYSTEM="\xff"\n')
    response, status = _answer(server, monkeypatch, "show_model_info", "/api/show", {"model": "good"})
    assert (status, json.loads(response.response)) == (500, {"error": server.INTERNAL_ERROR_MESSAGE})


def test_load_model_without_a_free_model_slot_is_503(server, monkeypatch, manager):
    message = "Cannot load model 'good': all 1 model slots are taken"

    def add_worker(*args, **kwargs):
        raise server.ModelSlotsBusy(message)

    manager.add_worker = add_worker
    monkeypatch.setattr(sys.modules["flask"], "request", types.SimpleNamespace(headers={}))
    monkeypatch.setattr(server, "is_rkllm_model", lambda name: False)
    monkeypatch.setattr(server, "is_gguf_model", lambda name: True)
    response, status = _answer(server, monkeypatch, "load_model_route", "/load_model", {"model_name": "good"})
    assert (status, json.loads(response.response)) == (503, {"error": message})
