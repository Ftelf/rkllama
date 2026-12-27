"""`library` is the default namespace of a model name (Ollama types/model/name.go, DefaultName), so
"library/m" is the model "m", and "alice/m" is another model."""
import json
import logging
import os
import re
import shutil
import threading

import pytest

from test_api_errors import LOADING_ROUTES, _error_of_the_path, _load_error_at_route, real_loader
from test_empty_prompt import LOADED, UNLOADED, _client
from test_gguf_proxy_busy import FakeRequest, flask_answer
from test_model_path_containment import MODELFILE, _snapshot_with_content, manager, server, tree  # noqa: F401 (fixtures)
from test_model_path_containment_reads import MODEL_ROUTES, RKNN_ROUTES, _rknn_request, rknn_handlers  # noqa: F401 (fixture)
from test_pull import _api_pull, _legacy_pull, hub, models, old_model  # noqa: F401 (fixtures)

CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")
WRITES = ("/api/create", "/api/pull", "/pull")
PULL = {"model": "o/r/f.rkllm"}
# path: (key of the model name, the other fields of the body)
FIELDS = {**{path: ("model", body) for _, path, body in MODEL_ROUTES},
          "/api/show": ("model", {}), "/api/delete": ("model", {}), "/rm": ("model", {}),
          "/load_model": ("model_name", {}), "/unload_model": ("model_name", {}),
          "/api/create": ("model", {"modelfile": MODELFILE}),
          "/api/pull": ("model_name", PULL), "/pull": ("model_name", PULL)}
OPENAI_MODEL = "/v1/models/<path:model_name>"
TEXT_PATHS = [path for _, path, _ in MODEL_ROUTES]
RKNN_PATHS = [path for _, path in RKNN_ROUTES]
PATHS = [*FIELDS, *RKNN_PATHS, OPENAI_MODEL]


class Client:
    def __init__(self, server, manager, monkeypatch, models, handlers):
        self.server, self.monkeypatch, self.models, self.handlers = server, monkeypatch, models, handlers
        self.used = []
        is_gguf_model = server.is_gguf_model
        monkeypatch.setattr(server, "is_gguf_model", lambda name: self.used.append(name) or is_gguf_model(name))
        monkeypatch.setattr(server, "forward_request_to_llama_cpp_worker", lambda request: "proxied")
        self.real_load_model = server.load_model
        monkeypatch.setattr(server, "load_model", lambda name: self.used.append(name) or (None, None))
        monkeypatch.setattr(server, "extract_model_details", lambda path: {})
        monkeypatch.setattr(server, "modelfile_context_length", lambda name, path: 2048)
        manager.exists_model_loaded = lambda name: self.used.append(name) or self.path == "/unload_model"
        manager.unload_when_idle = lambda name, reason: self.used.append(name)

    def ask(self, path, name):
        """(status, body) for a request with this model name to a server that has only the model "m"."""
        self.path = path
        self.used.clear()
        shutil.rmtree(self.models)
        (self.models / "m").mkdir(parents=True)
        files = ["encoder.rknn", "whisper.ini"] if path in RKNN_PATHS else ["m.gguf" if path in TEXT_PATHS else "m.rkllm"]
        for file in files:
            (self.models / "m" / file).write_bytes(b"")
            os.utime(self.models / "m" / file, (0, 0))
        self.before = _snapshot_with_content(self.models)

        args = ()
        if path == OPENAI_MODEL:
            args, request = (name,), FakeRequest("/v1/models/m", {})
        elif path in RKNN_PATHS:
            request = _rknn_request(path, name)
        else:
            key, body = FIELDS[path]
            request = FakeRequest(path, {**body, key: name})
        self.monkeypatch.setattr(self.server, "request", request)
        answer = flask_answer(self.server, lambda: self.server.app.routes[path](*args))
        answer, status = answer if isinstance(answer, tuple) else (answer, 200)
        for handler in self.handlers.values():
            self.used += handler.calls
            handler.calls.clear()
        content = getattr(answer, "response", answer)
        return status, content.decode() if isinstance(content, bytes) else "".join(content)

    def unchanged(self):
        return self.used == [] and _snapshot_with_content(self.models) == self.before


@pytest.fixture
def client(server, manager, monkeypatch, models, hub, rknn_handlers):
    return Client(server, manager, monkeypatch, models, rknn_handlers)


def _refusal(path, status, message, type, param=None):
    if path == "/pull":
        return 200, f"Error: {message}\n"
    openai = {"message": message, "type": type, "param": param, "code": None}
    return status, json.dumps({"error": openai if path.startswith("/v1/") else message})


def _invalid(path):
    return _refusal(path, 400, "Invalid model name", "invalid_request_error", "model")


def test_each_route_takes_library_as_the_model_itself_and_refuses_another_namespace(client):
    for path in PATHS:
        plain = client.ask(path, "m")
        used, files = list(client.used), _snapshot_with_content(client.models)
        assert (path, plain[0], set(used) <= {"m"}, "Error" in plain[1]) == (path, 200, True, False)
        for name in ("library/m", "Library/m"):
            assert (path, name, client.ask(path, name), client.used) == (path, name, plain, used)
            assert _snapshot_with_content(client.models) == files

        refused = _invalid(path) if path in WRITES else _refusal(path, 404, "model 'alice/m' not found", "not_found_error")
        assert (path, client.ask(path, "alice/m"), client.unchanged()) == (path, refused, True)


def test_each_route_refuses_a_name_with_a_control_character_or_a_bad_part(client, monkeypatch, caplog):
    caplog.set_level(logging.DEBUG)
    monkeypatch.setattr(client.server, "DEBUG_MODE", True)
    for path in PATHS:
        for name in ("m\nERROR", "library/m\x1b[31m", "alice\x7f/m", "m\x85", "alice/b/m", "/m", "alice/", "../m", "alice/.."):
            assert (path, name, client.ask(path, name), client.unchanged()) == (path, name, _invalid(path), True)
    # `path` of Flask takes no newline, so such a name needs the rule without `path`
    assert client.server.app.routes["/v1/models/<model_name>"] is client.server.app.routes[OPENAI_MODEL]
    assert [record.getMessage() for record in caplog.records if CONTROL.search(record.getMessage())] == []


def test_the_404_of_a_missing_model_has_the_name_of_the_request(client, manager, monkeypatch):
    def load_during_another_request(*args, **kwargs):
        other = threading.Thread(target=client.server._request_model_name, args=("library/other",))
        other.start()
        other.join()
        return client.real_load_model(*args, **{"loaded_by": "test", **kwargs})

    monkeypatch.setattr(client.server, "load_model", load_during_another_request)
    manager.load_and_begin_request = real_loader(client.server)
    for path in ("/api/show", "/api/delete", "/rm", "/load_model", OPENAI_MODEL, *RKNN_PATHS):
        for name in ("library/x", "x"):
            not_found = _refusal(path, 404, f"model '{name}' not found", "not_found_error")
            assert (path, client.ask(path, name)) == (path, not_found)


def test_the_404_of_a_failed_load_has_the_name_of_the_request(monkeypatch, tmp_path, caplog):
    for endpoint, path in LOADING_ROUTES:
        caplog.clear()
        assert _load_error_at_route(monkeypatch, tmp_path, caplog, endpoint, path, False, "library/x") == (
            404, _error_of_the_path(path, "model 'library/x' not found", "not_found_error"))


def test_the_local_name_in_the_path_of_a_pull_follows_the_same_rule(server, monkeypatch, hub, models, old_model):
    before = _snapshot_with_content(models)
    with pytest.raises(server.ApiError) as info:
        _api_pull(server, monkeypatch, model="o/r/f.rkllm/alice/m")
    assert (info.value.status, info.value.message) == (400, "Invalid model name")
    assert list(_legacy_pull(server, monkeypatch, model="o/r/f.rkllm/alice/m").response) == ["Error: Invalid model name\n"]
    assert hub.asked == [] and _snapshot_with_content(models) == before

    for pull in (_api_pull, _legacy_pull):
        (old_model / "f.rkllm").write_bytes(b"old")
        list(pull(server, monkeypatch, model="o/r/f.rkllm/library/m").response)
        assert (old_model / "f.rkllm").read_bytes() != b"old"
    assert sorted(p.name for p in models.iterdir()) == ["good", "m"]


def test_a_model_loaded_by_a_chat_unloads_under_the_same_name(monkeypatch, tmp_path):
    ask = _client(monkeypatch, tmp_path)
    ask.manager.exists_model_loaded = lambda name: ("load", name) in ask.manager.events
    assert ask("/api/chat", {"model": "library/m", "messages": [{"role": "user", "content": "q"}]})[0] == 200
    monkeypatch.setattr(ask.server, "request", FakeRequest("/unload_model", {"model_name": "library/m"}))
    assert ask.server.unload_model_route()[1] == 200
    assert ask.manager.events == LOADED + UNLOADED
