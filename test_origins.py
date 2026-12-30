"""The rules for the Origin header, through the real Flask and flask-cors, because the order of the hook, the
route and the headers is theirs. The routes are replaced by a recorder."""
import pytest

pytest.importorskip("flask")
pytest.importorskip("flask_cors")

from test_gguf_proxy_busy import FakeManager, _load_server

import rkllama.config

HOST = "board_1.lan:8080"
FOREIGN = "http://other.example"


@pytest.fixture
def load(monkeypatch, tmp_path):
    """load(origins) -> (Flask test client, the calls of the routes)."""
    def load(origins=""):
        monkeypatch.setitem(rkllama.config.config.config, "server", dict(rkllama.config.config.config["server"]))
        rkllama.config.set("server", "origins", origins)
        app = _load_server(monkeypatch, tmp_path, FakeManager(), real_flask=True).app
        calls = []
        for endpoint in app.view_functions:
            app.view_functions[endpoint] = lambda endpoint=endpoint, **kwargs: calls.append(endpoint) or "ran"
        return app.test_client(), calls
    return load


def _ask(client, origin=None, method="GET", path="/api/tags", **headers):
    if origin is not None:
        headers["Origin"] = origin
    return client.open(path, method=method, headers={"Host": HOST, **headers})


def test_a_foreign_origin_gets_403_on_each_route_and_the_route_does_not_run(load):
    client, calls = load()
    routes = [(rule.rule.replace("<path:", "<"), method) for rule in client.application.url_map.iter_rules()
              for method in rule.methods]
    assert ("/api/delete", "DELETE") in routes and ("/v1/chat/completions", "POST") in routes

    for path, method in routes:
        answer = _ask(client, FOREIGN, method, path)
        assert (path, method, answer.status_code, calls) == (path, method, 403, [])
        assert "Access-Control-Allow-Origin" not in answer.headers

    message = "This origin is not allowed. To allow it, add it to the key origins in [server]"
    assert _ask(client, FOREIGN, "DELETE", "/api/delete").json == {"error": message}
    assert _ask(client, FOREIGN, "POST", "/v1/chat/completions").json == {"error": {
        "message": message, "type": "api_error", "param": None, "code": None}}


def test_a_request_without_an_origin_passes_and_names_no_origin(load):
    client, calls = load("http://chat.lan")

    answer = _ask(client)

    assert (answer.status_code, len(calls)) == (200, 1)
    # If a file answer permits all origins, a page of another origin can read it from the browser cache
    assert "Access-Control-Allow-Origin" not in answer.headers


@pytest.mark.parametrize("host", [HOST, "chat.lan", "192.168.1.5:8080", "[fd00::5]:8080"])
def test_a_page_of_the_own_host_passes(load, host):
    client, calls = load()

    assert [_ask(client, f"{scheme}://{host}", Host=host).status_code for scheme in ("http", "https")] == [200, 200]
    assert len(calls) == 2


@pytest.mark.parametrize("origin", [
    "http://localhost", "https://localhost:3000", "http://127.0.0.1:5173", "http://0.0.0.0:80",
    "app://obsidian.md", "file://", "tauri://localhost", "vscode-webview://abc", "vscode-file://vscode-app"])
def test_the_default_origins_of_ollama_pass(load, origin):
    client, calls = load()

    assert (_ask(client, origin).status_code, len(calls)) == (200, 1)


@pytest.mark.parametrize("origin", [
    "null", "http://localhost.other.example", "http://localhostx", "http://127.0.0.1.other.example:80",
    "http://127a0b0c1", "http://board_1.lan", "http://board_1.lan:8081", "chrome-extension://abc", "https://chat.lan"])
def test_an_origin_that_only_looks_like_a_permitted_one_gets_403(load, origin):
    client, calls = load("http://chat.lan")

    assert (_ask(client, origin).status_code, calls) == (403, [])


@pytest.mark.parametrize("origin, status", [
    ("http://chat.lan", 200), ("http://a.web.lan", 200), ("safari-web-extension://AB-1", 200),
    ("http://chat.lan.other.example", 403), ("http://web.lan", 403), ("moz-extension://AB-1", 403)])
def test_the_key_adds_exact_origins_and_patterns(load, origin, status):
    client, _ = load("http://Chat.lan, http://*.web.lan,,safari-web-extension://AB*")

    assert _ask(client, origin).status_code == status


def test_a_preflight_of_a_permitted_origin_gets_the_cors_headers_and_does_not_run_the_route(load):
    client, calls = load("http://chat.lan")

    answer = _ask(client, "http://chat.lan", "OPTIONS", "/api/chat",
                  **{"Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "content-type"})

    assert (answer.status_code, calls) == (200, [])
    assert answer.headers["Access-Control-Allow-Origin"] == "http://chat.lan"
    assert answer.headers["Access-Control-Allow-Headers"] == "content-type"
    assert "POST" in answer.headers["Access-Control-Allow-Methods"]


def test_the_log_names_the_refused_origin(load, caplog):
    client, _ = load()

    _ask(client, "http://other.example\tline", path="/api/tags%0Aline")

    assert [r.getMessage() for r in caplog.records if r.name == "rkllama.server"] == [
        "Refused GET '/api/tags\\nline': the key origins in [server] does not allow the origin 'http://other.example\\tline'"]
