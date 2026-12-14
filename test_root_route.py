"""
Off-device test for GET / (issue #226).

Ollama v0.40.21 answers GET and HEAD / with the plain text "Ollama is running"
and status 200 (docs/specs/ollama-v0.40.21/server/routes.go, "General").
rkllama answered a JSON welcome object with a mistyped upstream link.

server.py is loaded with the fake-Flask harness of test_gguf_proxy_busy.py.
Its FakeResponse drops status and mimetype, so this test replaces
server.Response with a recorder. Flask adds HEAD to every GET route; the fake
app cannot show that, so HEAD is checked on the board (PR evidence).
"""
from test_gguf_proxy_busy import FakeManager, _load_server


class RecordedResponse:
    def __init__(self, response=None, status=None, mimetype=None, content_type=None, **kwargs):
        self.response = response
        self.status = status
        self.mimetype = mimetype
        self.content_type = content_type


def test_root_answers_ollama_is_running_as_plain_text(monkeypatch, tmp_path):
    server = _load_server(monkeypatch, tmp_path, FakeManager())
    monkeypatch.setattr(server, "Response", RecordedResponse)

    answer = server.default_route()

    assert isinstance(answer, RecordedResponse)
    assert answer.response == "Ollama is running"
    assert answer.status == 200
    assert answer.mimetype == "text/plain"
