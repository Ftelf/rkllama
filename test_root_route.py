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
