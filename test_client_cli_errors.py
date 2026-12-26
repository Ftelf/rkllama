import importlib.util
import inspect
import os
import sys
import types

import pytest
import requests

CLIENT_PATH = os.path.join(os.path.dirname(__file__), "src", "rkllama", "client", "client.py")


@pytest.fixture
def client(monkeypatch):
    # client.py reads the port at its import. The real rkllama.config reads the ini files of the host
    # and writes config.env
    fake_config = types.ModuleType("rkllama.config")
    fake_config.get = lambda section, key: "8080"
    fake_config.get_path = lambda *a: "/nonexistent"
    fake_pkg = types.ModuleType("rkllama")
    fake_pkg.config = fake_config
    monkeypatch.setitem(sys.modules, "rkllama", fake_pkg)
    monkeypatch.setitem(sys.modules, "rkllama.config", fake_config)
    spec = importlib.util.spec_from_file_location("rkllama_client_under_test", CLIENT_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeResponse:
    def __init__(self, status_code=200, lines=(), body=None, text=""):
        self.status_code = status_code
        self._lines = list(lines)
        self._body = body
        self.text = text

    def iter_lines(self, decode_unicode=False):
        return iter(self._lines)

    def json(self):
        if self._body is None:
            raise ValueError("not JSON")
        return self._body


def _record_calls(monkeypatch, client, method, response=None, raises=None):
    calls = []

    def fake(url, **kwargs):
        calls.append((url, kwargs))
        if raises is not None:
            raise raises
        return response

    monkeypatch.setattr(client.requests, method, fake)
    return calls


@pytest.mark.parametrize("arg", ["tinyllama", "a/b", "a/b/c"])
def test_pull_short_argument_prints_usage_and_sends_nothing(client, monkeypatch, capsys, arg):
    calls = _record_calls(monkeypatch, client, "post", FakeResponse())
    client.pull_model(arg)
    out = capsys.readouterr().out
    assert "username/repo_id/model_file.rkllm/custom_model_name" in out
    assert "Download complete." not in out
    assert calls == []


def test_pull_four_part_argument_sends_model_and_name(client, monkeypatch, capsys):
    calls = _record_calls(monkeypatch, client, "post", FakeResponse(lines=["100%"]))
    client.pull_model("owner/repo/file.rkllm/name")
    assert len(calls) == 1
    assert calls[0][1]["json"] == {"model": "owner/repo/file.rkllm", "model_name": "name"}


# /pull answers 200 also for an error, which is a line of the stream that starts with "Error"
@pytest.mark.parametrize("error_line", [
    "Error: Invalid path 'a/b'",
    "Error: Unable to retrieve file size.",
    "Error during download: connection reset",
])
def test_pull_error_line_is_shown_without_download_complete(client, monkeypatch, capsys, error_line):
    _record_calls(monkeypatch, client, "post",
                  FakeResponse(lines=["Downloading f.rkllm (1.00 MB)...", "40%", error_line]))
    client.pull_model("owner/repo/file.rkllm/name")
    out = capsys.readouterr().out
    assert error_line in out
    assert "Download complete." not in out


def test_pull_good_stream_ends_with_download_complete(client, monkeypatch, capsys):
    _record_calls(monkeypatch, client, "post",
                  FakeResponse(lines=["Downloading f.rkllm (1.00 MB)...", "50%", "100%"]))
    client.pull_model("owner/repo/file.rkllm/name")
    assert "Download complete." in capsys.readouterr().out


@pytest.mark.parametrize("status, body, text, expected", [
    (404, {"error": "Model directory for 'x' not found"}, "", "Model directory for 'x' not found"),
    (400, {"error": "Please specify a model."}, "", "Please specify a model."),
    (500, None, "<html>Internal Server Error</html>", "<html>Internal Server Error</html>"),
    (500, ["not", "an", "object"], '["not", "an", "object"]', '["not", "an", "object"]'),
    (500, {"message": "no error key"}, '{"message": "no error key"}', '{"message": "no error key"}'),
])
def test_rm_failure_prints_status_and_error(client, monkeypatch, capsys, status, body, text, expected):
    _record_calls(monkeypatch, client, "delete", FakeResponse(status_code=status, body=body, text=text))
    client.remove_model("x")
    out = capsys.readouterr().out
    assert str(status) in out
    assert expected in out
    assert "successfully deleted" not in out


def test_rm_success_prints_success(client, monkeypatch, capsys):
    _record_calls(monkeypatch, client, "delete",
                  FakeResponse(status_code=200, body={"message": "ok"}))
    client.remove_model("x")
    assert "successfully deleted" in capsys.readouterr().out


@pytest.mark.parametrize("exc", [
    requests.ConnectionError("connection refused"),
    requests.Timeout("read timed out"),
])
def test_rm_request_error_prints_error_without_traceback(client, monkeypatch, capsys, exc):
    _record_calls(monkeypatch, client, "delete", raises=exc)
    client.remove_model("x")
    assert str(exc) in capsys.readouterr().out


def test_run_with_extra_argument_prints_usage_and_loads_nothing(client, monkeypatch, capsys):
    loaded = []
    monkeypatch.setattr(client, "check_status", lambda: 200)
    monkeypatch.setattr(client, "load_model", lambda name: loaded.append(name) or True)
    monkeypatch.setattr(client, "chat", lambda name: loaded.append(("chat", name)))
    monkeypatch.setattr(sys, "argv", ["rkllama_client", "run", "m", "extra"])
    client.main()
    assert "run takes one model name" in capsys.readouterr().out
    assert loaded == []


def test_run_with_one_model_loads_and_chats(client, monkeypatch):
    loaded = []
    monkeypatch.setattr(client, "check_status", lambda: 200)
    monkeypatch.setattr(client, "load_model", lambda name: loaded.append(name) or True)
    monkeypatch.setattr(client, "chat", lambda name: loaded.append(("chat", name)))
    monkeypatch.setattr(sys, "argv", ["rkllama_client", "run", "m"])
    client.main()
    assert loaded == ["m", ("chat", "m")]


def _plain_output(client, capsys):
    return client.re.sub(r"\033\[[0-9;]*m", "", capsys.readouterr().out)


def test_help_shows_four_part_pull_form(client, capsys):
    client.print_help()
    assert "pull [<owner>/<repo>/<file>/<model_name>] " in _plain_output(client, capsys)


def test_help_shows_the_commands_of_main_and_their_required_model_name(client, monkeypatch, capsys):
    client.print_help()
    in_help = dict(client.re.findall(r"^(\w+)(.*?) +: ", _plain_output(client, capsys), client.re.M))
    accepted = set(client.re.findall(r'command == "(\w+)"', inspect.getsource(client.main)))
    # serve calls a script that does not exist
    assert set(in_help) == accepted - {"serve"}

    monkeypatch.setattr(client, "check_status", lambda: 200)
    for name in ("list_models", "list_running_models", "update"):
        monkeypatch.setattr(client, name, lambda: None)
    monkeypatch.setattr(client, "pull_model", lambda model: None)
    for command, argument in in_help.items():
        monkeypatch.setattr(sys, "argv", ["rkllama_client", command])
        client.main()
        needs_model = "You must specify the model name" in capsys.readouterr().out
        assert (argument == " <model_name>") == needs_model, command


USAGE = {"prompt_tokens": 8, "completion_tokens": 5, "total_tokens": 13}
TIMINGS = {"prompt_ms": 500.0, "predicted_ms": 2000.0, "predicted_per_second": 2.5}


class StreamedResponse(FakeResponse):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _send(client, monkeypatch, capsys, response, stream, verbose):
    calls = _record_calls(monkeypatch, client, "post", response)
    monkeypatch.setattr(client, "STREAM_MODE", stream)
    monkeypatch.setattr(client, "VERBOSE", verbose)
    monkeypatch.setattr(client, "HISTORY", [])
    client.send_message("m", "q")
    return calls[0][1]["json"], client.re.sub(r"\033\[[0-9;]*m", "", capsys.readouterr().out)


@pytest.mark.parametrize("verbose", [True, False])
def test_a_verbose_stream_asks_for_the_usage_and_shows_the_speed(client, monkeypatch, capsys, verbose):
    lines = ['data: {"model": "m", "choices": [{"delta": {"content": "hi"}, "finish_reason": "stop"}]}']
    if verbose:
        lines.append("data: " + client.json.dumps({"model": "m", "choices": [], "usage": USAGE, "timings": TIMINGS}))
    body, out = _send(client, monkeypatch, capsys, StreamedResponse(lines=lines + ["data: [DONE]"]), True, verbose)
    assert body.get("stream_options") == ({"include_usage": True} if verbose else None)
    assert "hi" in out
    for shown in ("5  (total: 13)", "Finish reason", "2.50", "0.500s", "2.000s"):
        assert (shown in out) == verbose, shown


def test_a_verbose_answer_without_timings_shows_the_tokens_and_no_speed(client, monkeypatch, capsys):
    answer = {"model": "m", "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}], "usage": USAGE}
    body, out = _send(client, monkeypatch, capsys, FakeResponse(body=answer), False, True)
    assert "stream_options" not in body
    assert "5  (total: 13)" in out and "Tokens/sec" not in out


def test_a_command_without_a_server_names_the_command_that_starts_it(client, monkeypatch, capsys):
    monkeypatch.setattr(client, "check_status", lambda: None)
    monkeypatch.setattr(sys, "argv", ["rkllama_client", "list"])
    with pytest.raises(SystemExit):
        client.main()
    out = capsys.readouterr().out
    assert "Server not started" in out
    assert "rkllama_server" in out


def test_an_unknown_size_and_quantization_is_shown_as_a_question_mark(client, monkeypatch, capsys):
    details = {"parameter_size": "", "quantization_level": ""}
    _record_calls(monkeypatch, client, "get", FakeResponse(body={"models": [{"name": "m", "details": details}]}))
    _record_calls(monkeypatch, client, "post", FakeResponse(body={
        "name": "m", "details": details, "parameters": "", "size": 1, "model_info": {"general.size_label": ""}}))
    client.list_running_models()
    running = capsys.readouterr().out
    client.show_model_info("m")
    shown = capsys.readouterr().out
    for out, labels in ((running, ("Parameter size", "Quantization")),
                        (shown, ("Parameter size", "Quantization", "general.size_label"))):
        lines = client.re.sub(r"\033\[[0-9;]*m", "", out).splitlines()
        for label in labels:
            assert [line.strip("│").split() for line in lines if label in line] == [label.split() + ["?"]]
