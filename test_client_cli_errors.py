import importlib.util
import inspect
import io
import json
import os
import sys
import types

import pytest
import requests

CLIENT_PATH = os.path.join(os.path.dirname(__file__), "src", "rkllama", "client", "client.py")


@pytest.fixture
def client(monkeypatch):
    # client.py reads the port at its import. The real rkllama.config reads the ini files of the host
    fake_config = types.ModuleType("rkllama.config")
    fake_config.get = lambda section, key: "8080"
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
        self.text = text or json.dumps(body)

    def iter_lines(self, decode_unicode=False):
        response = requests.Response()
        response.raw = io.BytesIO("\n".join(self._lines).encode(errors="surrogateescape"))
        response.encoding = "utf-8"
        return response.iter_lines(decode_unicode=decode_unicode)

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


def _exit_code(client, monkeypatch, *arguments):
    monkeypatch.setattr(sys, "argv", ["rkllama_client", *arguments])
    try:
        client.main()
    except SystemExit as e:
        return e.code
    return 0


@pytest.mark.parametrize("arg", ["tinyllama", "a/b", "a/b/c", "a/b/f.rkllm", "a/b/f.rkllm/",
                                 "a/b/dir/f.rkllm", "a//f.rkllm/m", "/b/f.rkllm/m", "a/b/README.md/m"])
def test_pull_short_argument_prints_usage_and_sends_nothing(client, monkeypatch, capsys, arg):
    calls = _record_calls(monkeypatch, client, "get", raises=requests.ConnectionError("connection refused"))
    assert _exit_code(client, monkeypatch, "pull", arg) == 1
    out = capsys.readouterr().out
    assert client.PULL_USAGE in out and ".gguf" in out and ".rknn" in out
    assert "Download complete." not in out
    assert calls == []


@pytest.mark.parametrize("path", ["owner/repo/file.rkllm/name", "owner/repo/file.rkllm/library/name",
                                  "owner/repo/RK3588/v1/file.gguf/name", "owner/repo/file.rkllm/name.rkllm"])
def test_pull_sends_the_whole_path(client, monkeypatch, capsys, path):
    _record_calls(monkeypatch, client, "get", FakeResponse())
    calls = _record_calls(monkeypatch, client, "post", FakeResponse(lines=["100%"]))
    assert _exit_code(client, monkeypatch, "pull", path) == 0
    assert [call[1]["json"] for call in calls] == [{"model": path}]


def test_the_interactive_pull_sends_the_typed_name_as_model_name(client, monkeypatch, capsys):
    calls = _record_calls(monkeypatch, client, "post", FakeResponse(lines=["100%"]))
    entries = iter(["owner/repo ", "RK3588/file.rkllm ", "name"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(entries))
    assert client.pull_model("")
    assert [call[1]["json"] for call in calls] == [{"model": "owner/repo/RK3588/file.rkllm", "model_name": "name"}]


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
    (404, {"error": "model 'x' not found"}, "", "model 'x' not found"),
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
    monkeypatch.setattr(client, "check_status", lambda: True)
    monkeypatch.setattr(client, "load_model", lambda name: loaded.append(name) or True)
    monkeypatch.setattr(client, "chat", lambda name: loaded.append(("chat", name)))
    assert _exit_code(client, monkeypatch, "run", "m", "extra") == 1
    assert "run takes one model name" in capsys.readouterr().out
    assert loaded == []


def test_run_with_one_model_loads_and_chats(client, monkeypatch):
    loaded = []
    monkeypatch.setattr(client, "check_status", lambda: True)
    monkeypatch.setattr(client, "load_model", lambda name: loaded.append(name) or True)
    monkeypatch.setattr(client, "chat", lambda name: loaded.append(("chat", name)) or True)
    monkeypatch.setattr(sys, "argv", ["rkllama_client", "run", "m"])
    client.main()
    assert loaded == ["m", ("chat", "m")]


def _plain_output(client, capsys):
    return client.re.sub(r"\033\[[0-9;]*m", "", capsys.readouterr().out)


def test_help_shows_the_pull_form(client, capsys):
    client.print_help()
    assert "pull [<owner>/<repo>/[<folder>/]<file>/<model_name>] " in _plain_output(client, capsys)


HTML = "<html>Internal Server Error</html>"
JSON_LIST = '["not", "an", "object"]'
COMMANDS = {
    "help": "", "list": "", "ps": "", "pull": " [<owner>/<repo>/[<folder>/]<file>/<model_name>]",
    "info": " <model_name>", "rm": " <model_name>", "load": " <model_name>", "unload": " <model_name>",
    "run": " <model_name>",
}


def test_help_shows_each_command_and_its_arguments(client, capsys):
    client.print_help()
    assert dict(client.re.findall(r"^(\w+)(.*?) +: ", _plain_output(client, capsys), client.re.M)) == COMMANDS
    in_main = client.re.findall(r'^ +"(\w+)": ', inspect.getsource(client.main), client.re.M)
    assert {"help", *in_main} == set(COMMANDS)


def test_help_and_wrong_arguments_send_no_request(client, monkeypatch, capsys):
    calls = _record_calls(monkeypatch, client, "get", raises=requests.ConnectionError("connection refused"))
    assert _exit_code(client, monkeypatch) == 0
    assert _exit_code(client, monkeypatch, "help") == 0
    assert _plain_output(client, capsys).count("Available commands:") == 2
    for command, argument in COMMANDS.items():
        if argument == " <model_name>":
            assert _exit_code(client, monkeypatch, command) == 1, command
            assert "You must specify the model name" in capsys.readouterr().out, command
    for arguments in (["serve"], ["update"], ["--no-conda", "list"], ["unknown"]):
        assert _exit_code(client, monkeypatch, *arguments) == 1
        assert f"Unknown command: {arguments[0]}." in _plain_output(client, capsys)
    assert calls == []


def _answer_commands(client, monkeypatch, response):
    monkeypatch.setattr(client, "check_status", lambda: True)
    monkeypatch.setattr(client, "chat", lambda model: True)
    monkeypatch.setattr("builtins.input", lambda prompt: "owner/repo")
    for method in ("get", "post", "delete"):
        _record_calls(monkeypatch, client, method, response)


COMMAND_LINES = [["list"], ["ps"], ["info", "m"], ["rm", "m"], ["load", "m"], ["unload", "m"], ["run", "m"],
                 ["pull"], ["pull", "owner/repo/file.rkllm/name"]]


def test_the_exit_code_is_0_after_success_and_1_after_an_error(client, monkeypatch, capsys):
    for response, code in ((FakeResponse(body={}), 0), (FakeResponse(404, body={"error": "not found"}), 1),
                           (FakeResponse(400, body={"error": "bad request"}), 1), (FakeResponse(500, text=HTML), 1)):
        _answer_commands(client, monkeypatch, response)
        for arguments in COMMAND_LINES:
            assert _exit_code(client, monkeypatch, *arguments) == code, (arguments, response.status_code)
    _answer_commands(client, monkeypatch, FakeResponse(body={"models": [{"name": "m"}]}))
    assert _exit_code(client, monkeypatch, "ps") == 0
    _answer_commands(client, monkeypatch, FakeResponse(lines=["40%", "Error during download: connection reset"]))
    assert _exit_code(client, monkeypatch, "pull", "owner/repo/file.rkllm/name") == 1

    for method in ("get", "post", "delete"):
        _record_calls(monkeypatch, client, method, raises=requests.ConnectionError("connection refused"))
    for arguments in COMMAND_LINES:
        assert _exit_code(client, monkeypatch, *arguments) == 1, arguments


@pytest.mark.parametrize("command", ["load_model", "unload_model"])
@pytest.mark.parametrize("text, shown", [
    (HTML, HTML), (JSON_LIST, JSON_LIST), ('{"error": "no such model"}', "no such model"),
    ('{"error": {"code": 500}}', '{"error": {"code": 500}}'), ('{"error": ""}', '{"error": ""}'),
])
def test_load_and_unload_show_the_status_and_the_error(client, monkeypatch, capsys, command, text, shown):
    _record_calls(monkeypatch, client, "post", FakeResponse(500, text=text))
    assert not getattr(client, command)("m")
    assert _plain_output(client, capsys).endswith(f": 500 - {shown}\n")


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


@pytest.mark.parametrize("answer, reason", [
    ({"raises": requests.ConnectionError("connection refused")}, "connection refused"),
    ({"response": FakeResponse(503, text=HTML)}, f"503 - {HTML}"),
    ({"response": FakeResponse(503, text='{"error": "busy"}')}, "503 - busy"),
])
def test_a_command_without_a_server_shows_the_reason_and_how_to_start_it(client, monkeypatch, capsys, answer, reason):
    _record_calls(monkeypatch, client, "get", **answer)
    loads = _record_calls(monkeypatch, client, "post", FakeResponse())
    assert _exit_code(client, monkeypatch, "load", "m") == 1
    assert loads == []
    out = capsys.readouterr().out
    assert "Server not started" in out and reason in out
    assert "rkllama_server" in out


@pytest.mark.parametrize("error", [KeyboardInterrupt, RuntimeError])
def test_the_server_check_catches_only_errors_of_the_request(client, monkeypatch, error):
    _record_calls(monkeypatch, client, "get", raises=error())
    with pytest.raises(error):
        client.check_status()


ANSWER = 'data: {"choices": [{"delta": {"content": "half"}, "finish_reason": null}]}'
END = 'data: {"choices": [{"delta": {}, "finish_reason": "stop"}]}'


def _lost_connection():
    yield ANSWER.encode()
    raise requests.exceptions.ChunkedEncodingError("connection lost")


class BrokenStream(StreamedResponse):
    def iter_lines(self, decode_unicode=False):
        return _lost_connection()


@pytest.mark.parametrize("stream, response, shown", [
    (True, StreamedResponse(lines=[ANSWER, 'data: {"error": {"message": "the model failed"}}', "data: [DONE]"]),
     "half\nStreaming error: the model failed\n"),
    (True, StreamedResponse(lines=[ANSWER, "data: [DONE]"]), "The stream ended before the answer was complete."),
    *((True, StreamedResponse(lines=[ANSWER, f"data: {frame}", END, "data: [DONE]"]), f"Streaming error: {frame}\n")
      for frame in ('["a"]', '{"error": ""}', '{"error": {}}', '{"choices": [{"del')),
    (True, BrokenStream(), "half\nQuery error: connection lost"),
    (True, StreamedResponse(400, text='{"error": {"message": "bad prompt"}}'), "400 - bad prompt\n"),
    (False, FakeResponse(400, text='{"error": {"message": "bad prompt"}}'), "400 - bad prompt\n"),
])
def test_a_question_without_a_complete_answer_is_not_sent_again(client, monkeypatch, capsys, stream, response, shown):
    _record_calls(monkeypatch, client, "post", response)
    monkeypatch.setattr(client, "STREAM_MODE", stream)
    monkeypatch.setattr(client, "VERBOSE", True)
    client.send_message("m", "failed question")
    assert shown in _plain_output(client, capsys)

    for mode, question, answer in (
            (True, "first", StreamedResponse(lines=[
                ":", ANSWER, 'data:{"choices": [{"delta": {"content": "\u2028\u2029\u0085\udcff"}}]}', END,
                'data: {"choices": [{"delta": null}]}', 'data: {"choices": [], "usage": null}'])),
            (False, "second", FakeResponse(body={"choices": [{"message": {"content": "whole"}}]})),
            (True, "third", StreamedResponse(lines=[ANSWER, END]))):
        monkeypatch.setattr(client, "STREAM_MODE", mode)
        calls = _record_calls(monkeypatch, client, "post", answer)
        client.send_message("m", question)
    assert calls[0][1]["json"]["messages"] == [
        {"role": "user", "content": "first"}, {"role": "assistant", "content": "half\u2028\u2029\u0085\ufffd"},
        {"role": "user", "content": "second"}, {"role": "assistant", "content": "whole"},
        {"role": "user", "content": "third"}]


def test_the_system_prompt_is_the_first_message_of_each_request(client, monkeypatch):
    calls = _record_calls(monkeypatch, client, "post", StreamedResponse(lines=[ANSWER, END]))
    monkeypatch.setattr(client.os, "system", lambda command: 0)
    entries = iter(["q0", "/set system", "old", "/set system", "be brief", "q1", "q2", "/clear", "q3", "exit"])
    monkeypatch.setattr("builtins.input", lambda prompt: next(entries))
    assert client.chat("m")
    system = {"role": "system", "content": "be brief"}
    sent = [call[1]["json"]["messages"] for call in calls]
    assert [[m["content"] for m in messages if m["role"] != "assistant"] for messages in sent] == [
        ["q0"], ["be brief", "q0", "q1"], ["be brief", "q0", "q1", "q2"], ["be brief", "q3"]]
    assert all(messages[0] == system for messages in sent[1:])


def test_an_unknown_size_and_quantization_is_shown_as_a_question_mark(client, monkeypatch, capsys):
    details = {"parameter_size": "", "quantization_level": ""}
    _record_calls(monkeypatch, client, "get", FakeResponse(body={"models": [{"name": "m", "details": details}]}))
    _record_calls(monkeypatch, client, "post", FakeResponse(body={
        "name": "m", "details": details, "parameters": "num_ctx 4096", "size": 1, "model_info": {}}))
    client.list_running_models()
    running = capsys.readouterr().out
    client.show_model_info("m")
    shown = capsys.readouterr().out
    for out, labels in ((running, ("Parameter size", "Quantization")),
                        (shown, ("Parameter size", "Quantization"))):
        lines = client.re.sub(r"\033\[[0-9;]*m", "", out).splitlines()
        for label in labels:
            assert [line.strip("│").split() for line in lines if label in line] == [label.split() + ["?"]]


def test_info_shows_the_size_of_the_details(client, monkeypatch, capsys):
    _record_calls(monkeypatch, client, "post", FakeResponse(body={
        "name": "m", "details": {"parameter_size": "3B"}, "parameters": "num_ctx 4096", "size": 1}))
    assert client.show_model_info("m")
    lines = _plain_output(client, capsys).splitlines()
    assert [line.strip("│").split() for line in lines if "Parameter size" in line] == [["Parameter", "size", "3B"]]


def test_info_shows_a_long_template_on_one_line(client, monkeypatch, capsys):
    template = "{%- if tools %}\n    {{- 'x' }}\n{%- endif %}\n" * 20
    _record_calls(monkeypatch, client, "post", FakeResponse(body={"name": "m", "template": template, "size": 1}))
    assert client.show_model_info("m")
    lines = _plain_output(client, capsys).splitlines()
    shown = [line for line in lines if "Template" in line]
    assert len(shown) == 1 and "{%- if tools %} {{- 'x' }}" in shown[0] and "..." in shown[0]
    assert not [line for line in lines if "endif" in line and "Template" not in line]
    assert {len(line) for line in lines if line.startswith("│")} == {82}
