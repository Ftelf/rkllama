"""The log levels after main() of the server, with and without --debug."""
import ast
import logging
import multiprocessing
import sys
import types
from pathlib import Path

import pytest

from test_config_values import load  # noqa: F401 (fixture)
from test_gguf_proxy_busy import FakeManager, _load_server
from test_model_files_without_folder import _join_cleanup
from test_tool_calls import _server_utils
from test_worker_pipe_guard import _install_fakes, _load_worker_module

SRC = Path(__file__).resolve().parent / "src"


@pytest.fixture
def start(monkeypatch, load):  # noqa: F811
    """Runs main() of a server up to app.run. The root logger has the level INFO, which the server sets
    at its import without RKLLAMA_DEBUG."""
    loggers = [logging.getLogger(name) for name in (None, "rkllama", "rkllama.server", "urllib3")]
    levels = [logger.level for logger in loggers]
    logging.getLogger().setLevel(logging.INFO)

    def run(server, *arguments):
        config_module = sys.modules["rkllama.config.config"]
        monkeypatch.setattr(config_module, "config", load())
        monkeypatch.setattr(server.rkllama.config, "is_debug_mode", config_module.is_debug_mode)
        monkeypatch.setattr(server.os, "getuid", lambda: 1000)
        monkeypatch.setattr("sys.argv", ["rkllama_server", *arguments])
        monkeypatch.setattr(server, "app", types.SimpleNamespace(run=lambda **kwargs: _join_cleanup()))
        server.main()

    yield run
    for logger, level in zip(loggers, levels):
        logger.setLevel(level)


def _calls(method):
    """(file, call) of each call of a method with this name under src/. Most modules with a logger need
    packages of the board, so they are read and not imported."""
    return [(path.name, node) for path in SRC.rglob("*.py") for node in ast.walk(ast.parse(path.read_text()))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == method]


@pytest.mark.parametrize("arguments, level", [(["--debug"], logging.DEBUG), ([], logging.INFO)], ids=["--debug", "no flag"])
def test_the_flag_sets_the_level_of_each_rkllama_logger_and_of_no_other(monkeypatch, tmp_path, start, arguments, level):
    start(_load_server(monkeypatch, tmp_path, FakeManager()), *arguments)
    names = {ast.unparse(call.args[0]).strip("'") for _, call in _calls("getLogger") if call.args} - {"rkllama", "urllib3"}
    own = [name.replace("__name__", "rkllama.api.some_module") for name in names]
    assert len(own) > 10 and all(name.startswith("rkllama.") for name in own)
    assert {logging.getLogger(name).getEffectiveLevel() for name in own} == {level}
    assert [logging.getLogger(name).getEffectiveLevel() for name in (None, "urllib3", "werkzeug")] == [logging.INFO] * 3


def test_only_the_server_sets_a_log_level():
    assert {file for file, _ in _calls("setLevel")} == {"server.py"}


def test_each_log_call_with_arguments_has_a_placeholder():
    bad = [(file, call.lineno) for method in ("debug", "info", "warning", "error", "exception")
           for file, call in _calls(method)
           if len(call.args) > 1 and "%" not in ast.unparse(call.args[0])]
    assert bad == []


def test_a_worker_that_starts_after_the_flag_logs_at_debug(monkeypatch, tmp_path, start):
    start(_load_server(monkeypatch, tmp_path, FakeManager()), "--debug")
    monkeypatch.undo()
    _install_fakes()
    worker = _load_worker_module()
    image_generator = types.ModuleType("rkllama.api.image_generator")
    image_generator.generate_image = lambda *args: logging.getLogger("rkllama.worker").getEffectiveLevel()
    monkeypatch.setitem(sys.modules, "rkllama.api.image_generator", image_generator)
    fork = multiprocessing.get_context("fork")
    parent, child = fork.Pipe()
    process = fork.Process(target=worker.run_image_generator, args=(("m", "a cat", "512x512", 1, 1, 7.5), child))
    process.start()
    try:
        assert parent.poll(10)
        assert parent.recv() == logging.DEBUG
    finally:
        process.kill()
        process.join()


@pytest.mark.parametrize("arguments, count", [(["--debug"], 1), ([], 0)], ids=["--debug", "no flag"])
def test_the_flag_shows_the_debug_lines_of_the_request_handlers(monkeypatch, tmp_path, start, caplog, arguments, count):
    start(_load_server(monkeypatch, tmp_path, FakeManager()), *arguments)
    server_utils = _server_utils(monkeypatch, [])
    monkeypatch.setattr(server_utils.EmbedEndpointHandler, "handle_complete", lambda *args: ("answer", 200))
    server_utils.EmbedEndpointHandler.handle_request("m", "text", {})
    assert [r.getMessage() for r in caplog.records].count("EmbedEndpointHandler: processing request for m") == count


def test_debug_mode_adds_no_route(monkeypatch, tmp_path):
    normal = _load_server(monkeypatch, tmp_path, FakeManager()).app.routes
    debug = _load_server(monkeypatch, tmp_path, FakeManager(), debug=True).app.routes
    assert debug.keys() == normal.keys() and "/api/debug" not in debug
