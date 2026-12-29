import sys
import types

import pytest

from test_config_values import PROJECT, SYSTEM, USER, _args, load  # noqa: F401 (fixture)
from test_gguf_proxy_busy import FakeManager, _load_server
from test_model_files_without_folder import _join_cleanup


@pytest.fixture
def work(monkeypatch, tmp_path):
    """The working directory."""
    folder = tmp_path / "work"
    folder.mkdir()
    monkeypatch.chdir(folder)
    monkeypatch.setenv("MODELS_TEST_DIR", str(tmp_path / "from_variable"))
    return folder


@pytest.mark.parametrize("key", ["models", "llamacpp"])
def test_a_relative_path_of_the_command_line_starts_in_the_working_directory(load, monkeypatch, tmp_path, work, key):  # noqa: F811
    config = load()
    for text, expected in (("mine", work / "mine"),
                           ("./mine", work / "mine"),
                           (".", work),
                           ("~/mine", tmp_path / "home" / "mine"),
                           ("$MODELS_TEST_DIR/mine", tmp_path / "from_variable" / "mine"),
                           ("/m/$MODELS_TEST_DIR", "/m/$MODELS_TEST_DIR")):
        config.load_args(_args(**{key: text}))
        assert config.get_path(key) == str(expected), text

    # ".." after a symbolic link leads to the parent of the target of the link
    (tmp_path / "target" / "inner").mkdir(parents=True)
    (tmp_path / "target" / "mine").mkdir()
    (work / "link").symlink_to(tmp_path / "target" / "inner")
    config.load_args(_args(**{key: "link/../mine"}))
    path = config.get_path(key)
    monkeypatch.chdir(tmp_path)
    assert config.get_path(key) == path
    assert path == f"{work}/link/../mine"
    assert (tmp_path / "target" / "mine").samefile(path)


def test_a_relative_path_of_any_other_source_starts_in_app_root(load, monkeypatch, tmp_path, work):  # noqa: F811
    app = tmp_path / "app"
    config = load()
    assert [config.get_path(key) for key in ("models", "logs", "llamacpp")] == [str(app / "models"), str(app / "logs"), None]

    for file in (SYSTEM, USER, PROJECT):
        name = file.replace("/", "_")
        config = load({file: f"[paths]\nmodels = {name}\nllamacpp = ./{name}\n"})
        assert [config.get_path(key) for key in ("models", "llamacpp")] == [str(app / name)] * 2

    monkeypatch.setenv("RKLLAMA_PATHS_MODELS", "env")
    monkeypatch.setenv("RKLLAMA_PATHS_LLAMACPP", "./env")
    config = load()
    # An empty argument keeps the value of the source before it
    config.load_args(_args(models="", llamacpp=""))
    assert [config.get_path(key) for key in ("models", "llamacpp")] == [str(app / "env")] * 2


def test_the_start_logs_the_full_path_of_the_models_folder(load, monkeypatch, tmp_path, work, caplog):  # noqa: F811
    server = _load_server(monkeypatch, tmp_path, FakeManager())
    config_module = sys.modules["rkllama.config.config"]
    # _load_server replaced these two functions
    monkeypatch.setattr(server.rkllama.config, "get_path", config_module.get_path)
    monkeypatch.setattr(server.rkllama.config, "is_debug_mode", config_module.is_debug_mode)
    monkeypatch.setattr(server.os, "getuid", lambda: 1000)
    caplog.set_level("INFO")

    def start(*arguments):
        """The lines about the models folder that main() logs before app.run."""
        lines = []
        caplog.clear()
        monkeypatch.setattr(config_module, "config", load())
        monkeypatch.setattr("sys.argv", ["rkllama_server", *arguments])
        monkeypatch.setattr(server, "app", types.SimpleNamespace(run=lambda **kwargs: (_join_cleanup(), lines.extend(
            (record.levelname, record.getMessage()) for record in caplog.records
            if record.getMessage().startswith("Models folder")))))
        server.main()
        return lines

    assert start("--models", "mine") == [("INFO", f"Models folder: {work / 'mine'}")]
    assert (work / "mine").is_dir()
    assert start() == [("INFO", f"Models folder: {tmp_path / 'app' / 'models'}")]
