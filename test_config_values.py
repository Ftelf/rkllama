import argparse
import json
import os
import sys
from pathlib import Path

import pytest

from test_nonstream_timeout import call
from test_stream_timeout import ScriptedManager, sm  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from rkllama.config.config import RKLLAMAConfig
from rkllama.config.config_schema import RKLLAMA_SCHEMA

SYSTEM, USER, PROJECT = "app/system/rkllama.ini", "home/.config/rkllama/rkllama.ini", "app/rkllama.ini"
WHOLE_NUMBERS = {"default_num_ctx", "default_max_new_tokens", "default_top_k", "default_mirostat",
                 "max_minutes_loaded_in_memory", "max_number_models_loaded_in_memory",
                 "max_seconds_waiting_worker_response", "max_days_prompt_cache", "max_image_pixels",
                 "prefill_drop_kill_min_tokens"}


@pytest.fixture
def load(monkeypatch, tmp_path):
    """Loads the configuration from ini files under tmp_path and from variables that the test sets."""
    real_load = RKLLAMAConfig._load_config_file
    monkeypatch.setattr(RKLLAMAConfig, "_determine_app_root", lambda self: tmp_path / "app")
    # So that no file in /etc of the host changes the result
    monkeypatch.setattr(RKLLAMAConfig, "_load_config_file",
                        lambda self, path: real_load(self, path) if tmp_path in path.parents else None)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "app").mkdir()
    for name in [name for name in os.environ if name.startswith("RKLLAMA_")]:
        monkeypatch.delenv(name)

    def write_and_load(files=None):
        for file, text in (files or {}).items():
            path = tmp_path / file
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        return RKLLAMAConfig()

    return write_and_load


def _args(**values):
    return argparse.Namespace(**values)


def _warnings(caplog):
    messages = [record.getMessage() for record in caplog.records if record.levelname == "WARNING"]
    caplog.clear()
    return messages


def test_each_source_wins_over_all_sources_before_it(load, monkeypatch):
    assert load().get("server", "port") == 8080
    for port, file in ((1001, SYSTEM), (1002, USER), (1003, PROJECT)):
        assert load({file: f"[server]\nport = {port}\n"}).get("server", "port") == port
    monkeypatch.setenv("RKLLAMA_SERVER_PORT", "1004")
    config = load()
    assert config.get("server", "port") == 1004
    config.load_args(_args(port="1005"))
    assert config.get("server", "port") == 1005


def test_a_percent_sign_is_read_and_saved_as_written(load):
    config = load({USER: "[paths]\nmodels=/m/100%x\nlogs=/l/%%\nllamacpp=/d/%(models)s\n"})
    expected = ["/m/100%x", "/l/%%", "/d/%(models)s"]
    assert [config.get_path(key) for key in ("models", "logs", "llamacpp")] == expected
    config.save_to_project_ini()
    config = load({USER: ""})
    assert [config.get_path(key) for key in ("models", "logs", "llamacpp")] == expected


def test_a_file_with_removed_keys_loads_and_makes_no_folder_for_them(load, tmp_path):
    folders = {key: tmp_path / "made" / key for key in ("models", "logs", "data", "src", "lib", "temp")}
    paths = "".join(f"{key}={folder}\n" for key, folder in folders.items())
    config = load({USER: f"[paths]\n{paths}[model]\ndefault=qwen\n"})
    assert config.validate()
    assert {key for key, folder in folders.items() if folder.exists()} == {"models", "logs"}


def test_an_invalid_value_keeps_the_value_of_the_source_before_it(load, monkeypatch, caplog):
    def warning(text, kept):
        return [f"Invalid value for server.port: '{text}' is not of type integer. Keeping {kept}"]

    config = load({USER: "[server]\nport = 9999\n", PROJECT: "[server]\nport = abc\n"})
    assert (config.get("server", "port"), _warnings(caplog)) == (9999, warning("abc", 9999))

    monkeypatch.setenv("RKLLAMA_SERVER_PORT", "80a")
    config = load({PROJECT: "[server]\nport = 9998\n"})
    assert (config.get("server", "port"), _warnings(caplog)) == (9998, warning("80a", 9998))

    config.set("server", "port", 9997)
    config.set("server", "port", "x")
    assert (config.get("server", "port"), _warnings(caplog)) == (9997, warning("x", 9997))

    config.set("server", "port", float("inf"))
    assert (config.get("server", "port"), len(_warnings(caplog))) == (9997, 1)

    config.load_args(_args(port="y"))
    assert (config.get("server", "port"), _warnings(caplog)) == (9997, warning("y", 9997))


def test_a_boolean_accepts_only_the_known_words(load, monkeypatch, caplog):
    config = load()
    for words, expected in ((("true", "Yes", "1", "on", "y"), True), (("false", "NO", "0", "off", "n"), False)):
        for word in words:
            config.set("server", "debug", not expected)
            config.set("server", "debug", word)
            assert config.get("server", "debug") is expected, word
    assert _warnings(caplog) == []

    for name in ("RKLLAMA_SERVER_DEBUG", "RKLLAMA_DEBUG"):
        with monkeypatch.context() as patch:
            patch.setenv(name, "enabled")
            config = load({USER: "[server]\ndebug = true\n"})
        assert config.get("server", "debug") is True
        assert _warnings(caplog) == ["Invalid value for server.debug: 'enabled' is not of type boolean. Keeping True"]


def test_each_number_and_boolean_of_the_model_section_rejects_a_wrong_text(load, monkeypatch, caplog):
    fields = {key: field.default for key, field in RKLLAMA_SCHEMA.get_section("model").fields.items()}
    assert WHOLE_NUMBERS < set(fields)
    for text, keys in (("5m", set(fields)), ("0.5", WHOLE_NUMBERS), ("7.0", WHOLE_NUMBERS)):
        for key in keys:
            monkeypatch.setenv(f"RKLLAMA_MODEL_{key.upper()}", text)
        config = load()
        warnings = _warnings(caplog)
        assert len(warnings) == len(keys)
        for key in keys:
            assert any(f"model.{key}: '{text}' " in line and line.endswith(f"Keeping {fields[key]!r}") for line in warnings), key
            monkeypatch.delenv(f"RKLLAMA_MODEL_{key.upper()}")
        assert config.validate()
        assert {key: config.get("model", key) for key in fields} == fields


def test_each_decimal_key_of_the_model_section_takes_a_decimal_number(load, monkeypatch, caplog):
    keys = set(RKLLAMA_SCHEMA.get_section("model").fields) - WHOLE_NUMBERS - {"default_enable_thinking"}
    for key in keys:
        monkeypatch.setenv(f"RKLLAMA_MODEL_{key.upper()}", "0.25")
    config = load()
    assert {config.get("model", key) for key in keys} == {0.25}
    assert _warnings(caplog) == []


def test_a_chat_works_with_a_wrong_worker_timeout(load, monkeypatch, sm):  # noqa: F811
    monkeypatch.setenv("RKLLAMA_MODEL_MAX_SECONDS_WAITING_WORKER_RESPONSE", "5m")
    monkeypatch.setattr(sm.rkllama.config, "get", load().get)
    response, status = call(sm, "chat", ScriptedManager(["Hel", "lo"], "finished"), False)
    assert (status, json.loads(response.get_data())["message"]["content"]) == (200, "Hello")


def test_the_llama_server_folder_stays_a_text(load, monkeypatch):
    assert load().get_path("llamacpp") is None
    for text in ("/opt/a,b", "1", "123"):
        config = load()
        config.load_args(_args(llamacpp=text))
        assert config.get_path("llamacpp") == str(Path.cwd() / text)
        monkeypatch.setenv("RKLLAMA_PATHS_LLAMACPP", text)
        config = load()
        assert (config.get("paths", "llamacpp"), config.get_path("llamacpp")) == (text, str(config.app_root / text))
        monkeypatch.delenv("RKLLAMA_PATHS_LLAMACPP")
