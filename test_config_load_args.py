"""
Off-device test for issue #218: RKLLAMAConfig.load_args maps the server's five
command-line flags (--port, --debug, --processor, --models, --llamacpp) to their
config keys, and nothing else. The --config branch and the --<section>_<key>
loop were removed: the server's argparse never defined such arguments, and keys
are set through RKLLAMA_<SECTION>_<KEY> environment variables.

Each test builds its own RKLLAMAConfig, not the module singleton. The fixture
stops it from rewriting the generated config.env with the test values and from
reading the ini files and RKLLAMA_* variables of the host, so that the result
depends only on the code.
"""
import argparse
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from rkllama.config.config import RKLLAMAConfig


@pytest.fixture
def cfg(monkeypatch):
    monkeypatch.setattr(RKLLAMAConfig, "_generate_shell_config", lambda self: None)
    for loader in ("_load_system_ini", "_load_user_ini", "_load_project_ini", "_load_env_vars"):
        monkeypatch.setattr(RKLLAMAConfig, loader, lambda self: None)
    return RKLLAMAConfig()


def test_each_server_flag_sets_its_key(cfg, tmp_path):
    expected = {
        ("server", "port"): 9999,
        ("server", "debug"): True,
        ("platform", "processor"): "rk3576",
        ("paths", "models"): str(tmp_path / "models"),
        ("paths", "llamacpp"): str(tmp_path / "llama-bin"),
    }
    cfg.set("server", "debug", False)  # the flag can only switch debug on
    for (section, key), value in expected.items():
        assert cfg.get(section, key) != value, f"{section}.{key} already holds the test value; the check below proves nothing"

    cfg.load_args(argparse.Namespace(port="9999", debug=True, processor="rk3576",
                                     models=str(tmp_path / "models"), llamacpp=str(tmp_path / "llama-bin")))

    actual = {(section, key): cfg.get(section, key) for section, key in expected}
    assert actual == expected


def test_config_file_and_section_key_arguments_have_no_effect(cfg, tmp_path):
    ini = tmp_path / "custom.ini"
    ini.write_text("[server]\nhost = 10.9.8.7\n")
    probe = RKLLAMAConfig()
    probe._load_config_file(ini)
    assert probe.get("server", "host") == "10.9.8.7", "positive control: the ini file does not set server.host"

    host, port = cfg.get("server", "host"), cfg.get("server", "port")
    assert host != "10.9.8.7" and port != 1234

    cfg.load_args(argparse.Namespace(port=None, debug=False, processor=None, models=None, llamacpp=None,
                                     config=str(ini), server_port="1234"))

    assert cfg.get("server", "host") == host, "load_args still loads a --config file"
    assert cfg.get("server", "port") == port, "load_args still maps a --<section>_<key> argument"
