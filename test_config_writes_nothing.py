import os
import shutil
import site
import subprocess
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(SRC))

from rkllama.config.config import RKLLAMAConfig

# File permissions do not stop root, so an audit hook refuses each write
READ_ONLY = """
import os, sys
def refuse_write(event, args):
    if event in ("os.mkdir", "os.chmod") or event == "open" and args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT):
        raise PermissionError(f"read-only: {event} {args[0]}")
sys.addaudithook(refuse_write)
"""
USE_CONFIG = """
import argparse
import rkllama.config
rkllama.config.set("server", "port", 9191)
rkllama.config.load_args(argparse.Namespace(port=9292, debug=True, models="other", processor="rk3576", llamacpp="bin"))
rkllama.config.reload_config()
print(rkllama.config.config.app_root)
print(rkllama.config.get("server", "port"))
"""
RUN_CLIENT = """
import sys
sys.argv = ["rkllama_client"]
from rkllama.client.client import main
main()
"""


@pytest.fixture
def package(tmp_path):
    root = tmp_path / "site" / "rkllama"
    for name in ("config", "client"):
        (root / name).mkdir(parents=True)
        for file in (SRC / "rkllama" / name).glob("*.py"):
            shutil.copy(file, root / name)
    return root


def _files(root):
    return {str(path.relative_to(root)): path.read_bytes() if path.is_file() else None for path in root.rglob("*")}


def _run(package, code):
    home = package.parent.parent / "home"
    home.mkdir(exist_ok=True)
    env = {key: value for key, value in os.environ.items() if not key.startswith("RKLLAMA_")}
    # PYTHONUSERBASE, because the new HOME also moves the packages of `pip install --user`
    env.update(PYTHONPATH=str(package.parent), PYTHONDONTWRITEBYTECODE="1", HOME=str(home),
               PYTHONUSERBASE=site.getuserbase())
    result = subprocess.run([sys.executable, "-c", code], cwd=home, env=env, stdin=subprocess.DEVNULL,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert _files(home) == {}
    return result.stdout


@pytest.mark.parametrize("access", ["", READ_ONLY], ids=["writable", "read-only"])
def test_the_configuration_creates_no_file_and_no_folder(package, access):
    before = _files(package)
    assert _run(package, access + USE_CONFIG).splitlines() == [str(package / "config"), "9292"]
    assert _files(package) == before


def test_the_client_prints_its_help_in_a_read_only_package(package):
    before = _files(package)
    assert "Available commands:" in _run(package, READ_ONLY + RUN_CLIENT)
    assert _files(package) == before


def test_save_to_project_ini_needs_no_config_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(RKLLAMAConfig, "_determine_app_root", lambda self: tmp_path)
    for loader in ("_load_system_ini", "_load_user_ini", "_load_env_vars"):
        monkeypatch.setattr(RKLLAMAConfig, loader, lambda self: None)

    config = RKLLAMAConfig()
    config.set("server", "port", 9191)
    config.save_to_project_ini()
    assert list(_files(tmp_path)) == ["rkllama.ini"]
    assert RKLLAMAConfig().get("server", "port") == 9191

    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "rkllama.ini").write_text("[server]\nport = 9292\n")
    assert RKLLAMAConfig().get("server", "port") == 9292
