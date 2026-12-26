"""The memo of conftest.py."""
import importlib.util
import os

import conftest


def _load(path):
    spec = importlib.util.spec_from_file_location("compile_once_probe", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_source_is_compiled_once_and_an_edited_source_again(tmp_path, monkeypatch):
    monkeypatch.setattr("sys.dont_write_bytecode", True)
    path = tmp_path / "probe.py"
    path.write_text("VALUE = 1\n")
    stat = path.stat()
    misses = conftest._compile_once.cache_info().misses
    first, second = _load(path), _load(path)
    assert (first.VALUE, second.VALUE) == (1, 1) and first is not second
    assert conftest._compile_once.cache_info().misses == misses + 1

    path.write_text("VALUE = 2\n")
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))     # the size and the time stay the same
    assert _load(path).VALUE == 2
