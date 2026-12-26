"""Keeps the compiled code of each source file for the whole run. Many tests load server.py and the like
by file path again and again, and with PYTHONDONTWRITEBYTECODE=1 Python compiles the file at each load."""
import functools
import importlib.machinery

_compile = importlib.machinery.SourceFileLoader.source_to_code


@functools.lru_cache(maxsize=None)
def _compile_once(data, path, *args, **options):
    return _compile(None, data, path, *args, **options)


def _source_to_code(self, data, path, *args, **options):
    # The key has the source text itself, so an edited file is compiled again
    if type(data) is bytes:
        return _compile_once(data, path, *args, **options)
    return _compile(self, data, path, *args, **options)


importlib.machinery.SourceFileLoader.source_to_code = _source_to_code
