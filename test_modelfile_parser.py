import json
import os

import pytest

from test_gguf_proxy_busy import FakeManager, FakeRequest, flask_answer, _load_server, _real_model_utils

NOT_DEFINED = "FROM or HUGGINGFACE_PATH not defined in Modelfile."


class LoadManager(FakeManager):
    def __init__(self):
        super().__init__()
        self.added = []

    def add_worker(self, model_name, model_path, model_dir, options=None, loaded_by=None):
        self.added.append((model_path, options))
        return True


@pytest.fixture
def manager():
    return LoadManager()


@pytest.fixture
def server(monkeypatch, tmp_path, manager):
    mod = _load_server(monkeypatch, tmp_path, manager)
    model_utils = _real_model_utils()
    for name in ("get_property_modelfile", "get_model_full_options", "modelfile_context_length",
                 "is_rkllm_model", "is_gguf_model"):
        monkeypatch.setattr(mod, name, getattr(model_utils, name))
    monkeypatch.setattr(mod.time, "sleep", lambda seconds: None)
    environ = dict(os.environ)
    yield mod
    os.environ.clear()
    os.environ.update(environ)


def _model(tmp_path, name, modelfile=None):
    model_dir = tmp_path / name
    model_dir.mkdir()
    (model_dir / f"{name}.rkllm").write_bytes(b"")
    if modelfile is not None:
        (model_dir / "Modelfile").write_text(modelfile)
    return model_dir


def _load(server, name, **kwargs):
    return server.load_model(name, loaded_by="test", **kwargs)[1]


# The text of a Modelfile and the value of its key K
FORMS = {
    "plain": ("K=v", "v"),
    "double-quoted": ('K="v"', "v"),
    "single-quoted": ("K='v'", "v"),
    "spaces": ('  K = "v"  ', "v"),
    "export": ("export K=v", "v"),
    "quoted-comment": ('K="v" # note', "v"),
    "quoted-comment-with-quotes": ('K="v" # "note"', "v"),
    "plain-comment": ("K=v # note", "v"),
    "plain-comment-after-spaces": ("K=v \t # note # more", "v"),
    "commented-out-line": ("K=v\n#K=x\n  # K=y", "v"),
    "open-quote-in-a-comment": ('#J="x\nK=v\nL=w"', "v"),
    "last-line-wins": ('K="x"\nK=v', "v"),
    "crlf": ('K="v"\r\nJ=1\r\n', "v"),
    "hash-in-quotes": ('K="v # w"', "v # w"),
    "hash-after-text": ("K=v#w", "v#w"),
    "hash-first": ("K=#v", "#v"),
    "equals-sign": ("K=v=w", "v=w"),
    "quote-in-plain": ('K=v "w"', 'v "w"'),
    "no-interpolation": ('J=1\nK="${J} $J"', "${J} $J"),
    "backslash-n": ('K="v\\nw"', "v\\nw"),
    "escaped-quote": ('K="v \\"w\\""', 'v "w"'),
    "escaped-backslash": ('K="v\\\\nw"', "v\\nw"),
    "escaped-single-quote": ("K='v\\'w'", "v'w"),
    "unescaped-quotes": ('K="v "w" x"', 'v "w" x'),
    "apostrophe": ("K='it's'", "it's"),
    "multi-line": ('K="v\nJ=1\n# w\nx"', "v\nJ=1\n# w\nx"),
    "multi-line-with-escaped-quote": ('K="v \\"w\\"\nx"', 'v "w"\nx'),
    "padded": ('K="  v  "', "v"),
    "unclosed-quote-before": ('J="x\nK="v"\nL="y"', "v"),
    "junk-before": ("PARAMETER x 1\nJ=\"x\" y\nK=v", "v"),
}


@pytest.mark.parametrize("text, value", FORMS.values(), ids=FORMS.keys())
def test_all_readers_give_the_same_value(server, monkeypatch, tmp_path, manager, text, value):
    models = str(tmp_path)
    for key in ("FROM", "HUGGINGFACE_PATH"):
        other = "HUGGINGFACE_PATH" if key == "FROM" else "FROM"
        name = f"m-{key.lower()}"
        modelfile = f"{other}={name}.rkllm\n{text.replace('K', key)}"
        _model(tmp_path, name)
        monkeypatch.setattr(server, "request", FakeRequest("/api/create", {"model": name, "modelfile": modelfile}))

        assert server.create_model()[1] == 200
        assert server.get_property_modelfile(name, key, models) == value
        assert server.get_model_full_options(name, models)[key.lower()] == value
        # No FROM value of FORMS names a file, so the error shows the value that the load read
        assert _load(server, name) == (f"No .rkllm file '{value}' in '{name}' directory." if key == "FROM" else None)


@pytest.mark.parametrize("key, other", [("FROM", "HUGGINGFACE_PATH"), ("HUGGINGFACE_PATH", "FROM")])
@pytest.mark.parametrize("text", ['K=""', 'K="" # note', "K=' '", "K=", 'K="x', 'K="x" y', "#K=x", "K", 'K=x\nK=""'])
def test_create_and_load_refuse_the_same_modelfile(server, monkeypatch, tmp_path, manager, text, key, other):
    modelfile = f"{other}=o/r\n{text.replace('K', key)}\n"
    monkeypatch.setattr(server, "request", FakeRequest("/api/create", {"model": "new", "modelfile": modelfile}))
    response, status = flask_answer(server, server.create_model)
    assert (status, json.loads(response.response)) == (
        400, {"error": "Invalid Modelfile: missing FROM or HUGGINGFACE_PATH"})
    assert not (tmp_path / "new").exists()

    _model(tmp_path, "m", modelfile)
    assert _load(server, "m") == NOT_DEFINED
    assert manager.added == []


@pytest.mark.parametrize("modelfile", ['FROM="b.rkllm"', 'HUGGINGFACE_PATH="o/b"', ""])
def test_a_load_does_not_use_the_values_of_the_model_before(server, tmp_path, manager, modelfile):
    _model(tmp_path, "a", 'FROM="a.rkllm"\nHUGGINGFACE_PATH="o/a"\n')
    _model(tmp_path, "b", modelfile)

    assert _load(server, "a") is None
    assert _load(server, "b") == NOT_DEFINED
    assert [path for path, _ in manager.added] == [str(tmp_path / "a" / "a.rkllm")]


def test_a_load_does_not_change_the_environment(server, tmp_path):
    _model(tmp_path, "a", 'FROM="a.rkllm"\nHUGGINGFACE_PATH="o/a"\nLD_PRELOAD=x.so\n')
    before = dict(os.environ)
    assert _load(server, "a") is None
    assert dict(os.environ) == before


@pytest.mark.parametrize("modelfile", ['FROM="b.rkllm"', 'HUGGINGFACE_PATH="o/b"'])
def test_a_load_does_not_read_the_environment(server, monkeypatch, tmp_path, modelfile):
    monkeypatch.setenv("FROM", "env.rkllm")
    monkeypatch.setenv("HUGGINGFACE_PATH", "o/env")
    _model(tmp_path, "b", modelfile)
    assert _load(server, "b") == NOT_DEFINED


def test_one_value_of_the_pair_without_a_modelfile_is_an_error(server, tmp_path):
    _model(tmp_path, "a")
    assert _load(server, "a", huggingface_path="o/a") == NOT_DEFINED


def test_a_load_reads_the_modelfile_that_it_writes(server, tmp_path, manager):
    _model(tmp_path, "a")
    assert _load(server, "a", From="a.rkllm", huggingface_path="o/a") is None
    path, options = manager.added[0]
    assert path == str(tmp_path / "a" / "a.rkllm")
    assert (options["from"], options["huggingface_path"]) == ("a.rkllm", "o/a")


def test_a_num_ctx_line_in_a_multi_line_system_does_not_set_the_context(server, tmp_path):
    _model(tmp_path, "a", 'NUM_CTX="1024"\nSYSTEM="Rules:\nNUM_CTX=128\nend"\n')
    assert server.modelfile_context_length("a", str(tmp_path)) == 1024


def test_an_empty_value_keeps_the_configured_default(server, tmp_path):
    _model(tmp_path, "a", 'TOP_K=""\n')
    _model(tmp_path, "b")
    options, defaults = (server.get_model_full_options(name, str(tmp_path)) for name in ("a", "b"))
    assert options == defaults


def test_get_property_without_a_modelfile_is_none(server, tmp_path):
    _model(tmp_path, "a")
    assert server.get_property_modelfile("a", "FROM", str(tmp_path)) is None


@pytest.mark.parametrize("line", ['HUGGINGFACE_PATH="o/r"', "HUGGINGFACE_PATH = o/r # note",
                                  '#HUGGINGFACE_PATH="o/x"\nHUGGINGFACE_PATH=\'o/r\''])
def test_show_reports_the_repository_that_a_load_uses(server, monkeypatch, tmp_path, line):
    _model(tmp_path, "a", f"FROM=a.rkllm\n{line}\n")
    monkeypatch.setattr(server, "extract_model_details", lambda model_file: {})
    monkeypatch.setattr(server, "get_huggingface_model_info", lambda repo: None)
    monkeypatch.setattr(server, "request", FakeRequest("/api/show", {"model": "a"}))
    response, status = server.show_model_info()
    assert status == 200
    assert json.loads(response.response)["details"]["parent_model"] == "o/r"
