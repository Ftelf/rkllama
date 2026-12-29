import logging
import multiprocessing
import os
import shutil
import types

import pytest

from test_embed_over_context import CONTEXT, ContextManager, embed, words
from test_tokenizer_code import MODEL, REPO, Tokenizer, ask, env, warnings, write_files
from test_worker_signals import _wait_until_single_threaded

FORK = multiprocessing.get_context("fork")
CONFIG = {"tokenizer_class": "LlamaTokenizer"}


def names(env):
    return sorted(os.listdir(env.folder.parent))


def test_a_killed_save_leaves_no_tokenizer_folder(env, monkeypatch):
    write_files(env.repo, tokenizer={}, tokenizer_config=CONFIG)

    def killed_save(self, path):
        write_files(path, tokenizer_config=self.config)
        os._exit(9)

    with monkeypatch.context() as m:
        m.setattr(Tokenizer, "save_pretrained", killed_save)
        _wait_until_single_threaded()
        server = FORK.Process(target=env.load)
        server.start()
        server.join(10)
        server.kill()
        server.join(10)
    assert server.exitcode == 9
    assert not env.folder.exists()

    assert env.load().folder == REPO
    assert sorted(os.listdir(env.folder)) == ["tokenizer.json", "tokenizer_config.json"]
    new_folder = env.repo.parent / "new"
    new_folder.mkdir()
    assert env.folder.stat().st_mode == new_folder.stat().st_mode

    shutil.rmtree(env.repo)
    assert env.load().folder == str(env.folder)


def test_a_failed_save_still_gives_the_tokenizer(env, monkeypatch, caplog):
    write_files(env.repo, tokenizer={}, tokenizer_config=CONFIG)

    def disk_full(self, path):
        write_files(path, tokenizer_config=self.config)
        raise Exception("No space left on device")

    monkeypatch.setattr(Tokenizer, "save_pretrained", disk_full)
    assert env.load().folder == REPO
    assert names(env) == ["Modelfile"]
    [warning] = warnings(caplog)
    assert MODEL in warning and "No space left on device" in warning


def test_the_folder_of_the_first_complete_save_stays(env, monkeypatch, caplog):
    """WorkerManager.tokenizer runs parallel loads of a model that has no worker."""
    write_files(env.repo, tokenizer={}, tokenizer_config=CONFIG)
    save = Tokenizer.save_pretrained
    parents = []

    def overtaken_save(self, path):
        parents.append(os.path.dirname(os.path.dirname(path)))
        save(self, path)
        monkeypatch.setattr(Tokenizer, "save_pretrained", save)
        assert env.load().folder == REPO
        (env.folder / "marker").touch()

    monkeypatch.setattr(Tokenizer, "save_pretrained", overtaken_save)
    assert env.load().folder == REPO
    # A rename from another file system fails
    assert parents == [str(env.folder.parent)]
    assert sorted(os.listdir(env.folder)) == ["marker", "tokenizer.json", "tokenizer_config.json"]
    assert names(env) == ["Modelfile", "tokenizer"]
    assert len(warnings(caplog)) == 1


def test_a_download_for_a_replaced_modelfile_is_not_saved(env, monkeypatch, caplog):
    write_files(env.repo, tokenizer={}, tokenizer_config=CONFIG)
    save = Tokenizer.save_pretrained
    modelfile = env.folder.parent / "Modelfile"

    def pull_during_save(self, path):
        save(self, path)
        modelfile.write_text(modelfile.read_text().replace(REPO, "other/repository"))

    monkeypatch.setattr(Tokenizer, "save_pretrained", pull_during_save)
    caplog.set_level(logging.INFO)
    assert env.load().folder == REPO
    assert names(env) == ["Modelfile"]
    assert f"the tokenizer of {REPO} is not saved" in caplog.text


@pytest.fixture
def broken(env, monkeypatch):
    def from_pretrained(source, trust_remote_code=None):
        raise OSError("Can't load tokenizer for '/srv/models/m/tokenizer'")
    monkeypatch.setattr(env.sm, "AutoTokenizer", types.SimpleNamespace(from_pretrained=from_pretrained))
    return env


@pytest.mark.parametrize("endpoint, openai", [("chat", False), ("chat", True), ("raw", False)])
def test_a_tokenizer_that_does_not_load_names_what_to_check(broken, caplog, endpoint, openai):
    status, body = ask(broken, endpoint, openai)
    message = (f"Failed to load the tokenizer of model '{MODEL}'. Check its tokenizer/ folder and HUGGINGFACE_PATH in "
               f"its Modelfile; details are in the rkllama server log")
    assert status == 500
    assert body == {"error": {"message": message, "type": "api_error", "param": None, "code": None}
                    if openai else message}
    assert "OSError: Can't load tokenizer for '/srv/models/m/tokenizer'" in caplog.text


def test_an_embed_request_works_without_a_tokenizer(broken, caplog):
    manager = ContextManager(1)
    manager.tokenizer = lambda model_name, load: load()
    text = words(CONTEXT)
    _, status, body = embed(broken.sm, manager, text)
    assert status == 200, body
    assert manager.sent == [text]
    assert "OSError: Can't load tokenizer" in caplog.text
    assert not any("details are in the rkllama server log" in warning for warning in warnings(caplog))
    assert not [record for record in caplog.records if record.levelno > logging.WARNING]
