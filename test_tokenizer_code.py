"""rkllama runs no Python code of a tokenizer. The off-device tests have no transformers, so the fakes
read invented tokenizers from folders, and a load that permits code raises CodeRan."""
import json
import logging
import os
import types

import pytest

from test_embed_over_context import CONTEXT, ContextManager, embed, words
from test_request_log import ScriptedManager
from test_tool_calls import _server_utils, answer_of

REPO = "org/tiny"
MODEL = "qwen-test"
TEMPLATE = "{{ messages }} of the model"
MESSAGES = [{"role": "user", "content": "q"}]
CODE = {"AutoTokenizer": ["tokenization_tiny.Tiny", None]}
OWN_CLASS = {"tokenizer_class": "Tiny", "auto_map": CODE, "chat_template": TEMPLATE}


class CodeRan(BaseException):
    """Not an Exception, so that no handler of rkllama hides it."""


class Tokenizer:
    bos_token_id = None

    def __init__(self, loader, folder, config):
        self.loader, self.folder, self.config = loader, folder, config
        self.chat_template = config.get("chat_template")

    def apply_chat_template(self, messages, **kwargs):
        return "prompt"

    def __call__(self, text, add_special_tokens):
        return {"input_ids": [1, 2]}

    def save_pretrained(self, path):
        # As transformers 4.57.6: auto_map stays, and the class is the one that loaded the tokenizer
        saved_class = {"tokenizer_class": "PreTrainedTokenizerFast"} if self.loader == "general" else {}
        write_files(path, tokenizer_config={**self.config, **saved_class}, tokenizer={})


class Manager(ScriptedManager):
    def tokenizer(self, model_name, load):
        return load()


def write_files(folder, **files):
    os.makedirs(folder, exist_ok=True)
    for name, content in files.items():
        with open(os.path.join(folder, f"{name}.json"), "w") as f:
            json.dump(content, f)


@pytest.fixture
def env(monkeypatch, tmp_path):
    hub, models = tmp_path / "hub", tmp_path / "models"
    sm = _server_utils(monkeypatch, [], patch_prepare_prompt=False)

    def folder_of(source):
        return source if os.path.isdir(source) else str(hub / source)

    def cached_file(source, name, _raise_exceptions_for_missing_entries=True):
        path = os.path.join(folder_of(source), name)
        if os.path.isfile(path):
            return path
        if _raise_exceptions_for_missing_entries:
            raise OSError(f"no {name} in {source}")
        return None

    def loader(name):
        def from_pretrained(source, trust_remote_code=None, **kwargs):
            if trust_remote_code is not False:
                raise CodeRan(f"{name}: trust_remote_code={trust_remote_code}")
            path = cached_file(source, "tokenizer_config.json", _raise_exceptions_for_missing_entries=False)
            config = json.loads(open(path).read()) if path else {}
            if name == "auto" and config.get("tokenizer_class") == "Tiny":
                raise ValueError("custom code")
            if name == "general":
                # An entry of the configuration wins over the file of the folder, and an argument over both
                files = {"tokenizer_file": cached_file(source, "tokenizer.json"), **config, **kwargs}
                if not os.path.isfile(files["tokenizer_file"] or ""):
                    raise ValueError("no tokenizer.json")
            return Tokenizer(name, source, config)
        return types.SimpleNamespace(from_pretrained=from_pretrained)

    monkeypatch.setattr(sm, "cached_file", cached_file)
    monkeypatch.setattr(sm, "AutoTokenizer", loader("auto"))
    monkeypatch.setattr(sm, "PreTrainedTokenizerFast", loader("general"))
    monkeypatch.setattr(sm.rkllama.config, "get_path", lambda key: str(models))
    (models / MODEL).mkdir(parents=True)
    (models / MODEL / "Modelfile").write_text(f'HUGGINGFACE_PATH="{REPO}"\ntrust_remote_code=true\nTRUST_REMOTE_CODE="True"\n')
    return types.SimpleNamespace(sm=sm, repo=hub / REPO, folder=models / MODEL / "tokenizer",
                                 load=lambda: sm.EndpointHandler.load_tokenizer(MODEL))


def warnings(caplog):
    return [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]


WITH_CODE = {
    "own class": dict(tokenizer_config=OWN_CLASS),
    "class of transformers": dict(tokenizer_config={"tokenizer_class": "LlamaTokenizer", "auto_map": CODE}),
    "old list form": dict(tokenizer_config={"tokenizer_class": "Tiny", "auto_map": CODE["AutoTokenizer"]}),
    "model configuration": dict(tokenizer_config={}, config={"auto_map": CODE}),
    "model configuration, class is null": dict(tokenizer_config={"tokenizer_class": None}, config={"auto_map": CODE}),
}


@pytest.mark.parametrize("files", WITH_CODE.values(), ids=WITH_CODE)
def test_a_repository_with_code_loads_its_tokenizer_json_as_data(env, caplog, files):
    config = {**files["tokenizer_config"], "chat_template": TEMPLATE}
    write_files(env.repo, tokenizer={}, **{**files, "tokenizer_config": config})
    tokenizer = env.load()
    assert (tokenizer.loader, tokenizer.folder, tokenizer.chat_template) == ("general", REPO, TEMPLATE)
    [warning] = warnings(caplog)
    assert REPO in warning


@pytest.mark.parametrize("form", WITH_CODE)
def test_the_folder_that_the_load_saved_loads_as_data(env, caplog, form):
    files = WITH_CODE[form]
    config = {**files["tokenizer_config"], "chat_template": TEMPLATE}
    write_files(env.repo, tokenizer={}, **{**files, "tokenizer_config": config})
    env.load()
    caplog.clear()
    tokenizer = env.load()
    assert (tokenizer.folder, tokenizer.chat_template) == (str(env.folder), TEMPLATE)
    if form.startswith("model configuration"):
        # The saved folder has no config.json, so nothing in it names the code
        assert tokenizer.loader == "auto" and warnings(caplog) == []
    else:
        [warning] = warnings(caplog)
        assert tokenizer.loader == "general" and str(env.folder) in warning


@pytest.mark.parametrize("entry", [None, "/gone/tokenizer.json"], ids=["null", "old path"])
def test_a_tokenizer_file_entry_of_the_configuration_does_not_count(env, entry):
    write_files(env.repo, tokenizer={}, tokenizer_config={**OWN_CLASS, "tokenizer_file": entry})
    assert env.load().loader == "general"


@pytest.mark.parametrize("name", ["tokenizer_config.json", "config.json"])
def test_the_error_of_a_broken_configuration_names_the_file(env, name):
    write_files(env.repo, tokenizer={})
    (env.repo / name).write_text("{")
    with pytest.raises(ValueError) as error:
        env.load()
    assert str(env.repo / name) in str(error.value)


def test_a_folder_with_the_code_of_the_model_loads_as_data(env, caplog):
    """An older rkllama saved the Python file too."""
    write_files(env.folder, tokenizer={}, tokenizer_config=OWN_CLASS)
    (env.folder / "tokenization_tiny.py").write_text("raise SystemExit")
    tokenizer = env.load()
    assert (tokenizer.loader, tokenizer.folder, tokenizer.chat_template) == ("general", str(env.folder), TEMPLATE)
    [warning] = warnings(caplog)
    assert str(env.folder) in warning


WITHOUT_CODE = {
    "class of transformers": dict(tokenizer_config={"tokenizer_class": "LlamaTokenizer"}),
    "code of another part": dict(tokenizer_config={"tokenizer_class": "LlamaTokenizer", "auto_map": {"AutoProcessor": "p.P"}}),
    "class named, code only in the model configuration": dict(tokenizer_config={"tokenizer_class": "LlamaTokenizer"},
                                                              config={"auto_map": CODE}),
    "code of the model": dict(tokenizer_config={}, config={"auto_map": {"AutoModel": "m.M"}}),
    "no configuration": {},
}


@pytest.mark.parametrize("files", WITHOUT_CODE.values(), ids=WITHOUT_CODE)
def test_a_tokenizer_without_code_loads_with_its_own_class(env, caplog, files):
    """The real AutoTokenizer can refuse the last two forms. The test shows only which class gets the call."""
    write_files(env.repo, **files)
    first, second = env.load(), env.load()
    assert (first.loader, first.folder) == ("auto", REPO)
    assert (second.loader, second.folder) == ("auto", str(env.folder))
    assert warnings(caplog) == []


def ask(env, endpoint, openai=False, stream=False):
    sm = env.sm
    sm.variables.worker_manager_rkllm = Manager(["a"], "finished")
    options = {"trust_remote_code": True}
    if endpoint == "chat":
        response, status = answer_of(sm, lambda: sm.ChatEndpointHandler.handle_request(
            MODEL, MESSAGES, stream=stream, options=options), openai)
    else:
        response, status = answer_of(sm, lambda: sm.GenerateEndpointHandler.handle_request(
            MODEL, "q", stream=stream, options=options, raw=endpoint == "raw"), openai)
    return status, json.loads(response.get_data())


@pytest.mark.parametrize("stream", [False, True], ids=["complete", "stream"])
@pytest.mark.parametrize("openai", [False, True], ids=["ollama", "openai"])
@pytest.mark.parametrize("endpoint", ["chat", "generate", "raw"])
def test_code_without_a_tokenizer_json_fails_each_request(env, caplog, endpoint, openai, stream):
    write_files(env.repo, tokenizer_config=OWN_CLASS)
    for _ in range(2):
        caplog.clear()
        status, body = ask(env, endpoint, openai, stream)
        assert status == 500
        message = body["error"]["message"] if openai else body["error"]
        for part in (f"'{MODEL}' needs its own Python code", "which rkllama does not run",
                     "tokenizer.json is missing or could not be downloaded", "into the tokenizer/ folder"):
            assert part in message
        if openai:
            assert body == {"error": {"message": message, "type": "api_error", "param": None, "code": None}}
        [warning] = warnings(caplog)
        assert REPO in warning and "tokenizer.json is missing or could not be downloaded" in warning
        assert not env.folder.exists()


def test_a_saved_folder_without_a_tokenizer_json_fails_and_stays_as_it_is(env, caplog):
    """An older rkllama saved no tokenizer.json for a class without a fast version."""
    write_files(env.repo, tokenizer={}, tokenizer_config=OWN_CLASS)
    write_files(env.folder, tokenizer_config=OWN_CLASS)
    (env.folder / "tokenization_tiny.py").write_text("raise SystemExit")
    before = {path.name: path.read_text() for path in env.folder.iterdir()}
    status, body = ask(env, "chat")
    assert status == 500 and "needs its own Python code" in body["error"]
    [warning] = warnings(caplog)
    assert str(env.folder) in warning
    assert {path.name: path.read_text() for path in env.folder.iterdir()} == before


def test_a_tokenizer_json_in_the_folder_solves_the_error(env):
    write_files(env.repo, tokenizer_config=OWN_CLASS)
    assert ask(env, "chat")[0] == 500
    write_files(env.folder, tokenizer={}, tokenizer_config=OWN_CLASS)
    assert ask(env, "chat")[0] == 200


@pytest.mark.parametrize("saved", [False, True], ids=["repository", "saved folder"])
def test_a_client_cannot_permit_the_code(env, saved):
    """The Modelfile and the options of the request ask for it."""
    write_files(env.folder if saved else env.repo, tokenizer={}, tokenizer_config=OWN_CLASS)
    assert ask(env, "chat")[0] == 200


def test_an_embed_request_without_a_tokenizer_json_is_sent_without_a_length_check(env, caplog):
    write_files(env.repo, tokenizer_config=OWN_CLASS)
    manager = ContextManager(1)
    manager.tokenizer = lambda model_name, load: load()
    text = words(CONTEXT)
    _, status, body = embed(env.sm, manager, text)
    assert status == 200, body
    assert manager.sent == [text]
    assert any(REPO in warning for warning in warnings(caplog))
    assert not [record for record in caplog.records if record.levelno > logging.WARNING]
