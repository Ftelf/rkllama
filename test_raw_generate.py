"""
Off-device tests for `raw` on /api/generate: the model gets the prompt as the client wrote it.

As Ollama v0.40.21 (server/routes.go, GenerateHandler; docs/api.md, "Request (Raw Mode)").

The fake tokenizer records its input.
"""
import json

import pytest

from test_api_errors import _model_route_spied, assert_api_error
from test_empty_prompt import LOADED, UNLOADED, _client
from test_modelfile_system_default import DEFAULT, MODEL, _handler_kwargs, _modelfile, server  # noqa: F401
from test_request_log import ScriptedManager, answer_of, drain, sm  # noqa: F401

BOS = 1
STREAM = pytest.mark.parametrize("stream", [False, True], ids=["complete", "stream"])


# --- the route ------------------------------------------------------------------------------

@pytest.mark.parametrize("raw, sent, system", [
    ({"raw": True}, True, ""), ({"raw": False}, False, DEFAULT), ({"raw": None}, False, DEFAULT), ({}, False, DEFAULT),
], ids=["true", "false", "null", "missing"])
def test_only_a_raw_request_gets_no_default_system_prompt(server, monkeypatch, tmp_path, raw, sent, system):
    _modelfile(server, tmp_path, "default")
    handler = _handler_kwargs(server, monkeypatch, "/api/generate", {"prompt": "P", **raw})
    assert (handler["raw"], handler["system"], handler["prompt"]) == (sent, system, "P")


@pytest.mark.parametrize("raw", [True, "yes"])
def test_v1_completions_ignores_raw(server, monkeypatch, tmp_path, raw):
    _modelfile(server, tmp_path, "default")
    handler = _handler_kwargs(server, monkeypatch, "/v1/completions", {"prompt": "P", "raw": raw})
    assert (handler["raw"], handler["system"]) == (False, DEFAULT)


def _refused(server, monkeypatch, body):
    calls = _model_route_spied(server, monkeypatch, "generate_ollama", "GenerateEndpointHandler", "/api/generate",
                               {"model": MODEL, "prompt": "P", **body})
    with pytest.raises(server.ApiError) as info:
        server.generate_ollama()
    assert calls["handler"] == []       # the handler is what loads the model
    return info.value


@pytest.mark.parametrize("raw", ["true", "", 1, 0, [], {}])
def test_a_raw_that_is_no_boolean_is_400(server, monkeypatch, raw):
    assert_api_error(_refused(server, monkeypatch, {"raw": raw}), 400, "raw must be a boolean", "invalid_request_error", "raw")


@pytest.mark.parametrize("field", [{"system": "S"}, {"template": "T"}, {"context": [1]}], ids=["system", "template", "context"])
def test_raw_with_a_field_that_formats_the_prompt_is_400(server, monkeypatch, field):
    assert_api_error(_refused(server, monkeypatch, {"raw": True, **field}), 400,
                     "raw mode does not support template, system, or context", "invalid_request_error", "raw")


@pytest.mark.parametrize("body", [
    {"raw": True, "system": "", "template": "", "context": []}, {"raw": True, "system": None, "template": None, "context": None},
    {"raw": False, "system": "S", "template": "T", "context": [1]},
], ids=["raw-empty", "raw-null", "not-raw"])
def test_raw_accepts_empty_fields_and_a_normal_request_accepts_all(server, monkeypatch, body):
    assert _handler_kwargs(server, monkeypatch, "/api/generate", {"prompt": "P", **body})["raw"] is body["raw"]


def test_the_route_passes_a_raw_request_on_unchanged(server, monkeypatch, tmp_path):
    _modelfile(server, tmp_path, "default")
    body = {"prompt": " <|user|>\nQ\n", "images": ["x"], "format": "json", "think": True}
    handler = _handler_kwargs(server, monkeypatch, "/api/generate", {"raw": True, **body})
    assert (handler["prompt"], handler["images"], handler["format_spec"], handler["enable_thinking"]) == tuple(body.values())


@pytest.mark.parametrize("body", [{"raw": "yes"}, {"raw": True, "system": "S"}], ids=["no-boolean", "with-system"])
def test_a_gguf_request_is_not_refused_for_raw(server, monkeypatch, body):
    calls = _model_route_spied(server, monkeypatch, "generate_ollama", "GenerateEndpointHandler", "/api/generate",
                               {"model": MODEL, "prompt": "P", **body})
    monkeypatch.setattr(server, "is_gguf_model", lambda name: True)
    server.generate_ollama()
    assert (len(calls["gguf_proxy"]), calls["handler"]) == (1, [])


@pytest.mark.parametrize("body, status, events", [
    ({"raw": True}, 200, LOADED),
    ({"raw": True, "system": "S"}, 400, []),
    ({"raw": True, "system": "S", "keep_alive": 0}, 200, UNLOADED),
    ({"raw": "yes", "keep_alive": 0}, 400, []),
], ids=["loads", "refused", "unload-before-the-field-check", "type-check-before-the-unload"])
def test_a_raw_request_without_a_prompt(monkeypatch, tmp_path, body, status, events):
    ask = _client(monkeypatch, tmp_path)
    assert (ask("/api/generate", body)[0], ask.manager.events) == (status, events)


# --- the handler ----------------------------------------------------------------------------

class Tokenizer:
    """One token for each character, and the text "<s>" is the BOS token, as in TinyLlama."""

    def __init__(self, bos_token_id=BOS, adds_bos=True):
        self.bos_token_id = bos_token_id
        self.adds_bos = adds_bos
        self.texts = []

    def __call__(self, text, add_special_tokens=True):
        self.texts.append(text)
        tokens = [BOS] if add_special_tokens and self.adds_bos else []
        return {"input_ids": tokens + [ord(c) for c in text.replace("<s>", chr(BOS))]}


class Manager(ScriptedManager):
    prompts = None

    def inference(self, model_name, prompt, *args, **kwargs):
        self.prompts = [prompt]
        return super().inference(model_name, prompt, *args, **kwargs)

    def multimodal(self, model_name, prompt, images, prompt_cache_file, options, request_id=None):
        return self.inference(model_name, prompt, prompt_cache_file, options, request_id)


def _generate(sm, monkeypatch, prompt, stream=False, tokenizer=None, tokens=("a", "b"), raw=True, **kwargs):
    """(prompt that the worker got, all answer chunks); a non-stream answer is one chunk."""
    tokenizer = tokenizer or Tokenizer()
    monkeypatch.setattr(sm.EndpointHandler, "get_tokenizer", staticmethod(lambda model_name: tokenizer))
    manager = Manager(list(tokens), "finished", context_length=kwargs.pop("context_length", None))
    sm.variables.worker_manager_rkllm = manager
    result = drain(answer_of(sm, lambda: sm.GenerateEndpointHandler.handle_request(
        "m", prompt, stream=stream, raw=raw, **kwargs)), stream)
    chunks = [json.loads(line) for line in "".join(result).splitlines()] if stream else [json.loads(result[0].get_data())]
    return manager.prompts[0], chunks


@STREAM
@pytest.mark.parametrize("format_spec", [None, "json", {"type": "object", "properties": {}}], ids=["text", "json", "schema"])
def test_the_model_gets_the_exact_prompt(sm, monkeypatch, stream, format_spec):
    tokenizer = Tokenizer()
    sent, _ = _generate(sm, monkeypatch, " <|user|>\nQ \n", stream, tokenizer, format_spec=format_spec)
    assert tokenizer.texts == [" <|user|>\nQ \n"]
    assert sent == [BOS] + [ord(c) for c in " <|user|>\nQ \n"]


Q = ord("Q")


@pytest.mark.parametrize("prompt, bos_token_id, adds_bos, expected", [
    ("Q", BOS, True, [BOS, Q]), ("<s>Q", BOS, True, [BOS, Q]), ("<s><s>Q", BOS, True, [BOS, Q]), ("Q", BOS, False, [Q]),
    ("<s>Q", BOS, False, [BOS, Q]), ("Q", None, False, [Q]), ("Q<s><s>Q", BOS, True, [BOS, Q, BOS, BOS, Q]),
], ids=["added", "client-wrote-it", "client-wrote-two", "tokenizer-adds-none", "only-the-client", "no-bos-token",
        "later-ones-stay"])
def test_the_prompt_starts_with_at_most_one_bos_token(sm, monkeypatch, prompt, bos_token_id, adds_bos, expected):
    sent, _ = _generate(sm, monkeypatch, prompt, tokenizer=Tokenizer(bos_token_id, adds_bos))
    assert sent == expected


@pytest.mark.parametrize("raw", [True, False])
def test_only_a_raw_answer_has_no_context(sm, monkeypatch, raw):
    _, [answer] = _generate(sm, monkeypatch, "Q", raw=raw)
    assert ("context" in answer) is not raw
    assert answer["response"] == "ab" and answer["done"] is True


def test_a_raw_stream_has_no_context(sm, monkeypatch):
    _, chunks = _generate(sm, monkeypatch, "Q", stream=True)
    assert "".join(chunk["response"] for chunk in chunks) == "ab"
    assert all("context" not in chunk for chunk in chunks)


def test_a_raw_prompt_with_images_reaches_the_worker_as_text(sm, monkeypatch):
    sent, [answer] = _generate(sm, monkeypatch, "<image>Q", images=["x"], format_spec="json")
    assert sent == "<image>Q" and "context" not in answer


@STREAM
def test_the_thinking_of_a_raw_prompt_that_opens_it_is_split(sm, monkeypatch, stream):
    """Ollama starts its think-tag parser inside the thinking when the prompt ends with the tag."""
    _, chunks = _generate(sm, monkeypatch, "Q<think>\n", stream, tokens=["plan", "</think>", "answer"], enable_thinking=True)
    assert "".join(chunk.get("thinking", "") for chunk in chunks) == "plan"
    assert "".join(chunk["response"] for chunk in chunks) == "answer"


def test_a_raw_prompt_longer_than_the_context_is_400(sm, monkeypatch):
    monkeypatch.setattr(sm.EndpointHandler, "get_tokenizer", staticmethod(lambda model_name: Tokenizer()))
    sm.variables.worker_manager_rkllm = manager = Manager([], "finished", context_length=20)
    with pytest.raises(sm.ApiError, match="51 tokens") as info:
        sm.GenerateEndpointHandler.handle_request("m", "Q" * 50, stream=False, raw=True)
    assert info.value.status == 400 and manager.prompts is None
