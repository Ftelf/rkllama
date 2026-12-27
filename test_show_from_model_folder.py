"""/api/show describes a model from the files in its folder. The expected `capabilities` follow Ollama
(server/images.go, chatTemplateHasToolSupport)."""
import json

import pytest

from test_gguf_proxy_busy import FakeManager, FakeRequest, _load_server, _real_model_utils

PLAIN_TEMPLATE = "{% for m in messages %}{{ m.content }}{% endfor %}"
TOOLS_TEMPLATE = PLAIN_TEMPLATE + "{% if tools %}{{ tools }}{% endif %}"
TOOL_CALL_TEMPLATE = PLAIN_TEMPLATE + "<tool_call>"


@pytest.fixture
def server(monkeypatch, tmp_path):
    mod = _load_server(monkeypatch, tmp_path, FakeManager())
    utils = _real_model_utils()
    monkeypatch.setattr(mod, "extract_model_details", utils.extract_model_details)
    monkeypatch.setattr(mod, "modelfile_context_length", lambda model_name, models_dir: 2048)
    return mod


def _show(server, monkeypatch, tmp_path, files, name="m"):
    for file, text in files.items():
        path = tmp_path / name / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    monkeypatch.setattr(server, "request", FakeRequest("/api/show", {"model": name}))
    response, status = server.show_model_info()
    assert status == 200
    return json.loads(response.response)


def _jinja(template):
    return {"tokenizer/chat_template.jinja": template}


def _named(**templates):
    named = [{"name": name, "template": template} for name, template in templates.items()]
    return {"tokenizer/tokenizer_config.json": json.dumps({"chat_template": named})}


@pytest.mark.parametrize("name", ["plain-model", "Qwen2.5-3B"])
@pytest.mark.parametrize("tokenizer, expected", [
    (_jinja(TOOLS_TEMPLATE), ["completion", "tools"]),
    (_jinja(TOOL_CALL_TEMPLATE), ["completion", "tools"]),
    (_jinja(PLAIN_TEMPLATE), ["completion"]),
    (_named(default=TOOLS_TEMPLATE), ["completion", "tools"]),
    (_named(default=PLAIN_TEMPLATE, tool_use=TOOLS_TEMPLATE), ["completion"]),
    ({}, ["completion"])],
    ids=["tools", "only-tool_call", "no-tools", "named-default", "named-tool_use", "no-template"])
def test_tools_of_an_rkllm_model_come_from_its_default_template(server, monkeypatch, tmp_path, name, tokenizer,
                                                                expected):
    answer = _show(server, monkeypatch, tmp_path, {"a.rkllm": "", **tokenizer}, name)
    assert answer["capabilities"] == expected


@pytest.mark.parametrize("name, expected", [
    ("Qwen2.5-3B", ["completion", "tools"]), ("Phi-3", ["completion", "tools"]), ("Llama-3-8B", ["completion", "tools"]),
    ("Mistral-7B", ["completion", "tools"]), ("gemma-3-1b", ["completion"]), ("plain-model", ["completion"])])
def test_tools_of_a_gguf_model_come_from_its_name(server, monkeypatch, tmp_path, name, expected):
    answer = _show(server, monkeypatch, tmp_path, {"a.gguf": "", "e.rknn": "", **_jinja(TOOLS_TEMPLATE)}, name)
    assert answer["capabilities"] == expected


@pytest.mark.parametrize("files, listed", [({"e.rknn": ""}, True), ({"sub/e.rknn": ""}, False), ({}, False)],
                         ids=["encoder", "in-a-subfolder", "no-encoder"])
def test_vision_is_listed_for_an_rkllm_model_with_an_encoder(server, monkeypatch, tmp_path, files, listed):
    answer = _show(server, monkeypatch, tmp_path, {"a.rkllm": "", **files})
    assert ("vision" in answer["capabilities"]) is listed


def test_a_link_without_a_target_is_no_encoder(server, monkeypatch, tmp_path):
    (tmp_path / "m").mkdir()
    (tmp_path / "m" / "e.rknn").symlink_to("missing.rknn")
    assert _show(server, monkeypatch, tmp_path, {"a.rkllm": ""})["capabilities"] == ["completion"]
