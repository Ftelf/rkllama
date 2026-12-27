"""/api/show describes a model from the files in its folder. The expected values follow Ollama
(server/images.go, chatTemplateHasToolSupport; server/routes.go, getModelInfo and selectedModelTemplate;
api/types.go, ShowResponse)."""
import json

import pytest
import requests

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


def test_an_rkllm_model_can_have_all_capabilities(server, monkeypatch, tmp_path):
    template = TOOLS_TEMPLATE + "{% if enable_thinking %}<think>{% endif %}"
    answer = _show(server, monkeypatch, tmp_path, {"a.rkllm": "", "e.rknn": "", **_jinja(template)})
    assert answer["capabilities"] == ["completion", "vision", "tools", "thinking"]


def test_a_link_without_a_target_is_no_encoder(server, monkeypatch, tmp_path):
    (tmp_path / "m").mkdir()
    (tmp_path / "m" / "e.rknn").symlink_to("missing.rknn")
    assert _show(server, monkeypatch, tmp_path, {"a.rkllm": ""})["capabilities"] == ["completion"]


def test_show_sends_no_http_request(server, monkeypatch, tmp_path):
    sent = []

    def record(self, method, url, **kwargs):
        sent.append(url)
        raise requests.ConnectionError("no network")

    monkeypatch.setattr(requests.Session, "request", record)
    answer = _show(server, monkeypatch, tmp_path, {"a.rkllm": "", "Modelfile": "FROM=a.rkllm\nHUGGINGFACE_PATH=o/r\n"})
    assert sent == []
    assert answer["details"]["parent_model"] == "o/r"
    assert "huggingface" not in answer


@pytest.mark.parametrize("name, families", [("TinyLlama-1.1B", ["tinyllama", "llama"]), ("Llama-3-8B", ["llama3", "llama"]),
                                            ("llama3.2:3b", ["llama3", "llama"]), ("Qwen2.5-3B", ["qwen2"]), ("plain-model", ["llama"]),
                                            ("DeepSeek-R1-Distill-Qwen-1.5B", ["qwen2"]),
                                            ("DeepSeek-R1-Distill-Llama-3-8B", ["deepseek"])])
def test_the_families_come_from_the_model_name(server, monkeypatch, tmp_path, name, families):
    details = _show(server, monkeypatch, tmp_path, {"a.rkllm": ""}, name)["details"]
    assert (details["family"], details["families"]) == (families[0], families)


def test_the_license_is_the_text_of_the_modelfile(server, monkeypatch, tmp_path):
    answer = _show(server, monkeypatch, tmp_path, {"a.rkllm": "", "Modelfile": 'LICENSE="Use is permitted."\n'})
    assert answer["license"] == "Use is permitted."


@pytest.mark.parametrize("modelfile", [{}, {"Modelfile": 'FROM=a.rkllm\nTOP_K=""\nLICENSE=""\nSYSTEM=""\n'}],
                         ids=["no-modelfile", "no-values"])
def test_license_parameters_and_system_without_a_value_are_left_out(server, monkeypatch, tmp_path, modelfile):
    answer = _show(server, monkeypatch, tmp_path, {"a-3b.rkllm": "", **modelfile})
    assert not {"license", "parameters", "system"} & set(answer)


@pytest.mark.parametrize("limits, limit", [("MAX_NEW_TOKENS=100", "100"), ("NUM_PREDICT=200\nMAX_NEW_TOKENS=100", "200"),
                                           ('NUM_PREDICT=""\nMAX_NEW_TOKENS=100', "100")],
                         ids=["max_new_tokens", "num_predict-wins", "empty-num_predict"])
def test_parameters_has_a_line_for_each_number_option(server, monkeypatch, tmp_path, limits, limit):
    modelfile = f'FROM=a.rkllm\nSYSTEM="TOP_P=1"\nENABLE_THINKING=true\nTEMPERATURE=0.80\nNUM_CTX="4096"\n{limits}\n'
    answer = _show(server, monkeypatch, tmp_path, {"a.rkllm": "", "Modelfile": modelfile})
    assert answer["parameters"].splitlines() == ["temperature                    0.80",
                                                 "num_ctx                        4096",
                                                 "num_predict                    " + limit]


@pytest.mark.parametrize("files, expected", [
    ({"a.rkllm": "", **_jinja(TOOLS_TEMPLATE)}, TOOLS_TEMPLATE),
    ({"a.rkllm": "", **_named(tool_use=TOOLS_TEMPLATE, default=PLAIN_TEMPLATE)}, PLAIN_TEMPLATE),
    ({"a.rkllm": ""}, "{{ .Prompt }}"),
    ({"a.gguf": "", **_jinja(TOOLS_TEMPLATE)}, "{{ .Prompt }}")],
    ids=["rkllm", "rkllm-named-list", "rkllm-no-template", "gguf"])
def test_template_without_a_template_line(server, monkeypatch, tmp_path, files, expected):
    answer = _show(server, monkeypatch, tmp_path, files)
    assert answer["template"] == expected
    assert "TEMPLATE" not in answer["modelfile"]


def test_the_template_line_of_the_modelfile_wins(server, monkeypatch, tmp_path):
    answer = _show(server, monkeypatch, tmp_path,
                   {"a.rkllm": "", "Modelfile": 'TEMPLATE="{{ .System }}"\n', **_jinja(TOOLS_TEMPLATE)})
    assert answer["template"] == "{{ .System }}"
    assert 'TEMPLATE """{{ .System }}"""\n' in answer["modelfile"]
    assert "tools" in answer["capabilities"]
