"""
Off-device tests for prepare_prompt and the chat template of the tokenizer: a tokenizer without a template
must give the error of transformers and no TypeError, and a template can refuse the system role.

transformers is not installed off-device, so a fake tokenizer raises the error that transformers 4.57.6
(the version in pyproject.toml) raises in get_chat_template.
"""
import pytest

from test_thinking_output import FakeTokenizer, _server_utils

NO_TEMPLATE = "Cannot use chat template functions because tokenizer.chat_template is not set"
USER = {"role": "user", "content": "U"}


class Tokenizer(FakeTokenizer):
    def __init__(self, chat_template):
        super().__init__()
        self.chat_template = chat_template

    def apply_chat_template(self, messages, **kwargs):
        if self.chat_template is None:
            raise ValueError(NO_TEMPLATE)
        return super().apply_chat_template(messages, **kwargs)


def prepare(monkeypatch, chat_template, system):
    server_utils = _server_utils(monkeypatch, [], patch_prepare_prompt=False)
    tokenizer = Tokenizer(chat_template)
    monkeypatch.setattr(server_utils.EndpointHandler, "get_tokenizer", staticmethod(lambda model_name: tokenizer))
    server_utils.EndpointHandler.prepare_prompt("m", [USER], system)
    return tokenizer.messages


@pytest.mark.parametrize("system", ["", "S"], ids=["no-system", "system"])
def test_a_tokenizer_without_a_chat_template_names_the_missing_template(monkeypatch, system):
    with pytest.raises(ValueError, match=NO_TEMPLATE):
        prepare(monkeypatch, None, system)


@pytest.mark.parametrize("chat_template, sent", [
    ("{{ messages }}", True), ("{{ raise_exception('System role not supported') }}", False),
], ids=["accepts-system", "refuses-system"])
def test_the_system_prompt_goes_only_to_a_template_that_accepts_it(monkeypatch, chat_template, sent):
    system = [{"role": "system", "content": "S"}] if sent else []
    assert prepare(monkeypatch, chat_template, "S") == system + [USER]
