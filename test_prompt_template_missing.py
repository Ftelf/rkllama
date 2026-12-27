"""The off-device tests run without transformers, so the fake tokenizer raises the error that
transformers 4.57.6 raises in get_chat_template. NO_TEMPLATE is the start of its text."""
import pytest

from test_thinking_output import FakeTokenizer, _server_utils

NO_TEMPLATE = "Cannot use chat template functions because tokenizer.chat_template is not set"
USER = {"role": "user", "content": "U"}


class Tokenizer(FakeTokenizer):
    chat_template = None

    def apply_chat_template(self, messages, **kwargs):
        raise ValueError(NO_TEMPLATE)


@pytest.mark.parametrize("system", ["", "S"], ids=["no-system", "system"])
def test_a_tokenizer_without_a_chat_template_names_the_missing_template(monkeypatch, system):
    server_utils = _server_utils(monkeypatch, [], patch_prepare_prompt=False)
    monkeypatch.setattr(server_utils.EndpointHandler, "get_tokenizer", staticmethod(lambda model_name: Tokenizer()))
    with pytest.raises(ValueError, match=NO_TEMPLATE):
        server_utils.EndpointHandler.prepare_prompt("m", [USER], system)
