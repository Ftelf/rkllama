"""An image run leaves an empty chat template in the runtime, which has no function to read the
template back. The vector of a text must not depend on such a run before it."""
import ctypes
import sys
import types

import pytest

from test_prompt_context import _real_rkllm

NOT_SET = "runtime default (never set)"
EMPTY = (b"", b"", b"")


def _value(arg):
    return arg.value if isinstance(arg, ctypes.c_char_p) else arg


@pytest.fixture
def runtime(monkeypatch, tmp_path):
    model, calls, _ = _real_rkllm(monkeypatch, tmp_path, max_context=4096)
    classes = sys.modules["rkllama.api.classes"]
    state = {"template": NOT_SET, "set_calls": 0}
    seen = []

    def fake_set_chat_template(handle, system_prompt, prompt_prefix, prompt_postfix):
        state["template"] = (_value(system_prompt), _value(prompt_prefix), _value(prompt_postfix))
        state["set_calls"] += 1
        return 0

    def fake_rkllm_run(handle, rkllm_input, infer_params, userdata):
        seen.append(state["template"])
        return 0

    model.set_chat_template = fake_set_chat_template
    model.rkllm_run = fake_rkllm_run
    # Fakes for numpy, which can be missing off-device. The multimodal branch of RKLLM.run needs only
    # np.float32 and arr.ctypes.data_as
    monkeypatch.setitem(model.run.__func__.__globals__, "np", types.SimpleNamespace(float32="float32"))

    fake_image = types.SimpleNamespace(flatten=lambda: types.SimpleNamespace(
        astype=lambda dtype: types.SimpleNamespace(ctypes=types.SimpleNamespace(data_as=lambda ptr_type: ptr_type()))))

    def embed(text="same text"):
        model.run(classes.RKLLMInferMode.RKLLM_INFER_GET_LAST_HIDDEN_LAYER, classes.RKLLMInputType.RKLLM_INPUT_PROMPT,
                  (text, None), {})

    def image_chat():
        model.run(classes.RKLLMInferMode.RKLLM_INFER_GENERATE, classes.RKLLMInputType.RKLLM_INPUT_MULTIMODAL,
                  ("<image>describe", fake_image, 196, 448, 448, 1, None, 0, 0, 0, 0, None), {})

    def token_chat():
        model.run(classes.RKLLMInferMode.RKLLM_INFER_GENERATE, classes.RKLLMInputType.RKLLM_INPUT_TOKEN,
                  ([1, 2, 3], None), {})

    return types.SimpleNamespace(model=model, state=state, seen=seen, embed=embed, image_chat=image_chat,
                                 token_chat=token_chat)


def test_embedding_on_a_vision_model_sees_the_same_template_before_and_after_an_image_run(runtime):
    runtime.model.has_vision_encoder = True

    runtime.embed()
    runtime.image_chat()
    runtime.embed()

    before, during, after = runtime.seen
    assert during == EMPTY
    assert before == after == EMPTY


def test_model_without_vision_encoder_makes_no_template_call(runtime):
    runtime.model.has_vision_encoder = False

    runtime.embed()
    runtime.token_chat()

    assert runtime.state["set_calls"] == 0
    assert runtime.seen == [NOT_SET, NOT_SET]


def test_token_chat_on_a_vision_model_makes_no_template_call(runtime):
    runtime.model.has_vision_encoder = True

    runtime.token_chat()

    assert runtime.state["set_calls"] == 0


def test_vision_encoder_is_a_rknn_file_in_the_model_dir(runtime, tmp_path):
    has_vision_encoder = runtime.model.run.__func__.__globals__["has_vision_encoder"]
    (tmp_path / "model.rkllm").write_bytes(b"")
    (tmp_path / "broken.rknn").symlink_to("missing.rknn")
    assert has_vision_encoder(str(tmp_path)) is False

    (tmp_path / "vision.rknn").write_bytes(b"")
    assert has_vision_encoder(str(tmp_path)) is True
    assert has_vision_encoder(str(tmp_path / "missing")) is False


def test_the_model_load_and_an_image_request_find_the_same_encoders(runtime, monkeypatch, tmp_path):
    has_vision_encoder = runtime.model.run.__func__.__globals__["has_vision_encoder"]
    model_utils = sys.modules["rkllama.api.model_utils"]
    monkeypatch.setattr(model_utils.rkllama.config, "get_path", lambda key: str(tmp_path))
    for name, file, found in (("encoder", "e.rknn", True), ("upper-case", "e.RKNN", False), ("other-type", "e.rkllm", False),
                              ("no-dot", "erknn", False), ("subfolder", "sub/e.rknn", False), ("folder", "e.rknn/a", False)):
        (tmp_path / name / file).parent.mkdir(parents=True)
        (tmp_path / name / file).touch()
        assert (has_vision_encoder(str(tmp_path / name)), model_utils.get_encoder_model_path(name) is not None) == (
            found, found), name
