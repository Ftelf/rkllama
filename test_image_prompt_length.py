"""The token count and the <image> marks of a chat or generate prompt with images."""
import json

import pytest

from test_chat_message_content import CHAT, GENERATE, V1, ConcatenatingTokenizer, ask  # noqa: F401 (fixture)
from test_empty_prompt import MODEL

COMPLETIONS = "/v1/completions"
IMAGE_URL = "data:image/png;base64,QUJD"
FORMS = [CHAT, V1, GENERATE, COMPLETIONS, "raw"]


def request_of(form, text, images=1):
    """(path, body) of a request with ``images`` images."""
    parts = [{"type": "image_url", "image_url": {"url": IMAGE_URL}}] * images
    if form == CHAT:
        return CHAT, {"messages": [{"role": "user", "content": text, "images": ["QUJD"] * images}]}
    if form == V1:
        content = [{"type": "text", "text": text}, *parts] if parts else text
        return V1, {"messages": [{"role": "user", "content": content}]}
    if form == COMPLETIONS:
        return COMPLETIONS, {"prompt": text, "images": parts}
    return GENERATE, {"prompt": text, "images": ["QUJD"] * images, "raw": form == "raw"}


@pytest.fixture
def texts(ask, monkeypatch):  # noqa: F811
    """The texts that the tokenizer gets. It counts each byte as one token, and adds a BOS token by
    default."""
    seen = []

    class Tokenizer(ConcatenatingTokenizer):
        def __call__(self, text, add_special_tokens=True):
            seen.append(text)
            return {"input_ids": [1] * add_special_tokens + super().__call__(text)["input_ids"]}

    ask.manager.tokenizer = lambda model_name, load: Tokenizer()
    monkeypatch.setattr(ask.server, "get_model_full_options", lambda name, path, options: {
        **(options or {}), "img_start": "<v>", "img_end": "</v>"})
    return seen


def refusal(ask, form, *request, stream=False):  # noqa: F811
    """(status, message) of a request that the worker does not get."""
    path, body = request_of(form, *request)
    ask.manager.multimodal = lambda *args, **kwargs: pytest.fail(f"{form} reached the worker")
    status, text = ask(path, {**body, "stream": stream})
    error = json.loads(text)["error"]
    if path in (V1, COMPLETIONS) and status == 400:
        assert (error["type"], error["param"]) == ("invalid_request_error", "messages" if path == V1 else "prompt")
    return status, error["message"] if isinstance(error, dict) else error


@pytest.mark.parametrize("form", FORMS)
def test_a_prompt_with_images_fits_up_to_the_context_length(ask, texts, form):  # noqa: F811
    multimodal = ask.manager.multimodal
    for images in (1, 2):
        text = "<image>" * images + "qq" if form == "raw" else "qq"
        prompt = {"raw": text, V1: "<user>qq" + "<user><image>" * images}.get(form, "<user>" + "<image>" * images + "qq")
        seen = prompt.replace("<image>", "<v></v>")
        count = len(seen) + images * 4

        texts.clear()
        ask.manager.multimodal, ask.manager.context_length = multimodal, count
        assert ask.prompt(*request_of(form, text, images))[0] == prompt
        assert texts == [seen]

        ask.manager.context_length = count - 1
        for stream in (False, True):
            status, message = refusal(ask, form, text, images, stream=stream)
            assert status == 400
            assert f"{count} tokens, more than the model's context length of {count - 1} tokens" in message


def test_a_prompt_without_one_mark_for_each_image_is_400(ask):  # noqa: F811
    for form, text, marks in (("raw", "q", 0), ("raw", "<image><image>q", 2),
                              *((form, "what is <image>?", 2) for form in FORMS if form != "raw")):
        assert refusal(ask, form, text) == (
            400, f'The final prompt has the text "<image>" {marks} time(s) for 1 image(s), but the RKLLM runtime needs it '
                 "exactly once for each image. rkllama adds it to the message that has the image, but not to a raw prompt. "
                 "The chat template can leave out a text with an image"
        ), (form, text)


def test_a_text_without_images_can_have_the_mark(ask):  # noqa: F811
    for form in FORMS:
        path, body = request_of(form, "what is <image>?", 0)
        assert ask.prompt(path, body)[0].endswith("what is <image>?"), form


def test_a_fault_of_the_model_comes_before_a_fault_of_the_prompt(ask, tmp_path):  # noqa: F811
    ask.manager.context_length = 1
    (tmp_path / MODEL / "Modelfile").write_text("IMAGE_WIDTH=8\nIMAGE_HEIGHT=8\n")
    status, message = refusal(ask, "raw", "q")
    assert status == 500 and "N_IMAGE_TOKENS must be a whole number" in message
    (tmp_path / MODEL / "encoder.rknn").unlink()
    status, message = refusal(ask, "raw", "q")
    assert status == 400 and "it has no vision encoder" in message
