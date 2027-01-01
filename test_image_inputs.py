"""Images, audio and video in a request are data. A path or a URL of a client is a 400 before the model
loads, as in Ollama (api/types.go, ImageData; openai/openai.go, FromChatRequest and decodeImageURL)."""
import contextlib
import json
import types

import pytest

from test_chat_message_content import CHAT, GENERATE, V1, ask  # noqa: F401
from test_gguf_generate_embed import LlamaServerAnswer, _completion, _embeddings, proxy  # noqa: F401
from test_rknn_import_order import _FakeRKNNLite
from test_vision_encoder_outputs import vision  # noqa: F401

COMPLETIONS, EMBEDDINGS = "/v1/completions", "/v1/embeddings"
FILE, URL = __file__, "http://192.0.2.1/a.png"
PNG = "data:image/png;base64,QUJD"
TEXT = {"type": "text", "text": "a"}

NOT_BASE64 = [FILE, URL, PNG, "QU!D", "QU D", "QUJ", "QUJD==", "====", "QUJDQQ==QUJD", "QU-_"]
URL_REFUSED = "image URLs are not currently supported, please use base64 encoded data instead"
BAD_IMAGE_URLS = [
    *((url, URL_REFUSED) for url in (URL, "https://192.0.2.1/a.png")),
    *((url, "invalid image input") for url in (
        "HTTP://192.0.2.1/a.png", "httpx://a", FILE, f"file://{FILE}", "QUJD", "", "data:image/gif;base64,QUJD",
        "data:image/png,QUJD", f" {PNG}", *(f"data:image/png;base64,{text}" for text in NOT_BASE64))),
    *((url, "invalid message format") for url in (5, None, [URL])),
]
# What the client sends -> what the encoder or llama-server gets
GOOD_BASE64 = {"QUJD": "QUJD", "+/+/": "+/+/", "QR==": "QR==", "": "", "QU\r\nJD\n": "QUJD", "QQ=\n=": "QQ=="}
GOOD_IMAGE_URLS = {
    **{f"data:image/{kind};base64,QUJD": f"data:image/{kind};base64,QUJD" for kind in ("jpeg", "jpg", "png", "webp")},
    "data:;base64,QU\r\nJD\n": "data:image/jpeg;base64,QUJD"}


def _image(url):
    return {"type": "image_url", "image_url": {"url": url}}


def _message(content, role="user", **fields):
    return {"messages": [{"role": role, "content": content, **fields}, {"role": "user", "content": "U"}]}


def _error(message, param):
    return {"error": {"message": message, "type": "invalid_request_error", "param": param, "code": None}}


def _refused_for_both_backends():
    for text in NOT_BASE64:
        for path, body in ((CHAT, _message("a", images=["QUJD", text])), (CHAT, _message("a", "assistant", images=[text])),
                           (GENERATE, {"prompt": "a", "images": [text]}), (GENERATE, {"images": [text]})):
            yield path, body, {"error": "illegal base64 data"}
    for url, message in BAD_IMAGE_URLS:
        for role in ("user", "assistant"):
            yield V1, _message([TEXT, _image(PNG), _image(url)], role), _error(message, "messages")


def _refused_for_rkllm():
    for text in NOT_BASE64:
        yield CHAT, {**_message("a"), "images": [text]}, {"error": "illegal base64 data"}
        yield V1, _message("a", images=[text]), _error("illegal base64 data", "messages")
    for url, message in BAD_IMAGE_URLS:
        yield V1, _message([{"type": "image_url", "image_url": url}]), _error(message, "messages")
        for images in ([_image(PNG), _image(url)], _image(url)):
            yield COMPLETIONS, {"prompt": "a", "images": images}, _error(message, "images")
    for part in ({"type": "image_url"}, {"type": "image_url", "image_url": None}, {"type": "image_url", "image_url": {}}):
        for images in ([part], part):
            yield COMPLETIONS, {"prompt": "a", "images": images}, _error("invalid message format", "images")


def _refused_for_gguf():
    parts = [_image(URL)]
    yield CHAT, _message(parts), {"error": "content must be a string"}
    yield CHAT, {**_message("a"), "system": parts}, {"error": "system must be a string"}
    yield GENERATE, {"prompt": "a", "system": parts}, {"error": "system must be a string"}
    wrong_parts = [({"type": "image_url", "image_url": url}, message) for url, message in BAD_IMAGE_URLS]
    wrong_parts += [({"type": "input_audio", "input_audio": audio}, "invalid input_audio base64 data") for audio in (
        *({"data": text, "format": "wav"} for text in NOT_BASE64), {"url": URL}, {"data": None, "url": URL}, URL, None)]
    wrong_parts += [({"type": kind, kind: {key: value}}, "invalid message format")
                    for kind in ("input_video", "video_url", "other") for key in ("data", "url") for value in ("QUJD", URL)]
    wrong_parts += [(part, "invalid message format") for part in (URL, None, {"image_url": {"url": URL}})]
    for part, message in wrong_parts:
        yield V1, _message([TEXT, part], "tool"), _error(message, "messages")
    for body, param in (({"input": {"content": parts}}, "input"), ({"input": ["a", {"content": parts}]}, "input"),
                        ({"content": {"content": parts}}, "content")):
        yield EMBEDDINGS, body, _error(URL_REFUSED, param)


def test_a_path_or_a_url_is_400_before_an_rkllm_model_loads(ask):  # noqa: F811
    for path, body, error in (*_refused_for_both_backends(), *_refused_for_rkllm()):
        status, text = ask(path, body)
        assert (status, json.loads(text)) == (400, error), (path, body)
    assert ask.manager.events == []


def test_a_path_or_a_url_is_400_and_nothing_goes_to_llama_server(proxy):  # noqa: F811
    for path, body, error in (*_refused_for_both_backends(), *_refused_for_gguf()):
        assert proxy.ask_error(path, body, None) == (error, 400), (path, body)
    assert (proxy.sent, proxy.manager.begin_calls) == ([], 0)


def test_valid_images_reach_the_encoder_without_line_breaks(ask):  # noqa: F811
    images, sent = list(GOOD_BASE64), list(GOOD_BASE64.values())
    for path, body in ((CHAT, _message("a", images=images)), (CHAT, {**_message("a"), "images": images}),
                       (GENERATE, {"prompt": "a", "images": images}), (V1, _message("a", images=images))):
        assert ask.prompt(path, body)[2] == sent, (path, body)
    parts, sent = [_image(url) for url in GOOD_IMAGE_URLS], list(GOOD_IMAGE_URLS.values())
    assert ask.prompt(V1, _message([TEXT, *parts]))[2] == sent
    assert ask.prompt(COMPLETIONS, {"prompt": "a", "images": parts})[2] == sent


def test_the_last_user_message_gets_one_mark_for_each_image(ask):  # noqa: F811
    for images in (1, 2):
        chat = [{"role": "user", "content": "A"}, {"role": "assistant", "content": "B"}]
        data, parts = ["QUJD"] * images, [_image(PNG)] * images
        for path, message, turns in ((CHAT, {"content": "a", "images": data}, "<user>" + "<image>" * images + "a"),
                                     (V1, {"content": [TEXT, *parts]}, "<user>a" + "<user><image>" * images)):
            prompt = ask.prompt(path, {"messages": [*chat, {"role": "user", **message}]})[0]
            assert prompt == "<user>A<assistant>B" + turns, (path, images)
        for path, sent in ((GENERATE, data), (COMPLETIONS, parts)):
            assert ask.prompt(path, {"prompt": "a", "images": sent})[0] == "<user>" + "<image>" * images + "a", (path, images)


def test_other_parts_of_an_rkllm_chat_never_reach_the_encoder(ask):  # noqa: F811
    others = [{"type": kind, kind: {"url": URL, "data": URL}} for kind in ("input_audio", "input_video", "video_url", "x")]
    for part in (*others, {"type": "image_url", "image_url": URL}):
        assert ask(V1, _message([TEXT, part, _image(PNG)]))[0] == 400, part
    assert ask.manager.events == []


def test_valid_media_reach_llama_server_without_line_breaks(proxy):  # noqa: F811
    def sent(path, body, answer=LlamaServerAnswer(_completion(content="hi"))):
        proxy.ask(path, {"stream": False, **body}, answer)
        return proxy.sent[-1][1]

    images = [_image("data:image/jpeg;base64," + text) for text in GOOD_BASE64.values()]
    assert sent(CHAT, _message("", images=list(GOOD_BASE64)))["messages"][0]["content"] == images
    assert sent(GENERATE, {"prompt": "a", "images": list(GOOD_BASE64)})["messages"][0]["content"] == [TEXT, *images]

    parts = [TEXT, *map(_image, GOOD_IMAGE_URLS), {"type": "image_url", "image_url": PNG},
             {"type": "input_audio", "input_audio": {"data": "QU\nJD", "format": "wav"}}]
    expected = [TEXT, *map(_image, GOOD_IMAGE_URLS.values()), _image(PNG),
                {"type": "input_audio", "input_audio": {"data": "QUJD", "format": "wav"}}]
    assert sent(V1, _message(parts))["messages"] == _message(expected)["messages"]
    assert sent(EMBEDDINGS, {"input": [{"content": parts}, "a", [1, 2]]}, LlamaServerAnswer(_embeddings([1.0])))["input"] == [
        {"content": expected}, "a", [1, 2]]


def test_load_image_opens_no_file_and_no_connection(vision, monkeypatch):  # noqa: F811
    module = vision(_FakeRKNNLite)
    monkeypatch.setattr(module.Image, "open", lambda file, formats: contextlib.nullcontext(types.SimpleNamespace(size=(1, 1))),
                        raising=False)
    monkeypatch.setattr("requests.get", lambda *args, **kwargs: pytest.fail("a connection"))
    for name, value in {"imread": lambda path: pytest.fail("a file"), "imdecode": lambda data, flags: data.tobytes(),
                        "cvtColor": lambda image, code: image, "IMREAD_COLOR": 1, "COLOR_BGR2RGB": 4, "error": Exception}.items():
        monkeypatch.setattr(module.cv2, name, value, raising=False)
    for source in (FILE, URL):
        with contextlib.suppress(ValueError):
            module.load_image(source)
    assert [module.load_image(source) for source in ("QUJD", PNG)] == [b"ABC", b"ABC"]
