"""Model names on read and load paths must name a directory inside the models dir (issue #123).

Chat, generate and embed (+ their /v1 twins), /api/show, GET /files/<model>/images/<file> and
the RKNN routes (/v1/audio/speech, /v1/audio/transcriptions, /v1/audio/translations,
/v1/images/generations) take the request's model name to the filesystem: the .gguf check and
proxy use the name as sent, the others after the namespace strip. A name whose namespace or
model part is not a single directory name must answer 400 before any of the helpers that read
the models dir (or the load) is called.

The helpers are spies on the server module, so nothing here touches the filesystem outside the
test's own tmp_path tree (the "tree" fixture is tmp_path); a broken check shows up as a spy call
or a missing 400. Valid names must still reach the same helpers. The send_file spy proves that the
check exists, not which exception the real send_file raises for a bad file name.

Off-device: the server module is loaded with the fake-module pattern of test_gguf_proxy_busy.
"""
import json
import sys

import pytest

from test_gguf_proxy_busy import FakeRequest
from test_model_path_containment import LONG_BAD
from test_model_path_containment import ManagerSpy, assert_invalid_name, manager, server, tree  # noqa: F401 (fixtures)

# Raw names as sent. The namespace (up to the first "/") and the model part must each be a
# single directory name; "/abs" and "x//abs" would make os.path.join drop the models dir.
READ_BAD = [".", "..", "ns/.", "ns/..", "a/../..", "../victim", "/", "ns/", "/{victim}", "x/{victim}", 5,
            "a\0b", "ns/a\0b"] + LONG_BAD  # a NUL byte would crash the filesystem call (issue #128)
# chat/generate/embed answer a non-string model with "Missing model name" first (issue #91)
READ_BAD_STR = [n for n in READ_BAD if isinstance(n, str)]


def _name(template, tree):
    return template.format(victim=str(tree / "victim")) if isinstance(template, str) else template


class Spy:
    def __init__(self, result=None, raises=None):
        self.calls = []
        self.result = result
        self.raises = raises

    def __call__(self, *args, **kwargs):
        self.calls.append(args)
        if self.raises:
            raise self.raises
        return self.result


class StopHere(Exception):
    """Raised by a spy to end a route once it got past the check."""


FS_HELPERS = ("is_gguf_model", "get_property_modelfile", "get_model_full_options", "find_rkllm_model_name",
              "send_file", "load_model", "forward_request_to_llama_cpp_worker")


@pytest.fixture
def spies(server, monkeypatch):
    found = {}
    for name in FS_HELPERS:
        found[name] = Spy(result=(None, "stop") if name == "load_model" else None)
        monkeypatch.setattr(server, name, found[name])
    return found


def _called(spies):
    return {name: spy.calls for name, spy in spies.items() if spy.calls}


def _call(server, monkeypatch, route, req):
    monkeypatch.setattr(server, "request", req)
    return getattr(server, route)()


# --- chat / generate / embed (rkllm and .gguf) ------------------------------------------------

MODEL_ROUTES = [
    ("generate_ollama", "/api/generate", {"prompt": "hi"}),
    ("generate_ollama", "/v1/completions", {"prompt": "hi"}),
    ("chat_ollama", "/api/chat", {"messages": [{"role": "user", "content": "hi"}]}),
    ("chat_ollama", "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}),
    ("embeddings_ollama", "/api/embed", {"input": "hi"}),
    ("embeddings_ollama", "/api/embeddings", {"prompt": "hi"}),
    ("embeddings_ollama", "/v1/embeddings", {"input": "hi"}),
]


@pytest.mark.parametrize("route, path, body", MODEL_ROUTES, ids=[p for _, p, _ in MODEL_ROUTES])
@pytest.mark.parametrize("name", READ_BAD_STR)
def test_model_routes_reject_a_name_outside_the_models_dir(server, monkeypatch, tree, manager, spies,
                                                            route, path, body, name):
    with pytest.raises(server.ApiError) as info:
        _call(server, monkeypatch, route, FakeRequest(path, {**body, "model": _name(name, tree)}))
    assert_invalid_name(info.value)
    assert _called(spies) == {}
    assert manager.begin_calls == 0


@pytest.mark.parametrize("route, path, body", MODEL_ROUTES, ids=[p for _, p, _ in MODEL_ROUTES])
@pytest.mark.parametrize("name", ["good", "ns/good", "good:tag"])
def test_model_routes_still_pass_a_valid_name_as_sent_to_the_gguf_check(server, monkeypatch, spies,
                                                                       route, path, body, name):
    spies["is_gguf_model"].result = True
    spies["forward_request_to_llama_cpp_worker"].result = "forwarded"
    assert _call(server, monkeypatch, route, FakeRequest(path, {**body, "model": name})) == "forwarded"
    assert spies["is_gguf_model"].calls == [(name,)]
    assert spies["forward_request_to_llama_cpp_worker"].calls == [(server.request,)]


@pytest.mark.parametrize("path, shape", [("/api/chat", {"error": "Invalid model name"}),
                                         ("/v1/chat/completions", {"error": {"message": "Invalid model name",
                                                                             "type": "invalid_request_error",
                                                                             "param": "model", "code": None}})])
def test_the_400_has_the_error_shape_of_the_path(server, monkeypatch, spies, path, shape):
    req = FakeRequest(path, {"model": "ns/..", "messages": [{"role": "user", "content": "hi"}]})
    with pytest.raises(server.ApiError) as info:
        _call(server, monkeypatch, "chat_ollama", req)
    response, status = server.handle_api_error(info.value)
    assert status == 400
    assert json.loads(response.response) == shape


# --- /api/show --------------------------------------------------------------------------------

def ShowRequest(body):
    return FakeRequest("/api/show", body)


@pytest.mark.parametrize("key", ["name", "model"])
@pytest.mark.parametrize("name", READ_BAD_STR)  # a non-string is "Missing model name" (issue #120)
def test_show_rejects_a_name_outside_the_models_dir(server, monkeypatch, tree, spies, key, name):
    with pytest.raises(server.ApiError) as info:
        _call(server, monkeypatch, "show_model_info", ShowRequest({key: _name(name, tree)}))
    assert_invalid_name(info.value)
    assert _called(spies) == {}


@pytest.mark.parametrize("name", ["good", "ns/good"])
def test_show_still_looks_up_a_valid_name_in_the_models_dir(server, monkeypatch, tree, spies, name):
    spies["find_rkllm_model_name"].raises = StopHere()
    with pytest.raises(StopHere):
        _call(server, monkeypatch, "show_model_info", ShowRequest({"model": name}))
    assert spies["find_rkllm_model_name"].calls == [(str(tree / "models" / "good"),)]


# --- GET /files/<model_name>/images/<file_name> -----------------------------------------------

@pytest.mark.parametrize("name", ["", ".", "..", "a\0b", *LONG_BAD])
def test_files_rejects_a_model_name_outside_the_models_dir(server, monkeypatch, spies, name):
    monkeypatch.setattr(server, "request", FakeRequest("/files", {}))
    with pytest.raises(server.ApiError) as info:
        server.get_generated_image(name, "a.png")
    assert_invalid_name(info.value)
    assert _called(spies) == {}


def test_files_still_sends_an_image_of_a_valid_model(server, spies, tree):
    (tree / "models" / "good" / "images").mkdir()
    (tree / "models" / "good" / "images" / "a.png").write_bytes(b"png")
    server.get_generated_image("good", "a.png")
    assert spies["send_file"].calls == [(str(tree / "models" / "good" / "images" / "a.png"),)]


# A file name that is not a regular file in <model>/images/ made send_file raise: an HTML 500
# (issue #135). "bare" is a model dir without an images folder.
@pytest.mark.parametrize("model, file_name", [("good", "nope.png"), ("good", "a\0b.png"), ("good", "."),
                                              ("good", ".."), ("good", "subdir"), ("good", "a" * 300 + ".png"),
                                              ("absent", "a.png"), ("bare", "a.png")],
                         ids=["missing", "nul", "dot", "dotdot", "subdir", "too-long", "no-model-dir",
                              "no-images-dir"])
def test_files_answers_404_for_a_name_that_is_not_an_image_file(server, spies, tree, model, file_name):
    (tree / "models" / "good" / "images" / "subdir").mkdir(parents=True)
    (tree / "models" / "good" / "images" / "a.png").write_bytes(b"png")
    (tree / "models" / "bare").mkdir()
    with pytest.raises(server.ApiError) as info:
        server.get_generated_image(model, file_name)
    assert (info.value.status, info.value.message) == (404, "Image not found")
    assert spies["send_file"].calls == []


def test_the_files_404_has_the_ollama_error_shape(server, monkeypatch, spies, tree):
    monkeypatch.setattr(server, "request", FakeRequest("/files/good/images/nope.png", {}))
    with pytest.raises(server.ApiError) as info:
        server.get_generated_image("good", "nope.png")
    response, status = server.handle_api_error(info.value)
    assert status == 404
    assert json.loads(response.response) == {"error": "Image not found"}


# --- RKNN routes ------------------------------------------------------------------------------

class FormRequest:
    """multipart request of the audio routes: form fields and an uploaded file."""
    class _File:
        def read(self):
            return b"audio"

    def __init__(self, path, form):
        self.path = path
        self.form = form
        self.files = {"file": self._File()}


def _rknn_request(path, name):
    if path in ("/v1/audio/transcriptions", "/v1/audio/translations"):
        return FormRequest(path, {"model": name})
    return FakeRequest(path, {"model": name, "prompt": "x", "input": "x"})


RKNN_ROUTES = [
    ("generate_image_openai", "/v1/images/generations"),
    ("generate_speech_openai", "/v1/audio/speech"),
    ("generate_transcriptions_openai", "/v1/audio/transcriptions"),
    ("generate_translations_openai", "/v1/audio/translations"),
]


@pytest.fixture
def rknn_handlers(server, monkeypatch):
    server_utils = sys.modules["rkllama.api.server_utils"]
    handlers = {}
    for cls in ("GenerateImageEndpointHandler", "GenerateSpeechEndpointHandler",
                "GenerateTranscriptionsEndpointHandler", "GenerateTranslationsEndpointHandler"):
        handlers[cls] = type(cls, (), {"calls": [], "handle_request": classmethod(
            lambda c, **kw: c.calls.append(kw["model_name"]) or "handled")})
        monkeypatch.setattr(server_utils, cls, handlers[cls], raising=False)
    return handlers


@pytest.mark.parametrize("route, path", RKNN_ROUTES, ids=[p for _, p in RKNN_ROUTES])
@pytest.mark.parametrize("name", READ_BAD)
def test_rknn_routes_reject_a_name_outside_the_models_dir_with_400(server, monkeypatch, tree, spies,
                                                                   rknn_handlers, route, path, name):
    with pytest.raises(server.ApiError) as info:
        _call(server, monkeypatch, route, _rknn_request(path, _name(name, tree)))
    assert_invalid_name(info.value)
    assert _called(spies) == {}
    assert all(h.calls == [] for h in rknn_handlers.values())


@pytest.mark.parametrize("route, path", RKNN_ROUTES[1:], ids=[p for _, p in RKNN_ROUTES[1:]])
def test_rknn_audio_routes_still_load_a_valid_name_without_its_namespace(server, manager, monkeypatch, spies,
                                                                         rknn_handlers, route, path):
    # The route loads the model through the busy-marked loader (issue #25) and releases the mark
    _call(server, monkeypatch, route, _rknn_request(path, "ns/good"))
    assert (manager.begin_calls, manager.end_calls, manager.busy) == (1, 1, {"good": 0})


def test_image_route_still_hands_a_valid_name_without_its_namespace_to_the_handler(server, monkeypatch, spies,
                                                                                   rknn_handlers):
    assert _call(server, monkeypatch, "generate_image_openai",
                 _rknn_request("/v1/images/generations", "ns/good")) == "handled"
    assert rknn_handlers["GenerateImageEndpointHandler"].calls == ["good"]
