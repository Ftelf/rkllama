"""The spies replace functions of server.py that take a model name to the filesystem or load the
model. So a missing name check shows as a call of a spy or as a missing 400, and no test leaves its
tmp_path tree."""
import json
import sys
from pathlib import Path

import pytest

from test_gguf_proxy_busy import FakeRequest, _stub_module
from test_model_path_containment import LONG_BAD
from test_model_path_containment import ManagerSpy, assert_invalid_name, manager, server, tree  # noqa: F401 (fixtures)

# In "x/{victim}", the text after the first "/" is an absolute path
READ_BAD = [".", "..", "ns/.", "ns/..", "a/../..", "../victim", "/", "ns/", "/good", "/{victim}", "x/{victim}",
            5, "a\0b", "ns/a\0b"] + LONG_BAD
# The chat, generate, embed and show routes answer "Missing model name" for a model that is no string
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
    pass


FS_HELPERS = ("is_gguf_model", "get_property_modelfile", "get_model_full_options", "find_model_file",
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
@pytest.mark.parametrize("name, model", [("good", "good"), ("library/good", "good"), ("good:tag", "good:tag")])
def test_model_routes_pass_a_valid_name_without_its_namespace_to_the_gguf_check(server, monkeypatch, spies, route,
                                                                                path, body, name, model):
    spies["is_gguf_model"].result = True
    spies["forward_request_to_llama_cpp_worker"].result = "forwarded"
    assert _call(server, monkeypatch, route, FakeRequest(path, {**body, "model": name})) == "forwarded"
    assert spies["is_gguf_model"].calls == [(model,)]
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


def ShowRequest(body):
    return FakeRequest("/api/show", body)


@pytest.mark.parametrize("key", ["name", "model"])
@pytest.mark.parametrize("name", READ_BAD_STR)
def test_show_rejects_a_name_outside_the_models_dir(server, monkeypatch, tree, spies, key, name):
    with pytest.raises(server.ApiError) as info:
        _call(server, monkeypatch, "show_model_info", ShowRequest({key: _name(name, tree)}))
    assert_invalid_name(info.value)
    assert _called(spies) == {}


@pytest.mark.parametrize("name", ["good", "library/good"])
def test_show_still_looks_up_a_valid_name_in_the_models_dir(server, monkeypatch, tree, spies, name):
    spies["find_model_file"].raises = StopHere()
    with pytest.raises(server.ApiError) as info:
        _call(server, monkeypatch, "show_model_info", ShowRequest({"model": name}))
    assert isinstance(info.value.__cause__, StopHere)
    assert spies["find_model_file"].calls == [("good",)]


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


# The real send_file raises an exception for each of them, which the send_file spy does not show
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


class FormRequest:
    class _File:
        def read(self, size=-1):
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


def stub_audio_header(monkeypatch, samplerate=16000, frames=16000, error=False):
    """A soundfile that finds these values in the header of each file, or cannot open the file."""
    class LibsndfileError(Exception):
        pass

    class SoundFile:
        def __init__(self, file):
            if error:
                raise LibsndfileError()
            self.samplerate, self.frames = samplerate, frames

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

    _stub_module(monkeypatch, "soundfile", SoundFile=SoundFile, LibsndfileError=LibsndfileError)


@pytest.fixture
def rknn_handlers(server, monkeypatch):
    """Spies for the handlers of the RKNN routes, a Whisper model "audio", and a readable audio file."""
    stub_audio_header(monkeypatch)
    audio = Path(server.rkllama.config.get_path("models"), "audio")
    audio.mkdir()
    for name in ("whisper.ini", "encoder.rknn"):
        (audio / name).write_bytes(b"")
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
    assert _call(server, monkeypatch, route, _rknn_request(path, "library/audio")) == "handled"
    assert (manager.begin_calls, manager.end_calls, manager.busy) == (1, 1, {"audio": 0})


def test_image_route_still_hands_a_valid_name_without_its_namespace_to_the_handler(server, monkeypatch, spies,
                                                                                   rknn_handlers):
    assert _call(server, monkeypatch, "generate_image_openai",
                 _rknn_request("/v1/images/generations", "library/good")) == "handled"
    assert rknn_handlers["GenerateImageEndpointHandler"].calls == ["good"]
