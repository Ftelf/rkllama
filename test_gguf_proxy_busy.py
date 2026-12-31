"""The real server.py is loaded by file path. The modules of rkllama.api are stubs, except errors.py,
request_log.py, stt.py, audio_input.py, json_schema.py, read_modelfile, find_model_file, check_options and modelfile_value_error, because
the package loads the RKLLM runtime, an AArch64 library. flask, flask_cors and huggingface_hub are stubs too,
because they can be missing off-device. json_schema.py is a stub only without pydantic. Other test files use this
harness too."""
import importlib.util
import json
import logging
import sys
import types

import pytest

from test_worker_pipe_guard import SRC

SERVER = SRC / "rkllama" / "server" / "server.py"
ERRORS = SRC / "rkllama" / "api" / "errors.py"
REQUEST_LOG = SRC / "rkllama" / "api" / "request_log.py"
STT = SRC / "rkllama" / "api" / "stt.py"
TTS = SRC / "rkllama" / "api" / "tts.py"
AUDIO_INPUT = SRC / "rkllama" / "api" / "audio_input.py"
JSON_SCHEMA = SRC / "rkllama" / "api" / "json_schema.py"
MODEL_UTILS = SRC / "rkllama" / "api" / "model_utils.py"
MODEL = "tiny-gguf"
PORT = 18123
INTERNAL_ERROR = "Internal server error; details are in the rkllama server log"


class FakeResponse:
    def __init__(self, response=None, status=None, mimetype=None, content_type=None, **kwargs):
        self.response = response
        self.mimetype = mimetype
        self.content_type = content_type
        self.headers = {}


def _jsonify(obj):
    return FakeResponse(json.dumps(obj).encode("utf-8"))


class FakeApp:
    def __init__(self, *args, **kwargs):
        self.error_handlers = {}
        self.routes = {}

    def route(self, path, **kwargs):
        def register(func):
            self.routes[path] = func
            return func
        return register

    def before_request(self, func):
        return func

    def register_error_handler(self, exception_class, handler):
        self.error_handlers[exception_class] = handler


class FakeManager:
    def __init__(self):
        self.workers = {}
        self.busy = {}
        self.begin_calls = 0
        self.end_calls = 0
        self.unload_inside_busy_mark = False

    def set_model_loader(self, loader):
        pass

    def add_loaded_worker(self, model_name, port):
        self.workers[model_name] = types.SimpleNamespace(
            worker_model_info=types.SimpleNamespace(llama_cpp_port=port))

    def load_and_begin_request(self, model_name, options=None, request_id=None):
        self.begin_calls += 1
        self.busy[model_name] = self.busy.get(model_name, 0) + 1
        if self.unload_inside_busy_mark:
            # Stands for another thread that removes a dead worker, shuts down, or unloads for the API
            # past the time limit. These paths also remove a busy model, and its busy count stays
            self.workers.pop(model_name, None)
        return None

    def end_request(self, model_name):
        self.end_calls += 1
        self.busy[model_name] = self.busy.get(model_name, 0) - 1

    def set_keep_alive(self, model_name, seconds):
        pass

    def update_last_call_for_model(self, model_name):
        pass

    def update_expiration_date_for_model(self, model_name):
        pass


class FakeRequest:
    host_url = "http://localhost:8080/"

    def __init__(self, path, body):
        self.path = path
        self._body = body

    def get_json(self, force=False, silent=False):
        return dict(self._body)


def flask_answer(server, route):
    try:
        return route()
    except server.ApiError as error:
        return server.handle_api_error(error)


class FakeLlamaServerResponse:
    """An exception in ``lines`` is raised at its place in the stream."""
    status_code = 200

    def __init__(self, lines):
        self._lines = lines
        self.closed = 0
        self.content = json.dumps({"choices": [{"message": {"role": "assistant", "content": "hi"}}]}).encode()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.closed += 1
        return False

    def iter_lines(self):
        for line in self._lines:
            if isinstance(line, Exception):
                raise line
            yield line


def _stub_module(monkeypatch, name, **attrs):
    mod = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(mod, key, value)
    monkeypatch.setitem(sys.modules, name, mod)
    return mod


def _real_model_utils():
    spec = importlib.util.spec_from_file_location("_real_model_utils", str(MODEL_UTILS))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_server(monkeypatch, tmp_path, manager, debug=False, real_flask=False):
    import rkllama.config

    monkeypatch.setattr(rkllama.config, "is_debug_mode", lambda: debug)
    monkeypatch.setattr(rkllama.config, "get_path",
                        lambda key: str(tmp_path / key) if key in ("logs", "llamacpp") else str(tmp_path))
    monkeypatch.setattr(logging, "basicConfig", lambda *a, **k: None)  # no file handler on the root logger

    _stub_module(monkeypatch, "huggingface_hub", hf_hub_url=None, HfApi=None, HfFileSystem=None)
    _stub_module(monkeypatch, "huggingface_hub.utils", build_hf_headers=dict)
    if not real_flask:
        _stub_module(monkeypatch, "flask", Flask=FakeApp, request=None, jsonify=_jsonify, Response=FakeResponse,
                     stream_with_context=lambda gen: gen, send_file=None)
        _stub_module(monkeypatch, "flask_cors", CORS=lambda app, origins: None)

    api_pkg = _stub_module(monkeypatch, "rkllama.api")
    api_pkg.__path__ = []
    errors_spec = importlib.util.spec_from_file_location("rkllama.api.errors", str(ERRORS))
    errors = importlib.util.module_from_spec(errors_spec)
    monkeypatch.setitem(sys.modules, "rkllama.api.errors", errors)
    errors_spec.loader.exec_module(errors)
    request_log_spec = importlib.util.spec_from_file_location("rkllama.api.request_log", str(REQUEST_LOG))
    request_log = importlib.util.module_from_spec(request_log_spec)
    monkeypatch.setitem(sys.modules, "rkllama.api.request_log", request_log)
    request_log_spec.loader.exec_module(request_log)
    stt_spec = importlib.util.spec_from_file_location("rkllama.api.stt", str(STT))
    stt = importlib.util.module_from_spec(stt_spec)
    monkeypatch.setitem(sys.modules, "rkllama.api.stt", stt)
    stt_spec.loader.exec_module(stt)
    tts_spec = importlib.util.spec_from_file_location("rkllama.api.tts", str(TTS))
    tts = importlib.util.module_from_spec(tts_spec)
    monkeypatch.setitem(sys.modules, "rkllama.api.tts", tts)
    tts_spec.loader.exec_module(tts)
    audio_input_spec = importlib.util.spec_from_file_location("rkllama.api.audio_input", str(AUDIO_INPUT))
    audio_input = importlib.util.module_from_spec(audio_input_spec)
    monkeypatch.setitem(sys.modules, "rkllama.api.audio_input", audio_input)
    audio_input_spec.loader.exec_module(audio_input)
    if importlib.util.find_spec("pydantic"):
        json_schema_spec = importlib.util.spec_from_file_location("rkllama.api.json_schema", str(JSON_SCHEMA))
        json_schema = importlib.util.module_from_spec(json_schema_spec)
        monkeypatch.setitem(sys.modules, "rkllama.api.json_schema", json_schema)
        json_schema_spec.loader.exec_module(json_schema)
    else:
        _stub_module(monkeypatch, "rkllama.api.json_schema", check_schema=lambda schema: None)
    _stub_module(monkeypatch, "rkllama.api.classes")
    _stub_module(monkeypatch, "rkllama.api.rkllm")
    variables = _stub_module(monkeypatch, "rkllama.api.variables")
    _stub_module(monkeypatch, "rkllama.api.format_utils", strtobool=None, _strict_json_loads=None,
                 openai_to_ollama_chat_request=None,
                 openai_to_ollama_generate_request=None, ollama_to_openai_chat=lambda data: data,
                 openai_to_ollama_response=lambda content: content, OpenAIToOllamaStreamConverter=object,
                 ToolCallArgumentsError=type("ToolCallArgumentsError", (ValueError,), {}),
                 openai_answer=None, handle_ollama_embedding_response=None, ollama_empty_answer=None,
                 ollama_chat_to_generate=None, openai_embeddings_to_ollama=None,
                 ollama_stream_error_to_openai=None, OPENAI_STREAM_DONE=None)
    model_utils = _real_model_utils()
    _stub_module(monkeypatch, "rkllama.api.model_utils", extract_model_details=None,
                 NUMBER_OPTIONS=model_utils.NUMBER_OPTIONS, get_property_modelfile=None, get_model_full_options=None,
                 modelfile_context_length=None, find_model_file=model_utils.find_model_file,
                 is_rkllm_model=model_utils.is_rkllm_model, is_gguf_model=model_utils.is_gguf_model, get_gguf_model_path=lambda name: f"/models/{name}/{name}.gguf",
                 read_modelfile=model_utils.read_modelfile, leaves_model_dir=model_utils.leaves_model_dir,
                 rkllm_file=model_utils.rkllm_file,
                 unparsed_modelfile_lines=model_utils.unparsed_modelfile_lines,
                 get_rknn_onnx_files_from_model=model_utils.get_rknn_onnx_files_from_model,
                 get_encoder_model_path=model_utils.get_encoder_model_path,
                 model_digest=model_utils.model_digest, file_sha256=model_utils.file_sha256, image_model_size=model_utils.image_model_size,
                 check_options=model_utils.check_options,
                 modelfile_value_error=model_utils.modelfile_value_error)
    _stub_module(monkeypatch, "rkllama.api.parsers", derived_parser_name=lambda model_name: "")
    _stub_module(monkeypatch, "rkllama.api.worker", WorkerManager=lambda: manager,
                 ModelSlotsBusy=type("ModelSlotsBusy", (RuntimeError,), {}))

    def load_and_begin_request_or_error(model_name, options=None, request_id=None):
        error = variables.worker_manager_rkllm.load_and_begin_request(model_name, options, request_id=request_id)
        if error:
            raise errors.ApiError(500, f"Failed to load model '{model_name}': {error}")

    _stub_module(monkeypatch, "rkllama.api.server_utils",
                 load_and_begin_request_or_error=load_and_begin_request_or_error,
                 _client_socket=lambda: None, _peer_closed=lambda sock: False, CLIENT_GONE_STATUS=499)
    for name in ("classes", "rkllm", "variables", "format_utils",
                 "model_utils", "worker", "server_utils", "errors", "request_log", "stt", "audio_input", "json_schema"):
        setattr(api_pkg, name, sys.modules[f"rkllama.api.{name}"])

    spec = importlib.util.spec_from_file_location("_test_gguf_proxy_busy_server", str(SERVER))
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, mod)
    spec.loader.exec_module(mod)
    # The real server_utils of some tests needs the real module
    monkeypatch.delitem(sys.modules, "rkllama.api.parsers")
    assert variables.worker_manager_rkllm is manager
    return mod


@pytest.fixture
def manager():
    return FakeManager()


@pytest.fixture
def server(monkeypatch, tmp_path, manager):
    return _load_server(monkeypatch, tmp_path, manager)


def _chat(stream):
    return FakeRequest("/v1/chat/completions",
                       {"model": MODEL, "stream": stream, "messages": [{"role": "user", "content": "hi"}]})


def test_model_unloaded_after_busy_mark_answers_500_and_releases_once(server, manager):
    manager.add_loaded_worker(MODEL, PORT)
    manager.unload_inside_busy_mark = True

    with pytest.raises(server.ApiError) as info:
        server.forward_request_to_llama_cpp_worker(_chat(stream=False))

    assert info.value.status == 500
    assert MODEL in info.value.message
    assert manager.begin_calls == 1
    assert manager.end_calls == 1
    assert manager.busy[MODEL] == 0


def test_non_stream_proxy_releases_once(server, manager, monkeypatch):
    manager.add_loaded_worker(MODEL, PORT)
    posted = []

    def fake_post(url, **kwargs):
        posted.append(url)
        return FakeLlamaServerResponse([])

    monkeypatch.setattr(server.requests, "post", fake_post)

    content, status = server.forward_request_to_llama_cpp_worker(_chat(stream=False))

    assert status == 200
    assert content["choices"][0]["message"]["content"] == "hi"
    assert posted == [f"http://localhost:{PORT}/v1/chat/completions"]
    assert (manager.begin_calls, manager.end_calls, manager.busy[MODEL]) == (1, 1, 0)


def test_stream_proxy_releases_once_after_the_stream_ends(server, manager, monkeypatch):
    manager.add_loaded_worker(MODEL, PORT)
    monkeypatch.setattr(server.requests, "post",
                        lambda url, **kwargs: FakeLlamaServerResponse([b"data: one", b"data: two"]))

    response = server.forward_request_to_llama_cpp_worker(_chat(stream=True))

    assert manager.end_calls == 0
    assert list(response.response) == ["data: one\n", "data: two\n"]
    assert (manager.begin_calls, manager.end_calls, manager.busy[MODEL]) == (1, 1, 0)


@pytest.mark.parametrize("leaves", [False, True], ids=["read-to-the-end", "client-leaves"])
def test_stream_proxy_closes_the_upstream_before_the_release(server, manager, monkeypatch, leaves):
    """The proxy calls llama-server before the Response exists, so the generator must close the answer,
    also if the client leaves (GeneratorExit)."""
    manager.add_loaded_worker(MODEL, PORT)
    answer = FakeLlamaServerResponse([b"data: one", b"data: two"])
    monkeypatch.setattr(server.requests, "post", lambda url, **kwargs: answer)
    closed_at_release = []
    monkeypatch.setattr(manager, "end_request", lambda model_name: closed_at_release.append(answer.closed))

    stream = server.forward_request_to_llama_cpp_worker(_chat(stream=True)).response
    assert next(stream) == "data: one\n"
    assert (answer.closed, closed_at_release) == (0, [])
    if leaves:
        stream.close()
    else:
        assert list(stream) == ["data: two\n"]

    assert (answer.closed, closed_at_release) == (1, [1])


@pytest.mark.parametrize("path", ["/api/chat", "/v1/chat/completions"])
@pytest.mark.parametrize("stream", [False, True], ids=["non-stream", "stream"])
def test_connection_error_before_the_answer_is_500_and_releases_once(server, manager, monkeypatch, path, stream):
    manager.add_loaded_worker(MODEL, PORT)

    def refuse(url, **kwargs):
        raise server.requests.ConnectionError("connection refused")

    monkeypatch.setattr(server.requests, "post", refuse)

    with pytest.raises(server.ApiError) as info:
        server.forward_request_to_llama_cpp_worker(FakeRequest(path, {
            "model": MODEL, "stream": stream, "messages": [{"role": "user", "content": "hi"}]}))

    assert (info.value.status, info.value.message, info.value.type) == (500, INTERNAL_ERROR, "api_error")
    assert (manager.begin_calls, manager.end_calls, manager.busy[MODEL]) == (1, 1, 0)
