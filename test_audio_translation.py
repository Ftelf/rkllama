"""The route /v1/audio/translations, stt.py, and the task token of whisper.py. The audio libraries and
rknnlite are stubs, because they are missing off-device."""
import configparser
import importlib.util

import pytest

from test_api_errors import assert_api_error
from test_gguf_proxy_busy import STT, _stub_module
from test_model_path_containment import manager, server, tree  # noqa: F401 (fixtures)
from test_model_path_containment_reads import _call, _rknn_request, rknn_handlers  # noqa: F401 (fixture)
from test_worker_pipe_guard import SRC

WHISPER_PY = SRC / "rkllama" / "api" / "models" / "audio" / "whisper.py"
PATH = "/v1/audio/translations"
ROUTE = "generate_translations_openai"


def test_the_route_gives_the_bytes_of_the_file_to_the_handler(server, monkeypatch, rknn_handlers):
    files = []
    monkeypatch.setattr(rknn_handlers["GenerateTranslationsEndpointHandler"], "handle_request",
                        classmethod(lambda cls, **kwargs: files.append(kwargs["file"])))
    _call(server, monkeypatch, ROUTE, _rknn_request(PATH, "audio"))
    assert files == [b"audio"]


def test_a_model_that_is_not_whisper_is_400_before_the_load(server, manager, monkeypatch, tree, rknn_handlers):
    (tree / "models" / "other").mkdir()
    (tree / "models" / "other" / "omniasr.txt").write_bytes(b"")
    with pytest.raises(server.ApiError) as info:
        _call(server, monkeypatch, ROUTE, _rknn_request(PATH, "library/other"))
    assert_api_error(info.value, 400, "Model 'other' cannot translate audio, only a Whisper model can",
                     "invalid_request_error", "model")
    assert manager.begin_calls == 0
    assert rknn_handlers["GenerateTranslationsEndpointHandler"].calls == []


@pytest.fixture
def stt(monkeypatch):
    """stt.py in a stub package, so that its relative import finds the stub of whisper.py."""
    for name in ("stt_pkg", "stt_pkg.models", "stt_pkg.models.audio"):
        _stub_module(monkeypatch, name).__path__ = []
    spec = importlib.util.spec_from_file_location("stt_pkg.stt", str(STT))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_translation_builds_the_whisper_model_with_its_runtime(stt, monkeypatch, tmp_path):
    class FakeWhisper:
        def __init__(self, model_runtime, model_path):
            self.built_with = (model_runtime, model_path)

        def get_translation(self, file, language):
            return self.built_with, file, language

    _stub_module(monkeypatch, "stt_pkg.models.audio.whisper", WhisperSTTModelRKNN=FakeWhisper)
    (tmp_path / "whisper.ini").write_bytes(b"")
    runtime = {"encoder.rknn": object()}
    assert stt.generate_translation(runtime, str(tmp_path), b"audio", "es") == ((runtime, str(tmp_path)), b"audio", "es")


def test_a_translation_of_a_model_that_is_not_whisper_names_the_cause(stt, tmp_path):
    (tmp_path / "omniasr.txt").write_bytes(b"")
    with pytest.raises(ValueError, match="Not a Whisper model"):
        stt.generate_translation({}, str(tmp_path), b"audio", "es")


# From the tokenizer.json of openai/whisper-large-v3-turbo
TURBO_IDS = {"<|es|>": 50262, "<|yue|>": 50358, "<|translate|>": 50359, "<|transcribe|>": 50360}
UNKNOWN_ID = 50257


class TurboTokenizer:
    unk_token_id = UNKNOWN_ID

    def convert_tokens_to_ids(self, token):
        return TURBO_IDS.get(token, UNKNOWN_ID)


@pytest.fixture
def instructions_of(monkeypatch):
    """The instructions that a method of the Whisper model gives to the decoder."""
    for name, attrs in {"numpy": {"ndarray": object}, "whisper": {}, "webrtcvad": {},
                        "transformers": {"WhisperTokenizerFast": None}, "rknnlite": {},
                        "rknnlite.api": {"RKNNLite": None}}.items():
        _stub_module(monkeypatch, name, **attrs)
    _stub_module(monkeypatch, "_test_api.models.audio.model_files", loaded_model=None)
    _stub_module(monkeypatch, "_test_api.audio_input", load_mono=None)
    spec = importlib.util.spec_from_file_location("_test_api.models.audio.whisper", str(WHISPER_PY))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def run(method, language, instructions="", ini_language=""):
        model = module.WhisperSTTModelRKNN.__new__(module.WhisperSTTModelRKNN)
        model.tokenizer = TurboTokenizer()
        model.configuration = configparser.ConfigParser()
        # The task ids of the published whisper.ini, which are those of whisper-base
        model.configuration["DEFAULT"] = {"START_TOKEN_ID": "50258", "TRANSLATE_TOKEN_ID": "50358",
                                          "TRANSCRIBE_TOKEN_ID": "50359", "LANGUAGE": ini_language,
                                          "INSTRUCTIONS": instructions}
        model.transcribe = lambda given, file: given
        return getattr(model, method)(b"audio", language)

    return run


@pytest.mark.parametrize("method, task", [("get_translation", "<|translate|>"), ("get_transcription", "<|transcribe|>")])
def test_the_task_token_comes_from_the_tokenizer_and_not_from_whisper_ini(instructions_of, method, task):
    assert instructions_of(method, "es") == [50258, TURBO_IDS["<|es|>"], TURBO_IDS[task]]
    assert instructions_of(method, None) == [50258, TURBO_IDS[task]]


@pytest.mark.parametrize("method", ["get_translation", "get_transcription"])
def test_instructions_of_whisper_ini_replace_the_task_token(instructions_of, method):
    assert instructions_of(method, "es", "[50258, 7]") == [50258, 7]
    assert instructions_of(method, "zz", "[50258, 7]") == [50258, 7]


def test_a_language_without_a_token_is_an_error_that_names_its_source(instructions_of):
    assert instructions_of("get_transcription", None, ini_language="ES")[1] == TURBO_IDS["<|es|>"]
    assert instructions_of("get_transcription", "yue", ini_language="es")[1] == TURBO_IDS["<|yue|>"]
    for language, ini_language, value, source in ((None, "english", "english", "LANGUAGE in whisper.ini"),
                                                  ("zz", "es", "zz", "the request")):
        with pytest.raises(ValueError) as info:
            instructions_of("get_transcription", language, ini_language=ini_language)
        assert str(info.value) == f"The model has no token for the language '{value}' of {source}"
