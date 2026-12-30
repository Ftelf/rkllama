"""The checks of the audio routes that refuse a request before the load of the model."""
import json

import pytest

from test_api_errors import assert_api_error
from test_gguf_proxy_busy import _stub_module, flask_answer
from test_model_path_containment import manager, server, tree  # noqa: F401 (fixtures)
from test_model_path_containment_reads import FakeRequest, _call, _rknn_request, rknn_handlers  # noqa: F401 (fixture)
from test_tool_calls import _server_utils

SPEECH = "/v1/audio/speech"
TRANSCRIPTIONS = "/v1/audio/transcriptions"
AUDIO_TEXT_ROUTES = {
    "generate_transcriptions_openai": (TRANSCRIPTIONS, "GenerateTranscriptionsEndpointHandler"),
    "generate_translations_openai": ("/v1/audio/translations", "GenerateTranslationsEndpointHandler"),
}

INPUT = "input must be a string of 1 to 4096 characters"
VOICE = "voice must be a string"
RESPONSE_FORMAT = "response_format must be one of mp3, opus, aac, flac, wav, pcm"
SPEED = "speed must be a number from 0.25 to 4.0"
SSE = "Streaming not supported yet for audio generation"
BAD_SPEECH_FIELDS = [
    ("input", [None, 5, ["x"], "", "x" * 4097], INPUT),
    ("voice", [{"id": "voice_1234"}, 5, False], VOICE),
    ("response_format", ["ogg", "", "MP3", 5, ["mp3"]], RESPONSE_FORMAT),
    ("speed", ["2", True, False, 0, -1, 0.24, 4.01, float("nan"), [1]], SPEED),
    ("stream_format", ["sse"], SSE),
    ("stream_format", ["", "SSE", 5, ["audio"]], "stream_format must be audio"),
]


@pytest.fixture
def speech(server, monkeypatch, rknn_handlers):
    """Sends a speech request on a server with ffmpeg and returns the arguments that the handler gets."""
    given = []
    monkeypatch.setattr(server.shutil, "which", {"ffmpeg": "/usr/bin/ffmpeg"}.get)
    monkeypatch.setattr(rknn_handlers["GenerateSpeechEndpointHandler"], "handle_request",
                        classmethod(lambda cls, **kwargs: given.append(kwargs)))

    def send(**fields):
        _call(server, monkeypatch, "generate_speech_openai", FakeRequest(SPEECH, {"model": "audio", **fields}))
        return given.pop()

    return send


def test_a_wrong_speech_field_is_400_before_the_load(server, manager, speech):
    with pytest.raises(server.ApiError) as info:
        speech()
    assert_api_error(info.value, 400, INPUT, "invalid_request_error", "input")
    for field, values, message in BAD_SPEECH_FIELDS:
        for value in values:
            with pytest.raises(server.ApiError) as info:
                speech(**{"input": "x", field: value})
            assert_api_error(info.value, 400, message, "invalid_request_error", field)
    assert manager.begin_calls == 0


def _assert_null_speech_fields_get_the_defaults(speech, tree, voice_files, response_format):
    for voice_file in voice_files:
        (tree / "models" / "audio" / voice_file).write_bytes(b"")
    defaults = {"model_name": "audio", "input": "x", "voice": None, "response_format": response_format,
                "stream_format": "audio", "speed": None}
    assert speech(input="x") == defaults
    assert speech(input="x", voice=None, response_format=None, stream_format=None, speed=None) == defaults


def test_a_null_speech_field_counts_as_not_sent(speech, tree):
    _assert_null_speech_fields_get_the_defaults(speech, tree, ["piper.json"], "mp3")


@pytest.mark.parametrize("voice_files", [["mms_tts.json"], ["mms_tts.json", "piper.json"], []])
def test_the_default_format_of_a_voice_that_is_not_piper_is_wav(speech, tree, voice_files):
    _assert_null_speech_fields_get_the_defaults(speech, tree, voice_files, "wav")


def test_a_format_that_needs_ffmpeg_is_400_before_the_load_on_a_server_without_it(server, manager, monkeypatch,
                                                                                  speech, tree):
    monkeypatch.setattr(server.shutil, "which", {}.get)
    for value in ("wav", "pcm", None):
        speech(input="x", response_format=value)
    begin_calls = manager.begin_calls

    # The default of a Piper voice is mp3
    (tree / "models" / "audio" / "piper.json").write_bytes(b"")
    for value, name in (("mp3", "mp3"), ("opus", "opus"), ("aac", "aac"), ("flac", "flac"), (None, "mp3")):
        assert_api_error(_refused(server, lambda: speech(input="x", response_format=value)), 400,
                         f'response_format "{name}" needs the program ffmpeg, which the server does not have, '
                         "use wav or pcm", "invalid_request_error", "response_format")
    assert manager.begin_calls == begin_calls


def test_a_valid_speech_field_reaches_the_handler_unchanged(speech):
    for field, values in {"input": ["\u00e9" * 4096], "voice": ["alloy", ""], "speed": [0.25, 1, 4],
                          "response_format": ["mp3", "opus", "aac", "flac", "wav", "pcm"],
                          "stream_format": ["audio"]}.items():
        for value in values:
            assert speech(**{"input": "x", field: value})[field] == value


def _transcription(server, monkeypatch, model, stream, **fields):
    monkeypatch.setattr(server, "strtobool", {"true": True, "false": False}.__getitem__)
    request = _rknn_request(TRANSCRIPTIONS, model)
    request.form.update(fields, stream=stream)
    return _call(server, monkeypatch, "generate_transcriptions_openai", request)


def test_a_streamed_transcription_is_400_before_the_load(server, manager, monkeypatch, rknn_handlers):
    with pytest.raises(server.ApiError) as info:
        _transcription(server, monkeypatch, "audio", "true", response_format="srt")
    assert_api_error(info.value, 400, "Streaming not supported yet for audio transcription", "invalid_request_error", "stream")
    assert manager.begin_calls == 0
    assert _transcription(server, monkeypatch, "audio", "false") == "handled"


@pytest.fixture
def audio_text(server, monkeypatch, rknn_handlers):
    """Sends a transcription or translation form and returns the arguments that the handler gets."""
    given = []
    for _, handler in AUDIO_TEXT_ROUTES.values():
        monkeypatch.setattr(rknn_handlers[handler], "handle_request",
                            classmethod(lambda cls, **kwargs: given.append(kwargs)))

    def send(route, model="audio", **fields):
        request = _rknn_request(AUDIO_TEXT_ROUTES[route][0], model)
        request.form.update(fields)
        _call(server, monkeypatch, route, request)
        return given.pop()

    return send


@pytest.fixture
def whisper_languages(monkeypatch):
    """A part of the tables of transformers."""
    _stub_module(monkeypatch, "transformers.models.whisper.tokenization_whisper",
                 LANGUAGES={"en": "english", "fr": "french", "jw": "javanese", "no": "norwegian", "yue": "cantonese"},
                 TO_LANGUAGE_CODE={"english": "en", "french": "fr", "javanese": "jw", "cantonese": "yue"})


def _refused(server, send):
    with pytest.raises(server.ApiError) as info:
        send()
    return info.value


def test_a_response_format_other_than_json_and_text_is_400_before_the_load(server, manager, audio_text, tree):
    for route in AUDIO_TEXT_ROUTES:
        for value in ("verbose_json", "srt", "vtt", "diarized_json", "null", "JSON", "x"):
            assert_api_error(_refused(server, lambda: audio_text(route, response_format=value)), 400,
                             f'response_format "{value}" is not supported, use json or text',
                             "invalid_request_error", "response_format")
    (tree / "models" / "other").mkdir()
    error = _refused(server, lambda: audio_text("generate_translations_openai", model="other", response_format="srt"))
    assert error.param == "model"
    assert manager.begin_calls == 0


def test_the_handler_gets_the_response_format_and_json_by_default(audio_text):
    for route in AUDIO_TEXT_ROUTES:
        assert audio_text(route)["response_format"] == "json"
        for value, given in (("", "json"), ("json", "json"), ("text", "text")):
            assert audio_text(route, response_format=value)["response_format"] == given


def test_the_answer_is_json_with_only_the_text_or_the_plain_text(monkeypatch):
    server_utils = _server_utils(monkeypatch, [])
    for handler, task in (("GenerateTranscriptionsEndpointHandler", "generate_transcription"),
                          ("GenerateTranslationsEndpointHandler", "generate_translation")):
        languages = []

        def run_task(model_name, model_dir, file, language, response_format):
            languages.append(language)
            return "Hall\u00e5!"

        monkeypatch.setattr(server_utils.variables.worker_manager_rkllm, task, run_task, raising=False)

        def answer(response_format):
            return getattr(server_utils, handler).handle_request(
                model_name="audio", file=b"audio", language="fr", response_format=response_format)

        assert answer("json") == {"text": "Hall\u00e5!"}
        plain = answer("text")
        assert (plain.response, plain.mimetype) == ("Hall\u00e5!", "text/plain")
        assert languages == ["fr", "fr"]


def test_a_known_language_reaches_the_handler_as_its_whisper_code(audio_text, whisper_languages):
    for route in AUDIO_TEXT_ROUTES:
        for code, values in {"fr": ["fr", "FR", "French", " french ", "fr-CA"], "jw": ["jv", "jv-ID", "jw", "Javanese"],
                             "no": ["nb", "nb-NO", "no"], "yue": ["yue"]}.items():
            for value in values:
                assert audio_text(route, language=value)["language"] == code
        assert not audio_text(route)["language"]
        assert not audio_text(route, language="")["language"]


def test_a_language_that_whisper_does_not_know_is_400_before_the_load(server, manager, audio_text, whisper_languages):
    for route in AUDIO_TEXT_ROUTES:
        for value in ("zz", "not a language", "zu", "null", " "):
            assert_api_error(_refused(server, lambda: audio_text(route, language=value)), 400,
                             f'unsupported language "{value}", use an ISO 639-1 code such as "en"',
                             "invalid_request_error", "language")
        error = _refused(server, lambda: audio_text(route, response_format="srt", language="zz"))
        assert error.param == "response_format"
        assert _refused(server, lambda: audio_text(route, language="zz", to_language="zz")).param == "language"
        error = _refused(server, lambda: audio_text(route, model="missing", language="zz", to_language="zz"))
        assert_api_error(error, 404, "model 'missing' not found", "not_found_error", None)
    assert manager.begin_calls == 0


def test_a_model_that_is_not_whisper_takes_any_language(audio_text, tree):
    (tree / "models" / "omni").mkdir()
    (tree / "models" / "omni" / "omniasr.txt").write_bytes(b"")
    assert audio_text("generate_transcriptions_openai", model="omni", language="zz")["language"] == "zz"


def test_to_language_is_only_for_translations_to_english(server, manager, audio_text, whisper_languages):
    for value in ("fr", "zz"):
        assert_api_error(_refused(server, lambda: audio_text("generate_translations_openai", to_language=value)), 400,
                         f'unsupported to_language "{value}", a Whisper model translates only to English',
                         "invalid_request_error", "to_language")
    assert_api_error(_refused(server, lambda: audio_text("generate_transcriptions_openai", to_language="en")), 400,
                     "to_language is only supported for translations", "invalid_request_error", "to_language")
    assert manager.begin_calls == 0
    for value in ("", "en", "EN", "en-US", "English"):
        audio_text("generate_translations_openai", to_language=value)
    audio_text("generate_transcriptions_openai", to_language="")


def test_a_wrong_model_is_named_before_a_wrong_field(server, manager, monkeypatch, speech):
    for model, status, message, error_type, param in (
            ("missing", 404, "model 'missing' not found", "not_found_error", None),
            ("good", 400, '"good" does not support {}', "invalid_request_error", "model")):
        for task, send in (("speech", lambda: speech(model=model, stream_format="sse")),
                           ("audio input", lambda: _transcription(server, monkeypatch, model, "true"))):
            with pytest.raises(server.ApiError) as info:
                send()
            assert_api_error(info.value, status, message.format(task), error_type, param)
    assert manager.begin_calls == 0


class FormError(Exception):
    """The attributes of an HTTPException of Werkzeug."""

    def __init__(self, code, description):
        super().__init__()
        self.code = code
        self.description = description


@pytest.mark.parametrize("route, path", [(route, path) for route, (path, _) in AUDIO_TEXT_ROUTES.items()])
def test_only_a_4xx_of_werkzeug_with_a_text_keeps_its_status(server, manager, monkeypatch, caplog, route, path):
    class Request:
        @property
        def form(self):
            raise self.error

    request = Request()
    request.path = path
    for code, description, kept in ((400, "text", True), (413, "text", True), (499, "text", True),
                                    (399, "text", False), (500, "text", False), (413, None, False)):
        caplog.clear()
        request.error = FormError(code, description)
        response, status = flask_answer(server, lambda: _call(server, monkeypatch, route, request))
        message = description if kept else server.INTERNAL_ERROR_MESSAGE
        error_type = "invalid_request_error" if code == 400 else "api_error"
        assert (status, json.loads(response.response)) == (code if kept else 500, {"error": {
            "message": message, "type": error_type, "param": None, "code": None}})
        assert [record.getMessage() for record in caplog.records] == ([] if kept else [f"Error in {route}"])
    assert manager.begin_calls == 0
