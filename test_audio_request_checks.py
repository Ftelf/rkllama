"""The checks of the audio routes that refuse a request before the load of the model."""
import json

import pytest

from test_api_errors import assert_api_error
from test_gguf_proxy_busy import flask_answer
from test_model_path_containment import manager, server, tree  # noqa: F401 (fixtures)
from test_model_path_containment_reads import FakeRequest, _call, _rknn_request, rknn_handlers  # noqa: F401 (fixture)

SPEECH = "/v1/audio/speech"
TRANSCRIPTIONS = "/v1/audio/transcriptions"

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
    """Sends a speech request and returns the arguments that the handler gets."""
    given = []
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


def test_a_null_speech_field_counts_as_not_sent(speech):
    defaults = {"model_name": "audio", "input": "x", "voice": None, "response_format": "mp3",
                "stream_format": "audio", "speed": None}
    assert speech(input="x") == defaults
    assert speech(input="x", voice=None, response_format=None, stream_format=None, speed=None) == defaults


def test_a_valid_speech_field_reaches_the_handler_unchanged(speech):
    for field, values in {"input": ["\u00e9" * 4096], "voice": ["alloy", ""], "speed": [0.25, 1, 4],
                          "response_format": ["mp3", "opus", "aac", "flac", "wav", "pcm"],
                          "stream_format": ["audio"]}.items():
        for value in values:
            assert speech(**{"input": "x", field: value})[field] == value


def _transcription(server, monkeypatch, model, stream):
    monkeypatch.setattr(server, "strtobool", {"true": True, "false": False}.__getitem__)
    request = _rknn_request(TRANSCRIPTIONS, model)
    request.form["stream"] = stream
    return _call(server, monkeypatch, "generate_transcriptions_openai", request)


def test_a_streamed_transcription_is_400_before_the_load(server, manager, monkeypatch, rknn_handlers):
    with pytest.raises(server.ApiError) as info:
        _transcription(server, monkeypatch, "audio", "true")
    assert_api_error(info.value, 400, "Streaming not supported yet for audio transcription", "invalid_request_error", "stream")
    assert manager.begin_calls == 0
    assert _transcription(server, monkeypatch, "audio", "false") == "handled"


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


@pytest.mark.parametrize("route, path", [("generate_transcriptions_openai", TRANSCRIPTIONS),
                                         ("generate_translations_openai", "/v1/audio/translations")])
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
