"""The files that the audio models read from their folder, and the errors for a missing or broken one. The
audio libraries and rknnlite are stubs, because they are missing off-device."""
import importlib
import os
import sys
import types

import pytest

from test_gguf_proxy_busy import _stub_module
from test_worker_pipe_guard import SRC

API = SRC / "rkllama" / "api"
STUBS = {
    "numpy": {"ndarray": object}, "onnxruntime": {"InferenceSession": object}, "pydub": {"AudioSegment": None},
    "piper": {"PiperVoice": object, "SynthesisConfig": object, "PiperConfig": None}, "soundfile": {}, "soxr": {},
    "piper.tashkeel": {"TashkeelDiacritizer": object}, "piper.phonemize_espeak": {"ESPEAK_DATA_DIR": "espeak"},
    "rknnlite": {}, "rknnlite.api": {"RKNNLite": object}, "rknnlite.api.rknn_lite": {"RKNNLite": object},
    "torch": {}, "torch.nn": {}, "transformers": {"WhisperTokenizerFast": None}, "webrtcvad": {}, "whisper": {}}

OMNIASR = {"model.rknn": "", "omniasr.txt": "0\na 1\n"}
PIPER = {"encoder.onnx": "", "decoder.rknn": "", "piper.json": '{"audio": 1}'}
MMS_TTS = {"encoder/e.rknn": "", "decoder/d.rknn": "", "mms_tts.json": '{"a": 1}'}
WHISPER = {"encoder/e.rknn": "", "decoder/d.rknn": "", "decoder_with_past/p.rknn": "", "whisper.ini": ""}


@pytest.fixture
def run(monkeypatch, tmp_path):
    """Writes the files of a model and sends a request to it. Returns the files that the model read."""
    for name, attrs in STUBS.items():
        _stub_module(monkeypatch, name, **attrs)
    # The packages of rkllama without the code of their __init__.py
    for name, folder in {"audio_api": API, "audio_api.models": API / "models",
                         "audio_api.models.audio": API / "models" / "audio"}.items():
        _stub_module(monkeypatch, name, __path__=[str(folder)])
    listdir = os.listdir
    monkeypatch.setattr(os, "listdir", lambda path: sorted(listdir(path)))
    seen = {}

    def send(files):
        for name, content in files.items():
            (tmp_path / name).parent.mkdir(exist_ok=True)
            (tmp_path / name).write_bytes(content if isinstance(content, bytes) else content.encode())
        models = {str(tmp_path / name): name for name in files if name.endswith((".rknn", ".onnx"))}
        if not {"mms_tts.json", "piper.json", "decoder.rknn"} & set(files):
            omniasr = importlib.import_module("audio_api.models.audio.omniasr").OmniCtcSTTModelRKNN
            monkeypatch.setattr(omniasr, "get_transcription",
                                lambda self, *args: seen.update(model=self.model_rknn, tokens=self.tokens))
            importlib.import_module("audio_api.stt").generate_transcription(models, str(tmp_path), b"", None)
        else:
            piper = importlib.import_module("audio_api.models.audio.piper")

            def from_dict(config):
                return types.SimpleNamespace(audio=config["audio"])

            monkeypatch.setattr(piper, "PiperConfig", types.SimpleNamespace(from_dict=from_dict))
            monkeypatch.setattr(piper.PiperVoiceRKNN, "__init__", lambda self, **kwargs: seen.update(kwargs))
            monkeypatch.setattr(piper.PiperVoiceRKNN, "generate_speech", lambda self, *args: None)
            importlib.import_module("audio_api.tts").generate_speech(models, str(tmp_path), "a", None, None, None, None)
        return seen
    yield send
    for name in [name for name in sys.modules if name.startswith("audio_api.")]:
        del sys.modules[name]


def test_omniasr_reads_only_omniasr_txt(run):
    assert run({"a.txt": "0\nb 1\n", **OMNIASR}) == {"model": "model.rknn", "tokens": {0: " ", 1: "a"}}


def test_piper_reads_only_piper_json(run):
    seen = run({"a.json": '{"audio": 2}', **PIPER})
    assert (seen["session"], seen["session_rknn"], seen["config"].audio) == ("encoder.onnx", "decoder.rknn", 1)


@pytest.mark.parametrize("files, without, error", [
    pytest.param({**OMNIASR, "a.txt": "a 1"}, "omniasr.txt", "Cannot read {}/omniasr.txt: FileNotFoundError", id="omniasr-missing"),
    pytest.param({**OMNIASR, "omniasr.txt": "a b 1"}, None, "Cannot read {}/omniasr.txt: ValueError", id="omniasr-broken"),
    pytest.param({**OMNIASR, "omniasr.txt": b"\xff 1"}, None, "Cannot read {}/omniasr.txt: UnicodeDecodeError", id="omniasr-not-utf-8"),
    pytest.param({**OMNIASR, "omniasr.txt": ""}, None, "Cannot read {}/omniasr.txt: ValueError: no tokens", id="omniasr-empty"),
    pytest.param(OMNIASR, "model.rknn", "No .rknn file in {}", id="omniasr-model"),
    pytest.param({**PIPER, "piper.json": "{"}, None, "Cannot read {}/piper.json: JSONDecodeError", id="piper-broken"),
    pytest.param({**PIPER, "piper.json": "{}"}, None, "Cannot read {}/piper.json: KeyError: 'audio'", id="piper-other-json"),
    pytest.param({**PIPER, "config.json": "{}"}, "piper.json", "No piper.json and no mms_tts.json in {}", id="piper-or-mms-tts-missing"),
    pytest.param(PIPER, "encoder.onnx", "No .onnx file in {}", id="piper-encoder"),
    pytest.param({**PIPER, "DECODER.RKNN": ""}, "decoder.rknn", "No .rknn file in {}", id="piper-decoder"),
    pytest.param({**MMS_TTS, "mms_tts.json": "{"}, None, "Cannot read {}/mms_tts.json: JSONDecodeError", id="mms-tts-broken"),
    pytest.param({**MMS_TTS, "mms_tts.json": "{}"}, None, "Cannot read {}/mms_tts.json: ValueError: no vocabulary", id="mms-tts-empty"),
    pytest.param({**MMS_TTS, "mms_tts.json": "[1]"}, None, "Cannot read {}/mms_tts.json: ValueError: no vocabulary", id="mms-tts-no-object"),
    pytest.param(MMS_TTS, "encoder/e.rknn", "No .rknn file in {}/encoder", id="mms-tts-encoder"),
    pytest.param(MMS_TTS, "decoder/d.rknn", "No .rknn file in {}/decoder", id="mms-tts-decoder"),
    pytest.param(WHISPER, "encoder/e.rknn", "No .rknn file in {}/encoder", id="whisper-encoder"),
    pytest.param(WHISPER, "decoder/d.rknn", "No .rknn file in {}/decoder", id="whisper-decoder"),
    pytest.param(WHISPER, "decoder_with_past/p.rknn", "No .rknn file in {}/decoder_with_past", id="whisper-decoder-with-past"),
])
def test_a_missing_or_broken_file_is_named_in_the_error(run, tmp_path, capsys, files, without, error):
    if without:
        (tmp_path / without).parent.mkdir(exist_ok=True)
    with pytest.raises((FileNotFoundError, ValueError)) as info:
        run({name: content for name, content in files.items() if name != without})
    # The worker writes the text of the error into the log
    assert str(info.value).startswith(error.format(tmp_path))
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("module, name, parts", [
    ("whisper", "WhisperSTTModelRKNN", ["encoder", "decoder", "decoder_with_past"]),
    ("mms_tts", "MMSTTSModelRKNN", ["encoder", "decoder"])])
def test_each_part_is_read_from_its_place_in_the_folder(run, monkeypatch, tmp_path, module, name, parts):
    loaded = importlib.import_module(f"audio_api.models.audio.{module}")
    model_class = getattr(loaded, name)
    monkeypatch.setattr(model_class, "load_inputs_outputs_from_rknn_models", lambda self: None)
    if module == "whisper":
        monkeypatch.setattr(loaded, "WhisperTokenizerFast", types.SimpleNamespace(from_pretrained=lambda path: path))
    (tmp_path / "mms_tts.json").write_text('{"a": 1}')
    (tmp_path / "whisper.ini").write_text("[vad]\nmode = 2\n")
    for part in parts:
        (tmp_path / part).mkdir()
        (tmp_path / part / "m.rknn").write_text("")

    model = model_class({str(tmp_path / part / "m.rknn"): part for part in parts}, str(tmp_path))

    assert [getattr(model, f"{part}_rknn") for part in parts] == parts
    if module == "whisper":
        assert (model.tokenizer, model.configuration.get("vad", "mode")) == (str(tmp_path / "tokenizer"), "2")
