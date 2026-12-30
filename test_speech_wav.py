"""The speech code of Piper and MMS-TTS. The fakes stand for the packages of the board. The fake voice
runs phoneme_ids_to_audio once for a text that is not empty, as PiperVoice.synthesize of piper-tts does
for each sentence."""
import importlib
import io
import json
import os
import shutil
import sys
import types
import wave
from dataclasses import dataclass
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

AUDIO = Path(__file__).parent / "src" / "rkllama" / "api" / "models" / "audio"
VOICE_LENGTH_SCALE = 1.2


@dataclass
class FakeSynthesisConfig:
    speaker_id: int = None
    length_scale: float = None
    noise_scale: float = None
    noise_w_scale: float = None


class FakePiperVoice:
    def __init__(self, config, session, espeak_data_dir):
        self.config, self.session = config, session

    def synthesize(self, text, syn_config=None):
        if text:
            audio = self.phoneme_ids_to_audio([1, 2], syn_config)
            yield types.SimpleNamespace(sample_rate=22050, sample_width=2, sample_channels=1,
                                        audio_int16_bytes=audio.astype(np.int16).tobytes())


class FakePiperConfig:
    @staticmethod
    def from_dict(config):
        return types.SimpleNamespace(num_speakers=1, speaker_id_map={}, noise_scale=0.6, noise_w_scale=0.8, **config)


class FakeAudioSegment:
    """Reads a path or a file object, as AudioSegment of pydub."""

    def __init__(self, params, raw_data):
        self.params, self.raw_data = params, raw_data

    @classmethod
    def from_wav(cls, file):
        if hasattr(file, "seek"):
            file.seek(0)
        with wave.open(file, "rb") as wav:
            return cls(wav.getparams(), wav.readframes(wav.getnframes()))

    def export(self, out, format):
        assert format == "wav"
        with wave.open(out, "wb") as wav:
            wav.setparams(self.params)
            wav.writeframes(self.raw_data)


def _fake_soundfile_write(file, data, samplerate, format=None):
    if format is None and hasattr(file, "write"):
        raise TypeError("No format specified and unable to get format from file extension")
    with wave.open(file, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(samplerate)
        wav.writeframes(data.astype(np.int16).tobytes())


def _module(name, **attributes):
    module = types.ModuleType(name)
    module.__path__ = []
    vars(module).update(attributes)
    return module


@pytest.fixture
def load(monkeypatch):
    for module in [
        _module("onnxruntime", InferenceSession=object),
        _module("pydub", AudioSegment=FakeAudioSegment),
        _module("piper", PiperVoice=FakePiperVoice, SynthesisConfig=FakeSynthesisConfig, PiperConfig=FakePiperConfig),
        _module("piper.tashkeel", TashkeelDiacritizer=object),
        _module("piper.phonemize_espeak", ESPEAK_DATA_DIR=Path("espeak")),
        _module("rknnlite"),
        _module("rknnlite.api", RKNNLite=object),
        _module("rknnlite.api.rknn_lite", RKNNLite=object),
        _module("soundfile", write=_fake_soundfile_write),
        _module("torch"),
        _module("torch.nn"),
    ]:
        monkeypatch.setitem(sys.modules, module.__name__, module)

    # A package without the code of its __init__.py, so that the relative imports work
    package = _module("speech")
    package.__path__ = [str(AUDIO)]
    monkeypatch.setitem(sys.modules, "speech", package)
    yield lambda name: importlib.import_module(f"speech.{name}")
    for name in [name for name in sys.modules if name.startswith("speech.")]:
        del sys.modules[name]


@pytest.fixture
def piper(load, tmp_path):
    """A function that loads a voice. Its decoder gives this number of samples, and fails without a
    number. scales has the length scale of each run of the encoder."""
    def load_voice(samples=22050):
        folder = tmp_path / "voice"
        folder.mkdir()
        for name in ("encoder.onnx", "decoder.rknn"):
            (folder / name).touch()
        (folder / "piper.json").write_text(json.dumps({"length_scale": VOICE_LENGTH_SCALE}))

        scales = []

        def run(_, args):
            scales.append(float(args["scales"][1]))
            return np.zeros((1, 1, 4)), np.ones((1, 1, 4))

        def inference(inputs, data_format):
            if samples is None:
                raise RuntimeError("The decoder failed")
            return [np.arange(samples).reshape(1, 1, samples) % 1000 + 1]

        runtime = types.SimpleNamespace(get_tensor_attr=lambda index: types.SimpleNamespace(dims=[1, 1, 4]))
        decoder = types.SimpleNamespace(rknn_runtime=runtime, inference=inference)
        voice = load("piper").PiperVoiceRKNN.load(
            {str(folder / "encoder.onnx"): types.SimpleNamespace(run=run), str(folder / "decoder.rknn"): decoder},
            str(folder))
        return types.SimpleNamespace(voice=voice, folder=folder, scales=scales)
    return load_voice


@pytest.fixture
def mms(load, tmp_path, monkeypatch):
    folder = tmp_path / "mms"
    models = {}
    for part in ("encoder", "decoder"):
        (folder / part).mkdir(parents=True)
        path = folder / part / f"{part}.rknn"
        path.touch()
        runtime = types.SimpleNamespace(get_in_out_num=lambda: (0, 0),
                                        get_tensor_attr=lambda index, is_output: types.SimpleNamespace(dims=[1, 200]))
        models[str(path)] = types.SimpleNamespace(rknn_runtime=runtime)
    (folder / "mms_tts.json").write_text('{"a": 1}')
    cls = load("mms_tts").MMSTTSModelRKNN
    # Four frames of 256 samples
    monkeypatch.setattr(cls, "run_encoder", lambda self, *inputs: (None, None, None, None))
    monkeypatch.setattr(cls, "middle_process", lambda self, *inputs: (None, None, 4))
    monkeypatch.setattr(cls, "run_decoder", lambda self, *inputs: np.arange(2000).reshape(1, 2000))
    return types.SimpleNamespace(voice=cls(models, str(folder)), folder=folder)


def _samples(wav_bytes):
    with wave.open(io.BytesIO(wav_bytes)) as wav:
        return np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16).tolist()


@pytest.mark.parametrize("samples", [1024, 2048, 22050])
def test_piper_returns_all_samples_and_writes_no_file(piper, samples):
    model = piper(samples)
    # Without the folder, a file in it cannot be created
    shutil.rmtree(model.folder)

    audio, media_type = model.voice.generate_speech("Hi.", response_format="wav")

    assert media_type == "audio/wav"
    assert _samples(audio) == [index % 1000 + 1 for index in range(samples)]


def test_mms_tts_returns_all_samples_and_writes_no_file(mms):
    shutil.rmtree(mms.folder)

    audio, media_type = mms.voice.generate_speech("a")

    assert media_type == "audio/wav"
    assert _samples(audio) == list(range(1024))


@pytest.mark.parametrize("samples, text, response_format, errors", [
    # wave can raise its own error over the error of the decoder, because the header has no format yet
    pytest.param(None, "Hi.", "wav", (RuntimeError, wave.Error), id="decoder fails"),
    pytest.param(22050, "", "wav", wave.Error, id="no audio"),
    pytest.param(22050, "Hi.", "ogg", ValueError, id="unknown format"),
])
def test_an_error_leaves_no_file_in_the_folder_of_the_voice(piper, samples, text, response_format, errors):
    model = piper(samples)
    before = sorted(os.listdir(model.folder))

    with pytest.raises(errors):
        model.voice.generate_speech(text, response_format=response_format)

    assert sorted(os.listdir(model.folder)) == before


@pytest.mark.parametrize("speed, length_scale", [(None, 1.2), (1.0, 1.2), (2.0, 0.6), (0.5, 2.4)])
def test_speed_divides_the_length_scale_of_the_voice(piper, speed, length_scale):
    model = piper()
    model.voice.generate_speech("Hi.", response_format="wav", speed=speed)
    assert model.scales == pytest.approx([length_scale])
