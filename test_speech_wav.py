"""The speech code of Piper and MMS-TTS. The fakes stand for the packages of the board. The fake voice
runs phoneme_ids_to_audio once for a text that is not empty, as PiperVoice.synthesize of piper-tts does
for each sentence."""
import importlib
import io
import json
import logging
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
VOCAB = "abcdefghijklmnopqrstuvwxyz '."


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
    """Reads a path or a file object, as AudioSegment of pydub. The data of a format of ffmpeg starts with
    the name of the format."""

    def __init__(self, params, raw_data):
        self.params, self.raw_data = params, raw_data

    @classmethod
    def from_wav(cls, file):
        if hasattr(file, "seek"):
            file.seek(0)
        with wave.open(file, "rb") as wav:
            return cls(wav.getparams(), wav.readframes(wav.getnframes()))

    def set_frame_rate(self, rate):
        samples = np.frombuffer(self.raw_data, dtype=np.int16)
        index = np.arange(len(samples) * rate // self.params.framerate) * self.params.framerate // rate
        return FakeAudioSegment(self.params._replace(framerate=rate), samples[index].tobytes())

    def export(self, out, format):
        if format != "wav":
            out.write(format.encode() + self.raw_data)
            return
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


class FakeMMSTTS:
    """An encoder of 200 ids and a decoder of 400 frames. duration is the number of frames that the encoder
    predicts for each id at speed 1, or a list of them. pieces has the text of each run of the decoder, and
    alignment the index of the id of each frame in the last run. Each run of the decoder writes into the same
    buffer."""

    def __init__(self):
        self.duration, self.pieces, self.alignment = 1.9, [], None
        self.buffer = np.zeros((1, 400 * 256), np.int16)

    def encoder(self, inputs):
        ids, mask = inputs
        assert ids.shape == mask.shape == (1, 200)
        mask = mask[None].astype(np.float32)
        return np.log(np.resize(self.duration, (1, 1, 200))).astype(np.float32), mask, ids, None

    def decoder(self, inputs):
        attn, mask, ids, _ = inputs
        assert (attn.shape, mask.shape) == ((1, 1, 400, 200), (1, 1, 400))
        frames = int(mask.sum())
        assert attn.sum() == frames and attn[0, 0, :frames].any(axis=1).all()
        spoken = ids[0][attn[0, 0].any(axis=0)]
        self.pieces.append("".join(VOCAB[id - 1] for id in spoken if id))
        self.alignment = attn[0, 0, :frames].argmax(axis=1).tolist()
        self.buffer[0] = np.arange(400 * 256) % 1000 + len(self.pieces)
        return [self.buffer]


@pytest.fixture
def mms(load, tmp_path):
    folder = tmp_path / "mms"
    fake = FakeMMSTTS()
    models = {}
    for part in ("encoder", "decoder"):
        (folder / part).mkdir(parents=True)
        path = folder / part / f"{part}.rknn"
        path.touch()
        runtime = types.SimpleNamespace(get_in_out_num=lambda: (0, 0),
                                        get_tensor_attr=lambda index, is_output: types.SimpleNamespace(dims=[1, 200]))
        models[str(path)] = types.SimpleNamespace(rknn_runtime=runtime, inference=getattr(fake, part))
    (folder / "mms_tts.json").write_text(json.dumps({char: id for id, char in enumerate(VOCAB, start=1)}))
    fake.voice, fake.folder = load("mms_tts").MMSTTSModelRKNN(models, str(folder)), folder
    return fake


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

    audio, media_type = mms.voice.generate_speech("a", response_format="wav")

    assert media_type == "audio/wav"
    # Three ids of two frames of 256 samples
    assert _samples(audio) == [index % 1000 + 1 for index in range(3 * 2 * 256)]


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


LONG_TEXTS = {
    "sentences": "the bell rang at noon. they looked up from their nets. ",
    "no spaces": "thebellrangatnoon.theylookedupfromtheirnets.",
    "one word": "thebellrangatnoontheylookedupfromtheirnets",
}


@pytest.mark.parametrize("speed, frames_per_id", [(1, 2), (0.25, 8)])
@pytest.mark.parametrize("text", LONG_TEXTS.values(), ids=LONG_TEXTS)
def test_mms_tts_speaks_all_of_a_long_text(mms, text, speed, frames_per_id):
    text = (text * 100)[:4096]

    audio = mms.voice.speak(text, speed)

    assert "".join(mms.pieces) == text
    assert [(len(samples), samples[0]) for samples in audio] == [
        ((2 * len(piece) + 1) * frames_per_id * 256, number) for number, piece in enumerate(mms.pieces, start=1)]


def test_mms_tts_joins_the_audio_of_all_pieces(mms):
    text = "the bell rang at noon. " * 10

    # The arguments by position, as rkllama.api.tts passes them
    audio, _ = mms.voice.generate_speech(text, None, "wav", "audio", 0.5)

    assert "".join(mms.pieces) == text and len(mms.pieces) > 1
    assert _samples(audio) == [index % 1000 + number for number, piece in enumerate(mms.pieces, start=1)
                               for index in range((2 * len(piece) + 1) * 4 * 256)]


@pytest.mark.parametrize("speed, alignment", [(1, [0, 1, 1, 2, 2, 2]), (0.5, [0, 1, 1, 1, 2, 2, 2, 2, 2]),
                                              (2, [0, 1, 2, 2])])
def test_each_id_gets_its_duration_rounded_up(mms, speed, alignment):
    mms.duration = [0.3, 1.2, 2.4]
    mms.voice.generate_speech("a", response_format="wav", speed=speed)
    assert mms.alignment == alignment


@pytest.mark.parametrize("text, spoken", [
    pytest.param("word " * 30 + "end\n\n", "word " * 30 + "end", id="line breaks at the end"),
    pytest.param("\n" + "word " * 30, "word " * 30, id="line break at the start"),
    pytest.param("a" * 150 + ". 4242", "a" * 150 + ". ", id="no known letter"),
])
def test_a_piece_without_a_letter_or_another_known_sign_is_not_spoken(mms, text, spoken):
    mms.voice.generate_speech(text, response_format="wav")
    assert "".join(mms.pieces).strip() == spoken.strip()
    assert all(piece.strip() for piece in mms.pieces)


def test_a_lower_speed_of_mms_tts_gives_longer_speech(mms):
    mms.duration = 3.9
    lengths, runs = [], []
    for speed in (0.25, 0.5, 1, 2, 4):
        mms.pieces.clear()
        audio, _ = mms.voice.generate_speech("the bell rang at noon", response_format="wav", speed=speed)
        lengths.append(len(audio))
        runs.append(len(mms.pieces))
    assert lengths == sorted(set(lengths), reverse=True)
    assert runs[0] > 1 and runs[1:] == [1, 1, 1, 1]


@pytest.mark.parametrize("text, first", [
    pytest.param("One. Two three four. Five six.", "One. Two three four. ", id="sentence next to the middle"),
    pytest.param("Go. One two three four", "Go. ", id="sentence before space"),
    pytest.param("\u4f60\u597d\u3002\u4f60\u597d\u5417\u4f60\u597d\u5417", "\u4f60\u597d\u3002", id="sentence without a space"),
    pytest.param("Go! One two three four", "Go! ", id="exclamation mark"),
    pytest.param("Go? One two three four", "Go? ", id="question mark"),
    pytest.param("one two\nthree four five six", "one two\n", id="line break before space"),
    pytest.param("pi is 3.14159265358979", "pi is ", id="a point in a number is no end"),
    pytest.param("abcdefgh", "abcd", id="middle"),
    pytest.param("a     ", "a  ", id="only a space at the end"),
])
def test_a_long_text_is_cut_at_a_sentence_then_at_a_space_then_in_the_middle(load, text, first):
    assert text[:load("mms_tts").best_cut(text)] == first


def test_one_character_that_does_not_fit_is_an_error(mms):
    mms.duration = 1000
    with pytest.raises(ValueError, match="does not fit"):
        mms.voice.generate_speech("ab", response_format="wav")
    assert mms.pieces == []


def test_mms_tts_speaks_a_line_break_as_a_space(mms):
    mms.voice.generate_speech("One\ntwo\tthree", response_format="wav")
    assert mms.pieces == ["one two three"]


def test_mms_tts_warns_once_with_the_number_of_dropped_letters_and_digits(mms, caplog):
    mms.voice.generate_speech("Room 42, caf\u00e9! " * 40, response_format="wav")
    assert len(mms.pieces) > 1
    assert [(record.levelname, record.getMessage()) for record in caplog.records if record.levelno >= logging.WARNING] == [
        ("WARNING", "120 letters or digits of the text are not in the vocabulary of the model and are not spoken")]

    caplog.clear()
    mms.voice.generate_speech("Room, please!", response_format="wav")
    assert [record for record in caplog.records if record.levelno >= logging.WARNING] == []


def test_a_text_without_a_known_character_is_an_error(mms):
    with pytest.raises(ValueError, match="No character of the text"):
        mms.voice.generate_speech("42!", response_format="wav")


@pytest.mark.parametrize("response_format, media_type, start", [
    ("wav", "audio/wav", b"RIFF"), ("mp3", "audio/mpeg", b"mp3"), ("opus", "audio/opus", b"opus"),
    ("aac", "audio/aac", b"adts"), ("flac", "audio/flac", b"flac"), ("pcm", "audio/pcm", b""),
])
def test_both_voices_answer_each_format(mms, piper, response_format, media_type, start):
    # 1,536 samples of 16 kHz and 11,025 samples of 22.05 kHz
    for voice, text, pcm_samples in ((mms.voice, "a", 2304), (piper(11025).voice, "Hi.", 12000)):
        audio, given_type = voice.generate_speech(text, response_format=response_format)
        assert given_type == media_type
        assert audio.startswith(start)
        if response_format == "pcm":
            assert len(audio) == pcm_samples * 2
