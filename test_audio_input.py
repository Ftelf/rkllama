"""The check of an uploaded audio file and its decode. The audio libraries and rknnlite are stubs, because they
are missing off-device. One test uses the real soundfile and soxr, if they are installed."""
import configparser
import importlib.util
import io
import sys
import types

import pytest

from test_api_errors import assert_api_error
from test_audio_request_checks import AUDIO_TEXT_ROUTES, _refused, audio_text  # noqa: F401 (fixture)
from test_gguf_proxy_busy import AUDIO_INPUT, _load_server, _stub_module
from test_model_path_containment import manager, server, tree  # noqa: F401 (fixtures)
from test_model_path_containment_reads import FormRequest, _call, rknn_handlers, stub_audio_header  # noqa: F401 (fixture)
from test_worker_pipe_guard import SRC

AUDIO = SRC / "rkllama" / "api" / "models" / "audio"
UNREADABLE = "audio file cannot be read, use WAV, FLAC, MP3 or OGG"
LONG = "audio longer than 7200 seconds"


def _load(monkeypatch, path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def test_an_unusable_header_is_400_before_the_load(server, manager, monkeypatch, audio_text):
    for route in AUDIO_TEXT_ROUTES:
        for header, message in (({"error": True}, UNREADABLE),
                                ({"samplerate": 8000, "frames": 7200 * 8000 + 1}, LONG),
                                ({"samplerate": 384001}, "unsupported sample rate 384001 Hz, the maximum is 384000 Hz")):
            stub_audio_header(monkeypatch, **header)
            assert_api_error(_refused(server, lambda: audio_text(route)), 400, message, "invalid_request_error", "file")
        assert manager.begin_calls == 0
        for header in ({"samplerate": 8000, "frames": 7200 * 8000}, {"samplerate": 384000}):
            stub_audio_header(monkeypatch, **header)
            assert audio_text(route)["file"] == b"audio"
        manager.begin_calls = 0


def test_an_empty_or_too_large_file_is_refused_before_the_load(server, manager, monkeypatch, audio_text):
    import rkllama.api.audio_input as audio_input
    assert audio_input.MAX_BYTES == 512 * 1024 * 1024
    monkeypatch.setattr(audio_input, "MAX_BYTES", 1 << 20)
    content = b""
    monkeypatch.setattr(FormRequest._File, "read", lambda self, size=-1: io.BytesIO(content).read(size))
    for route in AUDIO_TEXT_ROUTES:
        content = b""
        assert_api_error(_refused(server, lambda: audio_text(route)), 400, "audio file is empty",
                         "invalid_request_error", "file")
        content = b"x" * ((1 << 20) + 1)
        assert_api_error(_refused(server, lambda: audio_text(route)), 413, "audio uploads are limited to 1 MB",
                         "api_error", "file")
    assert manager.begin_calls == 0
    content = b"x" * (1 << 20)
    assert audio_text("generate_transcriptions_openai")["file"] == content


def test_the_upload_is_read_only_to_one_byte_above_the_limit(server, audio_text):  # noqa: F811
    from rkllama.api.audio_input import MAX_BYTES
    asked = []

    class Upload:
        def read(self, size=-1):
            asked.append(size)
            return b""

    with pytest.raises(server.ApiError, match="audio file is empty"):
        server._audio_file(Upload())
    assert asked == [MAX_BYTES + 1]


def test_the_server_loads_without_soundfile(monkeypatch, tmp_path, manager):
    monkeypatch.setitem(sys.modules, "soundfile", None)
    _load_server(monkeypatch, tmp_path, manager)


@pytest.fixture
def np():
    return pytest.importorskip("numpy")


@pytest.fixture
def decode(monkeypatch, np):
    """audio_input.py for a file with these samples (frames x channels), and the sizes that it asks for."""
    seen = types.SimpleNamespace(reads=[], resampled=[], ends=[])

    def make(samples, samplerate):
        class SoundFile:
            def __init__(self, file):
                self.samplerate, self.channels, self.position = samplerate, samples.shape[1], 0

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                pass

            def seekable(self):
                return True

            def read(self, frames=-1, dtype="float64", always_2d=False):
                assert always_2d
                seen.reads.append(frames)
                end = len(samples) if frames < 0 else self.position + frames
                block = samples[self.position:end]
                if self.position and self.seekable():
                    block = block * 0  # As in an MP3 file, the seek after the last block damages this one
                self.position += len(block)
                return block

        class ResampleStream:
            """Half of the rate: each second sample."""

            def __init__(self, in_rate, out_rate, num_channels, dtype):
                assert in_rate in (32000, 8) and (out_rate, num_channels) == (16000, 1)

            def resample_chunk(self, block, last=False):
                assert block.ndim == 1
                seen.resampled.append(len(block))
                seen.ends.append(last)
                return block[::2]

        _stub_module(monkeypatch, "soundfile", SoundFile=SoundFile)
        _stub_module(monkeypatch, "soxr", ResampleStream=ResampleStream)
        for name in ("whisper", "webrtcvad", "transformers", "rknnlite", "rknnlite.api"):
            _stub_module(monkeypatch, name, WhisperTokenizerFast=None, RKNNLite=None)
        _stub_module(monkeypatch, "_test_api.models.audio.model_files", loaded_model=None, read_file=None)
        return _load(monkeypatch, AUDIO_INPUT, "_test_api.audio_input"), seen

    return make


def test_the_decode_reads_small_blocks_and_resamples_one_channel(decode, np):
    stereo = np.stack([np.arange(150000) / 150000, np.zeros(150000)], axis=1)
    audio_input, seen = decode(stereo, 32000)
    samples = audio_input.load_mono(b"audio", 16000)
    assert samples.dtype == np.float32
    assert np.array_equal(samples, (stereo[::2, 0] / 2).astype(np.float32))
    assert set(seen.reads) == {65536}
    assert (seen.resampled, seen.ends) == ([65536, 65536, 18928, 0], [False, False, False, True])

    audio_input, seen = decode(stereo, 16000)
    assert len(audio_input.load_mono(b"audio", 16000)) == 150000
    assert seen.resampled[4:] == []

    audio_input, seen = decode(np.ones((300, 1024)), 16000)
    seen.reads.clear()
    assert len(audio_input.load_mono(b"audio", 16000)) == 300
    assert set(seen.reads) == {128}

    audio_input, seen = decode(np.ones((300, 1)), 8)
    seen.reads.clear()
    audio_input.load_mono(b"audio", 16000)
    assert set(seen.reads) == {256}


def test_both_models_use_the_mean_of_all_channels(monkeypatch, decode, np):
    stereo = np.zeros((16000, 2))
    stereo[:, 0], stereo[::2, 1] = 0.25, 0.5
    decode(stereo, 16000)
    mean = stereo.mean(axis=1)

    omniasr = _load(monkeypatch, AUDIO / "omniasr.py", "_test_api.models.audio.omniasr").OmniCtcSTTModelRKNN
    samples = omniasr.load_audio_from_bytes(None, b"audio")
    assert np.allclose(samples, (mean - mean.mean()) / np.sqrt(mean.var() + 1e-5), atol=1e-4)

    whisper = _load(monkeypatch, AUDIO / "whisper.py", "_test_api.models.audio.whisper")
    monkeypatch.setattr(whisper.webrtcvad, "Vad", lambda mode: types.SimpleNamespace(
        is_speech=lambda frame, sample_rate: sample_rate == 16000), raising=False)
    model = whisper.WhisperSTTModelRKNN.__new__(whisper.WhisperSTTModelRKNN)
    model.configuration = configparser.ConfigParser()
    model.configuration.read_dict({"DEFAULT": {"SAMPLE_RATE": 16000}, "VAD": {
        "FRAME_MS": 30, "VAD_MODE": 1, "MAX_SILENCE_MS": 300, "MIN_CHUNK_MS": 30, "PAD_MS": 0}})
    chunk, = model.vad_chunks_for_whisper(b"audio")
    assert np.array_equal(chunk, mean[:len(chunk)].astype(np.float32))


def test_the_real_libraries_give_the_samples_of_one_decode_of_the_complete_file(monkeypatch, np):
    soundfile, soxr = pytest.importorskip("soundfile"), pytest.importorskip("soxr")
    audio_input = _load(monkeypatch, AUDIO_INPUT, "_test_api.audio_input")
    time = np.arange(48000 * 3) / 48000
    stereo = np.stack([0.3 * np.sin(2 * np.pi * pitch * time) for pitch in (220, 330)], axis=1)
    for file_format in ("WAV", "FLAC", "MP3", "OGG"):
        file = io.BytesIO()
        soundfile.write(file, stereo, 48000, format=file_format)
        data = file.getvalue()
        assert audio_input.audio_problem(data) is None
        whole = soxr.resample(soundfile.read(io.BytesIO(data))[0].mean(axis=1), 48000, 16000)
        samples = audio_input.load_mono(data, 16000)
        assert len(samples) == len(whole)
        assert np.abs(samples - whole).max() < 1e-6
    assert audio_input.audio_problem(b"\0\0\0\x20ftypM4A " + b"\0" * 500) == UNREADABLE
