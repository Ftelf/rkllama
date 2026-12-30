"""The cut of long audio into pieces for Whisper, and the join of their texts. The audio libraries and rknnlite
are stubs, because they are missing off-device. In the fake audio, a sample above zero is a word. The fake
encoder passes the audio on, and the fake decoders write the words that are in it."""
import importlib.util
import itertools
import logging
import types

import pytest

from test_audio_translation import WHISPER_PY
from test_gguf_proxy_busy import _stub_module

np = pytest.importorskip("numpy")

RATE = 16000
END = 1000
# The model writes this word again and again
LOOP = 999
INSTRUCTIONS = [900, 901, 902]
# A model that never ends must fail the test and not hang it
MOST_PIECES = 30


def audio_of(seconds, words=()):
    """Silence with these words, as pairs of second and token."""
    samples = np.zeros(round(seconds * RATE), dtype=np.float32)
    for second, token in words:
        samples[round(second * RATE)] = token / 1024
    return samples


class FakeModel:
    """The runtimes of the encoder and both decoders. pieces has the audio of each encoder run."""

    def __init__(self, past):
        self.past, self.pieces = past, []
        self.past_dims = [1, past, 64, 8]
        self.encoder = self._runtime(self.encode, [(b"mel", [1, 80, 3000])], [b"hidden"])
        self.decoder = self._runtime(self.decode, [(b"input_ids", [1, 5]), (b"encoder_hidden_states", [1, 1500, 8])],
                                     [b"logits", b"present.0.decoder.key", b"present.0.encoder.key"])
        self.decoder_with_past = self._runtime(
            self.decode_with_past,
            [(b"input_ids", [1, 1]), (b"past_key_values.0.decoder.key", self.past_dims),
             (b"past_key_values.0.encoder.key", [1, 1500, 64, 8])],
            [b"logits", b"present.0.decoder.key"])

    @staticmethod
    def _runtime(inference, inputs, outputs):
        attrs = {False: [types.SimpleNamespace(name=name, dims=dims) for name, dims in inputs],
                 True: [types.SimpleNamespace(name=name) for name in outputs]}
        return types.SimpleNamespace(inference=inference, rknn_runtime=types.SimpleNamespace(
            get_in_out_num=lambda: (len(inputs), len(outputs)),
            get_tensor_attr=lambda index, is_output: attrs[is_output][index]))

    def pad_or_trim(self, piece):
        assert len(self.pieces) < MOST_PIECES
        self.pieces.append(piece)
        return np.pad(piece[:30 * RATE], (0, max(0, 30 * RATE - len(piece))))

    def encode(self, inputs, data_format):
        return [inputs[0]]

    def _logits(self, length):
        logits = np.zeros((1, length, 1025))
        logits[0, :, next(self.words, END)] = 1
        return logits

    def decode(self, inputs, data_format):
        heard = inputs[1][0]
        words = [int(sample * 1024) for sample in heard[heard > 0]]
        self.words = itertools.repeat(LOOP) if LOOP in words else iter(words)
        return [self._logits(5), np.zeros((1, 8, 5, 64)), np.zeros((1, 8, 1500, 64))]

    def decode_with_past(self, inputs, data_format):
        length = inputs[1].shape[1]
        # The worst case: the runtime reports the last past and not the longest one
        self.past_dims[1] = length
        # The runtime refuses a longer past and returns None
        return [self._logits(1), np.zeros((1, 8, length + 1, 64))] if length <= self.past else None


@pytest.fixture
def transcribe(monkeypatch, tmp_path):
    """Transcribes samples with the fake model. Returns the tokens and the pieces that the encoder got."""
    fake = types.SimpleNamespace()
    mel = types.SimpleNamespace
    _stub_module(monkeypatch, "whisper", pad_or_trim=lambda piece: fake.model.pad_or_trim(piece),
                 log_mel_spectrogram=lambda audio, n_mels: mel(numpy=lambda: audio))
    tokenizer = types.SimpleNamespace(decode=lambda tokens, skip_special_tokens: tokens)
    _stub_module(monkeypatch, "transformers",
                 WhisperTokenizerFast=types.SimpleNamespace(from_pretrained=lambda path: tokenizer))
    _stub_module(monkeypatch, "rknnlite")
    _stub_module(monkeypatch, "rknnlite.api", RKNNLite=None)
    _stub_module(monkeypatch, "_test_api.models.audio.model_files",
                 loaded_model=lambda runtime, folder, extension: getattr(fake.model, folder.rsplit("/", 1)[1]))
    _stub_module(monkeypatch, "_test_api.audio_input", load_mono=lambda samples, rate: samples)
    spec = importlib.util.spec_from_file_location("_test_api.models.audio.whisper", str(WHISPER_PY))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    (tmp_path / "whisper.ini").write_text(f"[DEFAULT]\nSAMPLE_RATE = {RATE}\nEOS_TOKEN_ID = {END}\n")

    def run(samples, past=64, instructions=INSTRUCTIONS, model=None):
        fake.model = model or FakeModel(past)
        tokens = module.WhisperSTTModelRKNN({}, str(tmp_path)).transcribe(instructions, samples)
        return tokens, fake.model.pieces

    return run


def lengths(pieces):
    return [len(piece) for piece in pieces]


# The lengths are those of Split of Ollama v0.40.21 for silence (mlxrunner/model/audio/audio.go)
@pytest.mark.parametrize("samples, expected", [
    (1, [1]),
    (30 * RATE, [480000]),
    (30 * RATE + 1, [271200, 208801]),
    (60 * RATE, [480000, 480000]),
    (75 * RATE, [431200, 415600, 353200]),
])
def test_long_audio_is_cut_into_the_fewest_even_pieces(transcribe, samples, expected):
    assert lengths(transcribe(np.zeros(samples, dtype=np.float32))[1]) == expected


def test_a_cut_goes_to_the_center_of_the_quietest_point_near_the_even_share(transcribe):
    samples = np.full(40 * RATE, -0.5, dtype=np.float32)
    # The even share ends at 20 s, so the silence at 17 s is too far away
    for second, value in ((17, 0), (19, -0.1), (21, -0.2)):
        samples[second * RATE:second * RATE + 1600] = value
    assert lengths(transcribe(samples)[1]) == [19 * RATE + 800, 21 * RATE - 800]


def test_the_pieces_hold_all_samples_in_order(transcribe):
    samples = np.random.default_rng(0).uniform(-1, 0, 100 * RATE).astype(np.float32)
    pieces = transcribe(samples)[1]
    assert len(pieces) == 4
    assert np.array_equal(np.concatenate(pieces), samples)


def test_words_that_are_equal_on_both_sides_of_a_cut_stay(transcribe):
    words = [(second, token) for start in (1, 31) for second, token in ((start, 7), (start + 1, 8), (start + 2, 7))]
    tokens, pieces = transcribe(audio_of(40, words))
    assert len(pieces) == 2
    assert tokens == [7, 8, 7, 7, 8, 7]


def test_a_silent_piece_goes_to_the_model_and_adds_no_text(transcribe):
    tokens, pieces = transcribe(audio_of(75, [(1, 7), (74, 8)]))
    assert len(pieces) == 3 and not pieces[1].any()
    assert tokens == [7, 8]


def test_a_nan_sample_is_0_and_a_loud_sample_keeps_its_sign(transcribe):
    samples = np.array([np.nan, 1.0, -1.0, 1.5, np.inf, -np.inf, -0.25], dtype=np.float32)
    assert transcribe(samples)[1][0].tolist() == [0, 1, -1, 1, 1, -1, -0.25]


def even_words(seconds, count):
    return [((number + 0.5) * seconds / count, number + 1) for number in range(count)]


@pytest.mark.parametrize("instructions, most", [([900, 901, 902], 62), ([900, 901], 63)])
def test_the_past_of_the_decoder_holds_the_instructions_too(transcribe, instructions, most):
    for count, runs in ((most, 1), (most + 1, 3)):
        tokens, pieces = transcribe(audio_of(30, even_words(30, count)), past=64, instructions=instructions)
        assert tokens == list(range(1, count + 1))
        assert len(pieces) == runs


def test_the_token_limit_is_the_past_length_and_not_the_size_of_a_head(transcribe):
    tokens, pieces = transcribe(audio_of(30, even_words(30, 100)), past=128)
    assert tokens == list(range(1, 101))
    assert len(pieces) == 1


def test_a_request_after_a_short_one_has_the_full_token_limit(transcribe):
    model = FakeModel(past=64)
    assert transcribe(audio_of(3, [(1, 7)]), model=model)[0] == [7]
    tokens, pieces = transcribe(audio_of(30, even_words(30, 62)), model=model)
    assert tokens == list(range(1, 63))
    assert len(pieces) == 2


@pytest.mark.parametrize("seconds, words, longest, count", [
    pytest.param(30, even_words(30, 100), 15, 2, id="one-piece"),
    pytest.param(70, even_words(20, 80), 15, 5, id="the-rest-keeps-the-shorter-length"),
    pytest.param(12, even_words(12, 80), 7.5, 2, id="a-short-file-is-not-decoded-twice"),
])
def test_audio_with_too_many_tokens_is_cut_again(transcribe, caplog, seconds, words, longest, count):
    caplog.set_level(logging.DEBUG, logger="rkllama.audio.whisper")
    samples = audio_of(seconds, words)
    tokens, (failed, *pieces) = transcribe(samples)
    assert tokens == [token for _, token in words]
    assert len(failed) > longest * RATE
    assert len(pieces) == count and max(lengths(pieces)) <= longest * RATE
    assert np.array_equal(np.concatenate(pieces), samples)
    assert [record.getMessage() for record in caplog.records if "token limit" in record.getMessage()] == [
        f"The audio from 0.00s to {len(failed) / RATE:.2f}s reached the token limit of the model (a past of 64), "
        f"so it is cut again into pieces of at most {longest}s"]
    assert not [record for record in caplog.records if record.levelno >= logging.WARNING]


@pytest.mark.parametrize("seconds, words, expected, position", [
    pytest.param(40, [(1, LOOP), (35, 5)], [351200, 239200, 119200, 59200, 321600, 259200], "0.00s to 3.70s",
                 id="long-file"),
    pytest.param(40, [(1, 7), (30, LOOP), (39, 5)], [351200, 288800, 175600, 119200, 114000, 59200, 110400],
                 "29.40s to 33.10s", id="later-piece"),
    pytest.param(4, [(0.5, LOOP), (3.5, 5)], [64000, 46200, 17800], "0.00s to 2.89s",
                 id="search-range-of-a-short-piece"),
    pytest.param(3, [(0.5, LOOP)], [48000], "0.00s to 3.00s", id="short-file"),
])
def test_a_model_that_never_ends_keeps_the_text_of_the_shortest_piece(transcribe, caplog, seconds, words, expected,
                                                                       position):
    caplog.set_level(logging.WARNING)
    tokens, pieces = transcribe(audio_of(seconds, words))
    assert tokens == [token for _, word in words for token in [word] * (63 if word == LOOP else 1)]
    assert lengths(pieces) == expected
    assert [record.getMessage() for record in caplog.records] == [
        f"The audio from {position} reached the token limit of the model (a past of 64), so its text can be incomplete"]
