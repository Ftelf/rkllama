"""The chunks of omniasr.py and the join of their output. rknnlite and the audio libraries are stubs, because
they are missing off-device. The fake model puts its frames at the positions of the real one."""
import importlib.util

import pytest

from test_gguf_proxy_busy import _stub_module
from test_worker_pipe_guard import SRC

np = pytest.importorskip("numpy")

OMNIASR_PY = SRC / "rkllama" / "api" / "models" / "audio" / "omniasr.py"
S = 16000  # samples per second
VOCABULARY = 3001


class FakeNpu:
    """One frame for each 320 samples, with a window of 400. The id of a frame is the value of its first
    sample, and `edge` frames at both ends of the input are blank."""

    def __init__(self, edge=0):
        self.edge = edge

    def inference(self, inputs, data_format):
        samples = inputs[0][0]
        ids = samples[: len(samples) - 399 : 320].astype(int)
        ids[: self.edge] = 0
        ids[len(ids) - self.edge :] = 0
        logits = np.zeros((1, len(ids), VOCABULARY), dtype=np.float32)
        logits[0, np.arange(len(ids)), ids] = 1
        return [logits]


@pytest.fixture
def model(monkeypatch):
    for name, attrs in {"rknnlite": {}, "rknnlite.api": {"RKNNLite": None}}.items():
        _stub_module(monkeypatch, name, **attrs)
    _stub_module(monkeypatch, "_test_api.models.audio.model_files", loaded_model=None, read_file=None)
    _stub_module(monkeypatch, "_test_api.audio_input", load_mono=None)
    spec = importlib.util.spec_from_file_location("_test_api.models.audio.omniasr", str(OMNIASR_PY))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.OmniCtcSTTModelRKNN.__new__(module.OmniCtcSTTModelRKNN)
    model.model_rknn = FakeNpu()
    model.tokens = {i: f"{i} " for i in range(VOCABULARY)}
    model.load_audio_from_bytes = lambda samples: samples
    return model


@pytest.mark.parametrize("length, pieces", [
    (0, []), (1, [1]), (5 * S, [5 * S]), (5 * S + 1, [5 * S + 1]), (9 * S, [9 * S]), (19 * S // 2, [19 * S // 2]),
    (30 * S, [30 * S]), (79 * S // 2, [79 * S // 2]), (40 * S, [40 * S]), (40 * S + 1, [10 * S] * 4 + [4 * S + 1]),
    (46 * S, [10 * S] * 5), (46 * S + 1, [10 * S] * 5 + [S + 1]), (60 * S, [10 * S] * 6 + [6 * S])])
def test_no_chunk_holds_only_samples_of_the_chunk_before_it(model, length, pieces):
    chunks, _ = model.split_audio(np.zeros(length, dtype=np.float32))
    assert [len(chunk) for chunk in chunks] == pieces


@pytest.mark.parametrize("length, frames", [
    (0, 0), (1, 0), (5 * S, 249), (30 * S, 1499), (40 * S + 1, 2000), (46 * S, 2299), (46 * S + 1, 2300),
    (60 * S, 2999)])
def test_each_frame_of_the_audio_is_used_once(model, length, frames):
    numbered = (np.arange(length) // 320 + 1).astype(np.float32)
    text = model.get_transcription(numbered, None)
    assert [int(i) for i in text.split()] == list(range(1, frames + 1))


@pytest.mark.parametrize("spoken, text", [
    ([(9.3, 9.7)], "7 "),                  # one token over the cut at 9.5 s
    ([(9.3, 9.46), (9.54, 9.7)], "7 7 "),  # said twice, once on each side of the cut
    ([(9.05, 9.15), (9.2, 9.3)], "7 7 ")])  # said twice in the overlap, before the cut
def test_a_token_at_a_border_comes_as_often_as_it_is_said(model, spoken, text):
    samples = np.zeros(60 * S, dtype=np.float32)
    for start, end in spoken:
        samples[int(start * S):int(end * S)] = 7
    assert model.get_transcription(samples, None) == text


def test_the_cut_is_in_the_middle_of_the_shared_second(model):
    """A real model is less sure near both ends of its input, so no frame there is taken at a border."""
    model.model_rknn = FakeNpu(edge=20)
    numbered = (np.arange(60 * S) // 320 + 1).astype(np.float32)
    ids = {int(i) for i in model.get_transcription(numbered, None).split()}
    assert set(range(100, 2900)) <= ids
