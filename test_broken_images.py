"""An image that cannot be used is a 400 without image data in the answer or the log, and an image above
max_image_pixels is refused before it is decoded."""
import base64
import contextlib
import json
import logging
import struct
import types
import zlib

import pytest

from test_model_loading import env  # noqa: F401 (fixture)
from test_prefill_drop_kill import MODEL, call
from test_rknn_import_order import _FakeRKNNLite
from test_stream_timeout import sm  # noqa: F401 (fixture)
from test_vision_encoder_errors import ALL, vlm  # noqa: F401 (fixture)
from test_vision_encoder_outputs import load_rknnlite
from test_worker_pipe_guard import _run_worker

NOT_AN_IMAGE = "Failed to load image"
SECRET = "private-image-data"


class Encoder(_FakeRKNNLite):
    """Gives 4 image tokens, as the Modelfile of ``vlm`` says."""

    def inference(self, inputs, data_type, data_format):
        assert inputs[0].shape == (1, 16, 8, 3)
        return [inputs[0].reshape(-1, 3)[:4]]


@pytest.fixture
def fake_decoders():
    """Pillow and OpenCV for a fake format: "<width>x<height> <data>". ``decoded`` has the sizes of the
    images that OpenCV got. It cannot decode data with "cut" and raises an error for data with "crash"."""
    np = pytest.importorskip("numpy")
    decoded = []

    def size_of(data):
        width, _, height = data.split(b" ")[0].partition(b"x")
        return int(width), int(height)

    def open_image(file, formats):
        assert set(formats) == {"JPEG", "PNG", "WEBP", "BMP"}
        data = file.read()
        try:
            return contextlib.nullcontext(types.SimpleNamespace(size=size_of(data)))
        except ValueError:
            raise OSError(f"cannot identify image file {data}")

    class Cv2Error(Exception):
        pass

    def imdecode(array, flags):
        data = array.tobytes()
        width, height = size_of(data)
        decoded.append((width, height))
        if b"crash" in data:
            raise Cv2Error(f"bad data {data}")
        return None if b"cut" in data else np.broadcast_to(np.uint8(0), (height, width, 3))

    cv2 = {"error": Cv2Error, "imdecode": imdecode, "cvtColor": lambda image, code: image,
           "resize": lambda image, size, interpolation: np.zeros((size[1], size[0], 3), np.uint8),
           **dict.fromkeys(("IMREAD_COLOR", "COLOR_BGR2RGB", "INTER_CUBIC", "INTER_AREA", "INTER_LINEAR"))}
    # numpy itself, because ``sm`` replaces it with a fake
    return types.SimpleNamespace(decoded=decoded, packages={
        "numpy": vars(np), "cv2": cv2, "PIL": {"Image": types.SimpleNamespace(open=open_image),
                                               "ImageFile": types.SimpleNamespace()}})


@pytest.fixture
def ask(fake_decoders, vlm, sm, monkeypatch, caplog):  # noqa: F811
    """Sends images through the real server code, worker loop and rknnlite.py. Returns (status, error)."""
    caplog.set_level(logging.INFO)
    tasks, limit = [], []

    def put(task):
        tasks.append(task[1])
        if task[1] == "VISION_ENCODER":
            _run_worker(vlm.worker_mod, task)

    monkeypatch.setattr(vlm.tasks, "put", put)
    real_get = sm.rkllama.config.get
    monkeypatch.setattr(sm.rkllama.config, "get", lambda section, key, *args, **kwargs: (
        limit[0] if limit and key == "max_image_pixels" else real_get(section, key, *args, **kwargs)))

    def use(encoder):
        monkeypatch.setitem(vlm.worker_mod.sys.modules, "rkllama.api.rknnlite",
                            load_rknnlite(monkeypatch, encoder, **fake_decoders.packages))

    def send(route, *images, max_image_pixels=None):
        for calls in (tasks, limit, fake_decoders.decoded, caplog.records):
            calls.clear()
        limit.extend([] if max_image_pixels is None else [max_image_pixels])
        sources = [base64.b64encode(image.encode()).decode() for image in images]
        name, openai, stream = route
        response, status = call(sm, name, openai, stream, images=sources)
        assert not vlm.manager.is_busy(MODEL), route
        body = response.get_data()
        body = body if isinstance(body, str) else body.decode()
        for text in (body, *(record.getMessage() for record in caplog.records)):
            assert SECRET not in text and not any(source and source in text for source in sources), text
        return status, json.loads(body)["error"]

    def reasons(text):
        return [record.getMessage() for record in caplog.records if text in record.getMessage()]

    use(Encoder)
    return types.SimpleNamespace(send=send, use=use, tasks=tasks, decoded=fake_decoders.decoded, reasons=reasons)


def _error(route, message):
    openai = route[1]
    return {"message": message, "type": "invalid_request_error", "param": None, "code": None} if openai else message


@pytest.mark.parametrize("images", [
    [SECRET], [""], [f"30x20 cut {SECRET}"], [f"30x20 crash {SECRET}"], [f"30x20 {SECRET}", SECRET]],
    ids=["no-image", "empty", "cut", "decoder-error", "second-image"])
def test_an_image_that_cannot_be_decoded_is_400_and_the_model_does_not_run(ask, images):
    for route in ALL:
        assert ask.send(route, *images) == (400, _error(route, NOT_AN_IMAGE)), route
        assert ask.tasks == ["VISION_ENCODER"], route
        assert len(ask.reasons(NOT_AN_IMAGE)) == 1, route


def test_the_log_line_names_the_kind_of_the_cause(ask):
    for data, cause in ((SECRET, "(builtins.OSError)"), (f"30x20 crash {SECRET}", ".Cv2Error)")):
        ask.send(ALL[0], data)
        assert ask.reasons(NOT_AN_IMAGE)[0].endswith(cause), data


def test_an_image_above_the_limit_is_400_before_it_is_decoded(ask):
    for size, pixels, limit in (("44739243x2", None, 89478485), ("30x20", 599, 599)):
        message = f"The image has {size} pixels, more than the limit of {limit} (max_image_pixels in the section [model])"
        for route in ALL:
            assert ask.send(route, f"{size} {SECRET}", max_image_pixels=pixels) == (400, _error(route, message)), route
            assert (ask.tasks, ask.decoded) == (["VISION_ENCODER"], []), route
            assert len(ask.reasons(message)) == 1, route


@pytest.mark.parametrize("width, height, limit", [(89478485, 1, None), (30, 20, 600), (20000, 20000, 0)],
                         ids=["default", "exactly-the-limit", "no-limit"])
def test_an_image_within_the_limit_reaches_the_model(ask, width, height, limit):
    ask.send(ALL[0], f"{width}x{height} {SECRET}", max_image_pixels=limit)
    assert ask.decoded == [(width, height)]
    assert ask.tasks[:2] == ["VISION_ENCODER", "INFERENCE"]


def test_another_failure_of_the_encoder_stays_a_500(ask):
    class Broken(Encoder):
        def inference(self, **kwargs):
            raise ValueError("wrong input")

    ask.use(Broken)
    for route in ALL:
        status, error = ask.send(route, f"30x20 {SECRET}")
        message = f"The worker of model '{MODEL}' failed the vision encoder task. Check the rkllama server log."
        assert (status, error["message"] if route[1] else error) == (500, message), route
        assert len(ask.reasons("wrong input")) == 1, route


def _chunk(kind, data, crc=None):
    crc = zlib.crc32(kind + data) if crc is None else crc
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)


def _png(width, height, extra=b""):
    rows = zlib.compress((b"\0" + b"\xff" * (width * 3)) * height)
    return (b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)) + extra
            + _chunk(b"IDAT", rows) + _chunk(b"IEND", b""))


@pytest.fixture
def real(monkeypatch):
    """rknnlite.py with the real OpenCV and Pillow. ``encode`` runs the encoder with one image."""
    pytest.importorskip("cv2")
    image = pytest.importorskip("PIL.Image")
    monkeypatch.setattr(image, "MAX_IMAGE_PIXELS", image.MAX_IMAGE_PIXELS)
    image_file = pytest.importorskip("PIL.ImageFile")
    monkeypatch.setattr(image_file, "LOAD_TRUNCATED_IMAGES", image_file.LOAD_TRUNCATED_IMAGES)
    module = load_rknnlite(monkeypatch, Encoder)
    module.encode = lambda data: module.run_vision_encoder("encoder.rknn", [base64.b64encode(data).decode()], 8, 16)
    return module


@pytest.mark.parametrize("kind", [".jpg", ".png", ".webp", ".bmp"])
def test_the_real_decoders_read_a_whole_image_and_refuse_a_cut_one(real, kind):
    pixels = real.np.random.default_rng(1).integers(0, 255, (200, 300, 3), real.np.uint8)
    data = real.cv2.imencode(kind, pixels)[1].tobytes()
    assert real.encode(data).shape == (4, 3)
    with pytest.raises(real.BadImage, match=f"^{NOT_AN_IMAGE}$"):
        real.encode(data[:len(data) // 2])


@pytest.mark.parametrize("kind", [".tif", ".jp2", ".ppm"])
def test_a_format_that_can_hide_its_size_is_refused(real, kind):
    data = real.cv2.imencode(kind, real.np.zeros((64, 64, 3), real.np.uint8))[1].tobytes()
    with pytest.raises(real.BadImage, match=f"^{NOT_AN_IMAGE}$"):
        real.encode(data)


@pytest.mark.parametrize("extra", [_chunk(b"tEXt", b"a\0b", crc=1), _chunk(b"pHYs", b"\0\0"),
                                   _chunk(b"zTXt", b"a\0\0" + zlib.compress(b"x" * 2_000_000))],
                         ids=["text-crc", "short-phys", "large-text"])
def test_a_png_with_damaged_metadata_is_read(real, extra):
    assert real.encode(_png(30, 20, extra)).shape == (4, 3)


def test_the_real_decoders_refuse_data_that_is_no_image(real):
    for data in (b"", b"hello" * 50, _png(30, 20, _chunk(b"\xe9abc", b"x"))):
        with pytest.raises(real.BadImage, match=f"^{NOT_AN_IMAGE}$"):
            real.encode(data)


@pytest.mark.parametrize("width, height", [(1, 2000), (2000, 1)])
def test_a_thin_image_keeps_one_pixel(real, width, height):
    prepared = real.prepare_image(base64.b64encode(_png(width, height)).decode(), 8, 8)
    assert prepared.shape == (1, 8, 8, 3)
    assert prepared.any()


def test_the_limit_of_pillow_does_not_count(real, monkeypatch):
    monkeypatch.setattr(real.rkllama.config, "get", lambda section, key: 0)
    monkeypatch.setattr(real.cv2, "imdecode", lambda data, flags: real.np.zeros((8, 8, 3), real.np.uint8))
    header = _png(1, 1).replace(struct.pack(">II", 1, 1), struct.pack(">II", 20000, 20000), 1)
    header = header[:29] + struct.pack(">I", zlib.crc32(header[12:29])) + header[33:]
    assert real.encode(header).shape == (4, 3)
