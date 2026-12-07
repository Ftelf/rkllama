"""
Off-device test for the file names of generated images (issue #150).

`format_utils.get_url_image_from_pil` saves each image with `response_format: "url"`
into the model's images directory and returns its URL. The name used to hold only
`int(time.time())`, so two images saved in the same second (the images of one
`n > 1` request, or two requests) got one name: the second overwrote the first and
both URLs pointed to the same file. The REAL format_utils.py is loaded by file path
(harness of test_tool_calls.py); the image is a fake that writes its own bytes.
"""
import time

from test_tool_calls import _load_format_utils


class FakeImage:
    """Stands in for a PIL image: `save(path)` writes this image's own bytes."""
    def __init__(self, data):
        self.data = data

    def save(self, path):
        with open(path, "wb") as f:
            f.write(self.data)


def test_two_images_in_the_same_second_get_their_own_files(monkeypatch, tmp_path):
    fu = _load_format_utils(monkeypatch)
    monkeypatch.setattr(time, "time", lambda: 1700000000.5)   # both saves in one second

    first, second = FakeImage(b"first image"), FakeImage(b"second image")
    url_first = fu.get_url_image_from_pil(first, "sd-model", str(tmp_path), "PNG")
    url_second = fu.get_url_image_from_pil(second, "sd-model", str(tmp_path), "PNG")

    assert url_first != url_second
    files = sorted(p.name for p in tmp_path.iterdir())
    assert len(files) == 2, files
    for url, image in ((url_first, first), (url_second, second)):
        name = url.rsplit("/", 1)[1]
        assert url.endswith(f"/files/sd-model/images/{name}")
        assert name.startswith("out_image_1700000000_") and name.endswith(".png"), name
        assert (tmp_path / name).read_bytes() == image.data
