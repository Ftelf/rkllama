import time

from test_tool_calls import _load_format_utils


class FakeImage:
    def __init__(self, data):
        self.data = data

    def save(self, path):
        with open(path, "wb") as f:
            f.write(self.data)


def test_two_images_in_the_same_second_get_their_own_files(monkeypatch, tmp_path):
    fu = _load_format_utils(monkeypatch)
    monkeypatch.setattr(time, "time", lambda: 1700000000.5)

    first, second = FakeImage(b"first image"), FakeImage(b"second image")
    url_first = fu.get_url_image_from_pil(first, "sd-model", str(tmp_path), "PNG", "http://rkllama:8080/")
    url_second = fu.get_url_image_from_pil(second, "sd-model", str(tmp_path), "PNG", "http://rkllama:8080/")

    assert url_first != url_second
    files = sorted(p.name for p in tmp_path.iterdir())
    assert len(files) == 2, files
    for url, image in ((url_first, first), (url_second, second)):
        name = url.rsplit("/", 1)[1]
        assert url == f"http://rkllama:8080/files/sd-model/images/{name}"
        assert name.startswith("out_image_1700000000_") and name.endswith(".png"), name
        assert (tmp_path / name).read_bytes() == image.data
