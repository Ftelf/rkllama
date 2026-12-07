"""
Off-device tests for the files and URLs of generated images (issues #150, #151).

`format_utils.get_url_image_from_pil` saves each image with `response_format: "url"`
into the model's images directory and returns its URL. The name used to hold only
`int(time.time())`, so two images saved in the same second (the images of one
`n > 1` request, or two requests) got one name: the second overwrote the first and
both URLs pointed to the same file (issue #150). The URL always named
`http://localhost:<port>`, which a client on another host (Open WebUI reaching
`http://rkllama:8080`) cannot fetch; it is now built from the request's host URL
(Flask `request.host_url`, issue #151). The REAL format_utils.py is loaded by file path
(harness of test_tool_calls.py); the image is a fake that writes its own bytes.
The route test runs the REAL /v1/images/generations route (server.py on the harness of
test_gguf_proxy_busy.py) with the REAL GenerateImageEndpointHandler (server_utils.py,
harness of test_tool_calls.py); only the image worker is a fake.
"""
import json
import sys
import time

from test_gguf_proxy_busy import FakeManager, FakeRequest, _load_server
from test_tool_calls import _load_format_utils, _server_utils


class FakeImage:
    """Stands in for a PIL image: `save(path_or_buffer)` writes this image's own bytes."""
    def __init__(self, data):
        self.data = data

    def save(self, target, format=None):
        if hasattr(target, "write"):      # the base64 answer saves into a BytesIO
            target.write(self.data)
            return
        with open(target, "wb") as f:
            f.write(self.data)


def test_two_images_in_the_same_second_get_their_own_files(monkeypatch, tmp_path):
    fu = _load_format_utils(monkeypatch)
    monkeypatch.setattr(time, "time", lambda: 1700000000.5)   # both saves in one second

    first, second = FakeImage(b"first image"), FakeImage(b"second image")
    url_first = fu.get_url_image_from_pil(first, "sd-model", str(tmp_path), "PNG", "http://rkllama:8080/")
    url_second = fu.get_url_image_from_pil(second, "sd-model", str(tmp_path), "PNG", "http://rkllama:8080/")

    assert url_first != url_second
    files = sorted(p.name for p in tmp_path.iterdir())
    assert len(files) == 2, files
    for url, image in ((url_first, first), (url_second, second)):
        name = url.rsplit("/", 1)[1]
        assert url.endswith(f"/files/sd-model/images/{name}")
        assert name.startswith("out_image_1700000000_") and name.endswith(".png"), name
        assert (tmp_path / name).read_bytes() == image.data


def test_image_url_names_the_host_the_request_came_to(monkeypatch, tmp_path):
    fu = _load_format_utils(monkeypatch)

    url = fu.get_url_image_from_pil(FakeImage(b"img"), "sd-model", str(tmp_path), "PNG", "http://rkllama:8080/")

    name = url.rsplit("/", 1)[1]
    assert url == f"http://rkllama:8080/files/sd-model/images/{name}"   # one slash before files/
    assert "localhost" not in url
    assert (tmp_path / name).read_bytes() == b"img"


def test_image_url_names_localhost_only_for_a_request_to_localhost(monkeypatch, tmp_path):
    fu = _load_format_utils(monkeypatch)

    url = fu.get_url_image_from_pil(FakeImage(b"img"), "sd-model", str(tmp_path), "PNG", "http://localhost:9000/")

    name = url.rsplit("/", 1)[1]
    assert url == f"http://localhost:9000/files/sd-model/images/{name}"


class ImageManager:
    """The handler's worker manager: generate_image answers fixed fake images."""
    def __init__(self, images):
        self.images = images
        self.calls = []

    def generate_image(self, model_name, model_dir, prompt, size, num_images, seed, num_inference_steps,
                       guidance_scale):
        self.calls.append((model_name, model_dir, prompt, num_images))
        return list(self.images)


def test_route_answers_image_urls_on_the_request_host(monkeypatch, tmp_path):
    sm = _server_utils(monkeypatch, [])
    images = [FakeImage(b"one"), FakeImage(b"two")]
    worker = ImageManager(images)
    sys.modules["rkllama.api.variables"].worker_manager_rkllm = worker
    server = _load_server(monkeypatch, tmp_path, FakeManager())
    monkeypatch.setattr(sys.modules["rkllama.api.server_utils"], "GenerateImageEndpointHandler",
                        sm.GenerateImageEndpointHandler, raising=False)
    request = FakeRequest("/v1/images/generations",
                          {"model": "sd-model", "prompt": "a cat", "n": 2, "response_format": "url"})
    request.host_url = "http://rkllama:8080/"   # werkzeug: scheme + Host header + "/"
    monkeypatch.setattr(server, "request", request)

    response, status = server.generate_image_openai()

    assert status == 200
    data = json.loads(response.get_data())["data"]
    assert len(data) == 2 and worker.calls[0][0] == "sd-model"
    images_dir = tmp_path / "sd-model" / "images"
    for entry, image in zip(data, images):
        name = entry["url"].rsplit("/", 1)[1]
        assert entry == {"url": f"http://rkllama:8080/files/sd-model/images/{name}"}
        assert (images_dir / name).read_bytes() == image.data
