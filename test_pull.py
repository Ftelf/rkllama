"""/api/pull and /pull with a fake Hugging Face: no test uses the network."""
import concurrent.futures
import hashlib
import http.server
import json
import logging
import os
import shutil
import sys
import threading
import time
import tracemalloc
import types

import pytest

from test_client_cli_errors import _exit_code, client  # noqa: F401 (fixture)
from test_config_values import load  # noqa: F401 (fixture)
from test_debug_flag import start  # noqa: F401 (fixture)
from test_gguf_proxy_busy import FakeRequest
from test_model_files_without_folder import _start
from test_model_path_containment import (_fill_disk, _snapshot_with_content, manager, server, tree)  # noqa: F401 (fixtures)

SIGNED_URL = "https://cdn.example/f.rkllm?X-Amz-Signature=secret"
CONTENT = b"0123456789" * 100
SHA256 = hashlib.sha256(CONTENT).hexdigest()
CHUNKS = [CONTENT[i:i + 5] for i in range(0, len(CONTENT), 5)]  # two chunks for each percent
OLD_MODELFILE = 'FROM="f.rkllm"\nHUGGINGFACE_PATH="o/old"\nSYSTEM="keep"\n'


class HuggingFace:
    """An exception in ``chunks`` is raised at its place in the body. ``change`` can change each answer to a
    download request. ``waits`` has the seconds of each time.sleep() of the server."""

    def __init__(self):
        self.info = {"type": "file", "size": len(CONTENT), "lfs": types.SimpleNamespace(sha256=SHA256)}
        self.status = 200
        self.chunks = CHUNKS
        self.asked = []
        self.gets = []
        self.closed = 0
        self.files = ["f.rkllm", "tokenizer.json"]
        self.card = None
        self.looked_up = []
        self.lookup_timeouts = []
        self.tokenizers = []
        self.tokenizer_error = None
        self.change = lambda answer: None
        self.waits = []

    def model_info(self, repo, timeout):
        self.looked_up.append(repo)
        self.lookup_timeouts.append(timeout)
        if isinstance(self.files, Exception):
            raise self.files
        return types.SimpleNamespace(siblings=[types.SimpleNamespace(rfilename=name) for name in self.files],
                                     card_data=self.card)

    def file_system(self, **kwargs):
        return FileSystem(self, kwargs)

    def get(self, url, **kwargs):
        self.gets.append((url, kwargs))
        assert len(self.gets) < 100, "the tries do not end"
        if isinstance(self.status, Exception):
            raise self.status
        answer = Download(self)
        requested = kwargs["headers"].get("Range")
        if requested and answer.status_code == 200:
            answer.start = int(requested[len("bytes="):-1])
            answer.status_code = 206
            answer.headers = {"Content-Range": f"bytes {answer.start}-{len(CONTENT) - 1}/{len(CONTENT)}"}
        self.change(answer)
        return answer


class FileSystem:
    def __init__(self, hub, options):
        self.hub, self.options = hub, options

    def info(self, path, refresh=False, expand_info=False):
        self.hub.asked.append((path, refresh, self.options))
        if isinstance(self.hub.info, Exception):
            raise self.hub.info
        # With refresh=True, huggingface_hub leaves the key out if expand_info is not set
        return {key: value for key, value in self.hub.info.items() if expand_info or key != "lfs"}


class Download:
    def __init__(self, hub):
        self.hub, self.status_code, self.headers, self.start = hub, hub.status, {}, 0

    def __bool__(self):
        return self.status_code < 400

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.hub.closed += 1

    def iter_content(self, chunk_size):
        position = 0
        for chunk in self.hub.chunks:
            if isinstance(chunk, Exception):
                raise chunk
            position += len(chunk)
            if position > self.start:
                yield chunk[max(0, self.start - position + len(chunk)):]


def _hub_url(repo_id, filename):
    if repo_id.count("/") > 1 or "@" in repo_id:
        raise ValueError(repo_id)
    return f"https://hub.example/{repo_id}/{filename}"


def _fake_hub(server, models, monkeypatch):
    fake = HuggingFace()

    def load_tokenizer(model_name):
        """Reads the repository from the Modelfile and saves tokenizer/, as the real one."""
        repo = server.read_modelfile((models / model_name / "Modelfile").read_text())["HUGGINGFACE_PATH"]
        fake.tokenizers.append(repo)
        if fake.tokenizer_error:
            raise OSError(f"failed for {SIGNED_URL}") from fake.tokenizer_error
        (models / model_name / "tokenizer").mkdir()
        (models / model_name / "tokenizer" / "chat_template.jinja").write_text("tools enable_thinking")

    monkeypatch.setattr(sys.modules["rkllama.api.server_utils"], "EndpointHandler",
                        types.SimpleNamespace(load_tokenizer=load_tokenizer), raising=False)
    monkeypatch.setattr(server, "HfApi", lambda: fake)
    monkeypatch.setattr(server, "HfFileSystem", fake.file_system)
    return fake


@pytest.fixture
def hub(server, models, monkeypatch):
    fake = _fake_hub(server, models, monkeypatch)
    monkeypatch.setattr(server, "hf_hub_url", _hub_url)
    monkeypatch.setattr(server.requests, "get", fake.get)
    monkeypatch.setattr(server.time, "sleep", fake.waits.append)
    monkeypatch.setattr(server, "WAIT_SECONDS", 0.01)
    return fake


@pytest.fixture
def models(tree):
    return tree / "models"


@pytest.fixture
def old_model(models):
    (models / "m").mkdir()
    (models / "m" / "f.rkllm").write_bytes(b"old")
    (models / "m" / "Modelfile").write_text(OLD_MODELFILE)
    return models / "m"


def _api_pull(server, monkeypatch, **body):
    monkeypatch.setattr(server, "request", FakeRequest("/api/pull", {"model": "o/r/f.rkllm/m", **body}))
    return server.pull_model_ollama()


def _legacy_pull(server, monkeypatch, **body):
    monkeypatch.setattr(server, "request", FakeRequest("/pull", {"model": "o/r/f.rkllm/m", **body}))
    return server.pull_model()


PART = f"{SHA256}.part"


def _ranges(hub):
    return [kwargs["headers"].get("Range") for _, kwargs in hub.gets]


def _with_part(before, content):
    """The snapshot `before` with an unfinished file in the models directory."""
    return sorted([*before, (f"root/models/{PART}", content)])


def _assert_pulled(model_dir, repo="o/r"):
    assert sorted(p.name for p in model_dir.iterdir()) == ["Modelfile", "f.rkllm", "tokenizer"]
    assert (model_dir / "f.rkllm").read_bytes() == CONTENT
    assert f'\nFROM="f.rkllm"\n\nHUGGINGFACE_PATH="{repo}"\n' in (model_dir / "Modelfile").read_text()


def test_a_stream_has_one_json_line_for_each_percent(server, monkeypatch, hub, models):
    response = _api_pull(server, monkeypatch)
    assert response.content_type == "application/x-ndjson"
    lines = list(response.response)
    assert all(line.endswith("\n") and line.count("\n") == 1 for line in lines)
    events = [json.loads(line) for line in lines]
    assert events[0] == {"status": "pulling manifest"}
    assert events[-3:] == [{"status": "verifying sha256 digest"}, {"status": "tokenizer repository: o/r"},
                           {"status": "success"}]
    assert hub.lookup_timeouts == [10]
    # 5 bytes are 0 %, and then each percent has 10 bytes
    assert events[1:-3] == [{"status": "pulling f.rkllm", "digest": f"sha256:{SHA256}", "total": 1000, "completed": n}
                            for n in [5, *range(10, 1001, 10)]]
    _assert_pulled(models / "m")
    assert hub.closed == 1


@pytest.mark.parametrize("pull", [_api_pull, _legacy_pull], ids=["/api/pull", "/pull"])
def test_a_file_without_a_published_sha256_has_no_digest(server, monkeypatch, hub, models, pull):
    hub.info["lfs"] = None
    answer = "".join(pull(server, monkeypatch).response)
    assert "digest" not in answer and "rror" not in answer
    _assert_pulled(models / "m")


def test_the_hash_reads_the_file_in_parts(server, tmp_path):
    big = tmp_path / "big"
    big.write_bytes(bytes(16 * 1024 * 1024))
    tracemalloc.start()
    try:
        sha256 = server.file_sha256(big)
        assert tracemalloc.get_traced_memory()[1] < 4 * 1024 * 1024
    finally:
        tracemalloc.stop()
    assert sha256 == hashlib.sha256(bytes(16 * 1024 * 1024)).hexdigest()


def test_a_client_drop_before_the_check_changes_nothing(server, monkeypatch, hub, old_model, tmp_path):
    before = _snapshot_with_content(tmp_path)
    hashed = []
    monkeypatch.setattr(server, "file_sha256", lambda path: hashed.append(path) or SHA256)
    stream = _api_pull(server, monkeypatch).response
    assert next(line for line in stream if line == '{"status": "verifying sha256 digest"}\n')
    assert hashed == [] and list(tmp_path.rglob("*.part"))
    stream.close()
    assert _snapshot_with_content(tmp_path) == _with_part(before, CONTENT)


def test_a_pull_asks_for_fresh_metadata_and_bounds_the_wait(server, monkeypatch, hub):
    list(_api_pull(server, monkeypatch).response)
    assert hub.asked == [("o/r/f.rkllm", True, {"skip_instance_cache": True})]
    [(url, kwargs)] = hub.gets
    assert url == "https://hub.example/o/r/f.rkllm"
    connect, read = kwargs["timeout"]
    assert kwargs["stream"] is True and 0 < connect and 0 < read


def test_stream_false_is_one_object(server, monkeypatch, hub, models):
    response, status = _api_pull(server, monkeypatch, stream=False)
    assert (status, json.loads(response.response)) == (200, {"status": "success"})
    _assert_pulled(models / "m")


def test_stream_null_is_a_stream(server, monkeypatch, hub):
    assert len(list(_api_pull(server, monkeypatch, stream=None).response)) > 1


@pytest.mark.parametrize("body, name", [({"model": "o/r/f.rkllm"}, "f.rkllm"),
                                        ({"model": None, "name": "o/r/f.rkllm/legacy"}, "legacy"),
                                        ({"name": "x/y/z/other"}, "m"),
                                        ({"model_name": "own"}, "own")])
def test_the_local_name_comes_from_the_body(server, monkeypatch, hub, models, body, name):
    list(_api_pull(server, monkeypatch, **body).response)
    assert sorted(p.name for p in models.iterdir()) == sorted({"good", name})


def test_a_pull_replaces_an_existing_model_and_its_modelfile(server, monkeypatch, hub, old_model):
    list(_api_pull(server, monkeypatch).response)
    _assert_pulled(old_model)


@pytest.mark.parametrize("name", ["gemma4", "library/gemma4:latest"])
def test_an_ollama_registry_name_is_400(server, monkeypatch, hub, name):
    with pytest.raises(server.ApiError) as info:
        _api_pull(server, monkeypatch, model=name)
    assert info.value.status == 400
    assert name in info.value.message and "<owner>/<repo>/[<folder>/]<file>" in info.value.message
    assert hub.asked == []


@pytest.mark.parametrize("path", ['o"/r/f.rkllm/m', 'o/r"/f.rkllm/m', 'o/r/f".rkllm/m', "o/r/f\\.rkllm/m",
                                  "o/r/f\n.rkllm/m", "o/r//f.rkllm/m", "//f.rkllm/m", "o/r/./f.rkllm/m",
                                  "o/r/../f.rkllm/m", "../r/f.rkllm/m", "o/r/a/../f.rkllm/m", 'o/r/a"/f.rkllm/m'])
def test_a_path_that_does_not_fit_the_modelfile_is_400(server, monkeypatch, hub, tmp_path, path):
    before = _snapshot_with_content(tmp_path)
    with pytest.raises(server.ApiError) as info:
        _api_pull(server, monkeypatch, model=path)
    assert (info.value.status, info.value.message.partition(":")[0]) == (400, "Invalid path")
    assert hub.asked == [] and _snapshot_with_content(tmp_path) == before


def _set_missing(hub, server):
    hub.info = FileNotFoundError("o/r/f.rkllm (repository not found)")


def _set_directory(hub, server):
    hub.info = {"type": "directory", "size": 0}


def _set_empty(hub, server):
    hub.info = {"type": "file", "size": 0}


def _set_info_status(status):
    def set_status(hub, server):
        hub.info = server.requests.HTTPError(f"{status} for url {SIGNED_URL}", response=Download(HuggingFace()))
        hub.info.response.status_code = status
    return set_status


def _set_info_crash(hub, server):
    hub.info = RuntimeError("/abs/path")


def _set_get_status(status):
    def set_status(hub, server):
        hub.status = status
    return set_status


def _set_get_timeout(hub, server):
    hub.status = server.requests.ConnectTimeout(f"timeout for {SIGNED_URL}")


NOT_FOUND = "File 'f.rkllm' of 'o/r' does not exist at Hugging Face or is not accessible"
INTERNAL = "Internal server error; details are in the rkllama server log"
FAILS_BEFORE = {
    "missing": (_set_missing, 404, NOT_FOUND),
    "directory": (_set_directory, 404, NOT_FOUND),
    "empty file": (_set_empty, 500, "Unable to retrieve file size."),
    "info 403": (_set_info_status(403), 404, "Hugging Face answered HTTP 403 for 'f.rkllm' of 'o/r'"),
    "info 503": (_set_info_status(503), 500, "Hugging Face answered HTTP 503 for 'f.rkllm' of 'o/r'"),
    "info crash": (_set_info_crash, 500, INTERNAL),
    "get 401": (_set_get_status(401), 404, "Hugging Face answered HTTP 401 for 'f.rkllm' of 'o/r'"),
    "get 403": (_set_get_status(403), 404, "Hugging Face answered HTTP 403 for 'f.rkllm' of 'o/r'"),
    "get 404": (_set_get_status(404), 404, "Hugging Face answered HTTP 404 for 'f.rkllm' of 'o/r'"),
    "get 500": (_set_get_status(500), 500, "Hugging Face answered HTTP 500 for 'f.rkllm' of 'o/r'"),
    "get timeout": (_set_get_timeout, 500, "Download of 'f.rkllm' from 'o/r' failed: ConnectTimeout"),
}


@pytest.mark.parametrize("existing", [False, True], ids=["new", "existing"])
@pytest.mark.parametrize("stream", [True, False], ids=["stream", "non-stream"])
@pytest.mark.parametrize("case", FAILS_BEFORE)
def test_a_failure_before_the_download_is_a_status(server, monkeypatch, request, caplog, hub, tmp_path, case, stream,
                                                   existing):
    set_up, status, message = FAILS_BEFORE[case]
    set_up(hub, server)
    if existing:
        request.getfixturevalue("old_model")
    before = _snapshot_with_content(tmp_path)
    with pytest.raises(server.ApiError) as info:
        _api_pull(server, monkeypatch, stream=stream)
    assert (info.value.status, info.value.message) == (status, message)
    assert _snapshot_with_content(tmp_path) == before
    assert "secret" not in caplog.text


@pytest.mark.parametrize("case", FAILS_BEFORE)
def test_the_legacy_pull_reports_a_failure_before_the_download_as_an_error_line(server, monkeypatch, hub, case):
    set_up, _, message = FAILS_BEFORE[case]
    set_up(hub, server)
    assert list(_legacy_pull(server, monkeypatch).response) == [f"Error: {message}\n"]


def _set_short_body(hub, server, monkeypatch):
    hub.chunks = CHUNKS[:-1]


def _set_long_body(hub, server, monkeypatch):
    hub.chunks = [*CHUNKS, b"x"]


def _set_other_bytes(hub, server, monkeypatch):
    hub.chunks = [*CHUNKS[:-1], b"56780"]


def _set_broken_connection(hub, server, monkeypatch):
    hub.chunks = [*CHUNKS[:50], server.requests.ConnectionError(f"reset, {SIGNED_URL}")]


def _set_crash(hub, server, monkeypatch):
    hub.chunks = [*CHUNKS[:50], RuntimeError("/abs/path")]


def _set_full_disk_at_the_modelfile(hub, server, monkeypatch):
    _fill_disk(server, monkeypatch)  # the download is not a text file, so it succeeds


FAILS_AFTER = {
    "short": (_set_short_body, "Download of 'f.rkllm' from 'o/r' is incomplete: 995 of 1000 bytes", CONTENT[:-5]),
    "long": (_set_long_body, "Download of 'f.rkllm' from 'o/r' is incomplete: 1001 of 1000 bytes", None),
    "other bytes": (_set_other_bytes, f"digest mismatch, file must be downloaded again: want sha256:{SHA256}, "
                                      f"got sha256:{hashlib.sha256(CONTENT[:-1] + b'0').hexdigest()}", None),
    "connection": (_set_broken_connection, "Download of 'f.rkllm' from 'o/r' failed: ConnectionError",
                   CONTENT[:250]),
    "crash": (_set_crash, INTERNAL, CONTENT[:250]),
    "full disk": (_set_full_disk_at_the_modelfile, INTERNAL, CONTENT),
}


@pytest.mark.parametrize("existing", [False, True], ids=["new", "existing"])
@pytest.mark.parametrize("case", FAILS_AFTER)
def test_a_failure_in_the_download_is_the_last_line(server, monkeypatch, request, caplog, hub, tmp_path, case,
                                                    existing):
    set_up, message, stays = FAILS_AFTER[case]
    set_up(hub, server, monkeypatch)
    if existing:
        request.getfixturevalue("old_model")
    before = _snapshot_with_content(tmp_path)
    events = [json.loads(line) for line in _api_pull(server, monkeypatch).response]
    assert events[-1] == {"error": message}
    assert {"status": "success"} not in events and any("completed" in event for event in events)
    assert _snapshot_with_content(tmp_path) == (_with_part(before, stays) if stays else before)
    assert hub.closed == len(hub.gets) == (6 if case in ("short", "connection") else 1)
    assert "secret" not in caplog.text


@pytest.mark.parametrize("case", FAILS_AFTER)
def test_a_failure_in_the_download_without_a_stream_is_500(server, monkeypatch, hub, case):
    set_up, message, _ = FAILS_AFTER[case]
    set_up(hub, server, monkeypatch)
    with pytest.raises(server.ApiError) as info:
        _api_pull(server, monkeypatch, stream=False)
    assert (info.value.status, info.value.message) == (500, message)


def test_an_unexpected_exception_has_its_traceback_in_the_log(server, monkeypatch, caplog, hub):
    _set_crash(hub, server, monkeypatch)
    list(_api_pull(server, monkeypatch).response)
    [record] = [r for r in caplog.records if r.name == "rkllama.server"]
    assert record.levelno == logging.ERROR and record.exc_info[1] is hub.chunks[-1]


@pytest.mark.parametrize("existing", [False, True], ids=["new", "existing"])
@pytest.mark.parametrize("pull", [_api_pull, _legacy_pull], ids=["/api/pull", "/pull"])
def test_a_client_drop_removes_the_partial_download(server, monkeypatch, request, hub, tmp_path, pull, existing):
    if existing:
        request.getfixturevalue("old_model")
    before = _snapshot_with_content(tmp_path)
    stream = pull(server, monkeypatch).response
    for _ in range(5):
        next(stream)
    stream.close()
    [part] = tmp_path.rglob("*.part")
    size = part.stat().st_size
    assert 0 < size < 100 and _snapshot_with_content(tmp_path) == _with_part(before, CONTENT[:size])
    assert hub.closed == 1


@pytest.mark.parametrize("existing", [False, True], ids=["new", "existing"])
def test_a_client_that_leaves_stops_a_pull_without_a_stream(server, monkeypatch, request, hub, tmp_path, existing):
    if existing:
        request.getfixturevalue("old_model")
    before = _snapshot_with_content(tmp_path)
    sent = []
    server_utils = sys.modules["rkllama.api.server_utils"]
    monkeypatch.setattr(server_utils, "_client_socket", lambda: "socket")
    monkeypatch.setattr(server_utils, "_peer_closed", lambda sock: sock == "socket" and len(sent) > 5)

    def chunks():
        for chunk in CHUNKS:
            sent.append(chunk)
            yield chunk

    hub.chunks = chunks()
    with pytest.raises(server.ApiError) as info:
        _api_pull(server, monkeypatch, stream=False)
    assert info.value.status == 499
    assert len(sent) < 10
    assert _snapshot_with_content(tmp_path) == _with_part(before, b"".join(sent))


def test_a_repository_name_that_hugging_face_refuses_is_400(server, monkeypatch, hub):
    def refuse(repo_id, filename):
        raise ValueError(repo_id)

    monkeypatch.setattr(server, "hf_hub_url", refuse)
    with pytest.raises(server.ApiError) as info:
        _api_pull(server, monkeypatch, model="o/r@main/f.rkllm/m")
    assert (info.value.status, info.value.message.partition(":")[0]) == (400, "Invalid path")
    assert hub.asked == []


def test_a_part_file_that_cannot_be_removed_does_not_hide_the_error(server, monkeypatch, hub):
    def remove(path):
        raise OSError("read-only")

    hub.chunks = CHUNKS[:3]
    monkeypatch.setattr(server.os, "remove", remove)
    assert "incomplete" in json.loads(list(_api_pull(server, monkeypatch).response)[-1])["error"]


def _refuse_the_model_file(source, target):
    raise OSError(5, "Input/output error")


def test_a_model_file_that_cannot_be_replaced_leaves_no_temporary_file(server, monkeypatch, hub, tmp_path, models):
    before = _snapshot_with_content(tmp_path)
    monkeypatch.setattr(server.os, "replace", _refuse_the_model_file)
    monkeypatch.setattr(server.os, "link", _refuse_a_hard_link)
    monkeypatch.setattr(server.shutil, "copyfile", lambda *paths: pytest.fail("a copy on the same disk"))
    assert json.loads(list(_api_pull(server, monkeypatch).response)[-1]) == {"error": INTERNAL}
    assert _snapshot_with_content(tmp_path) == _with_part(before, CONTENT)


def test_what_is_in_the_way_of_a_model_is_refused_before_the_download(server, monkeypatch, hub, tmp_path, models):
    (models / "m").write_text("x")
    (models / "link").symlink_to("missing target")
    (models / "folder" / "f.rkllm").mkdir(parents=True)
    before = _snapshot_with_content(tmp_path)
    for name, reason in (("m", "is a file or a link"), ("link", "is a file or a link"), ("folder", "is a folder")):
        with pytest.raises(server.ApiError) as info:
            _api_pull(server, monkeypatch, model_name=name)
        assert info.value.status == 500, name
        assert f"'{name}'" in info.value.message and reason in info.value.message
        assert str(tmp_path) not in info.value.message
    assert hub.gets == [] and _snapshot_with_content(tmp_path) == before


def test_links_that_do_not_hinder_the_pull_are_allowed(server, monkeypatch, hub, tmp_path, models):
    folder, other = tmp_path / "elsewhere", tmp_path / "other"
    folder.mkdir(), other.mkdir()
    (models / "m").symlink_to(folder)
    (folder / "f.rkllm").symlink_to(other)
    _completed(_api_pull(server, monkeypatch))
    assert (models / "m").is_symlink() and not (folder / "f.rkllm").is_symlink() and not list(other.iterdir())
    _assert_pulled(folder)


def test_a_pull_on_one_disk_makes_no_copy(server, monkeypatch, hub, models):
    monkeypatch.setattr(server.os, "link", _refuse_a_hard_link)
    monkeypatch.setattr(server.shutil, "copyfile", lambda *paths: pytest.fail("a copy on the same disk"))
    _completed(_api_pull(server, monkeypatch))
    _assert_pulled(models / "m")


def test_two_pulls_of_one_model_do_not_share_a_file(server, monkeypatch, hub, models):
    """Without a published SHA-256."""
    hub.info["lfs"] = None
    first, second = (_open_pull(server, monkeypatch) for _ in range(2))
    for _ in range(5):
        next(first), next(second)
    assert len(list(models.glob("*.part"))) == 2
    first.close()
    assert _last(second) == {"status": "success"}
    _assert_pulled(models / "m")
    assert not list(models.glob("*.part")) and _ranges(hub) == [None, None]


LIMIT_SECONDS = 10


def _in_thread(function):
    """Run `function` in a thread. Returns a function that waits for its result or exception, with a limit."""
    future = concurrent.futures.Future()

    def run():
        try:
            future.set_result(function())
        except BaseException as e:
            future.set_exception(e)

    # Not an executor, because Python waits for its threads at the exit
    threading.Thread(target=run, daemon=True).start()
    return lambda: future.result(LIMIT_SECONDS)


class _Lines:
    """The lines of a pull, with a limit for the wait for each line and for the number of lines."""

    def __init__(self, stream):
        self.stream, self.number = iter(stream), 0

    def __iter__(self):
        return self

    def __next__(self):
        self.number += 1
        assert self.number < 1000, "the pull does not end"
        line = _in_thread(lambda: next(self.stream, None))()
        if line is None:
            raise StopIteration
        return line

    def close(self):
        self.stream.close()


def _open_pull(server, monkeypatch, path="o/r/f.rkllm/m", pull=_api_pull):
    return _Lines(_in_thread(lambda: pull(server, monkeypatch, model=path))().response)


def _pulls(server, monkeypatch, names, pull=_api_pull, repos=("o/r",) * 3):
    """The streams of pulls of one file. The first one receives the file and is at 1 %."""
    streams = []
    for name, repo in zip(names, repos):
        streams.append(_open_pull(server, monkeypatch, f"{repo}/f.rkllm/{name}", pull))
        for _ in range(3):
            next(streams[-1])
    return streams


def _last(stream):
    return json.loads(list(stream)[-1])


def _wait_until(condition):
    end = time.monotonic() + LIMIT_SECONDS / 2
    while not condition():
        assert time.monotonic() < end
        threading.Event().wait(0.005)


def _assert_no_download(server, models, part=None):
    """No pull uses a file, and the models directory has only `part`."""
    assert server._downloads == {}
    assert [p.read_bytes() for p in models.glob("*.part")] == ([] if part is None else [part])


@pytest.mark.parametrize("pull", [_api_pull, _legacy_pull], ids=["/api/pull", "/pull"])
def test_two_pulls_of_one_file_share_the_download(server, monkeypatch, hub, models, pull):
    hashed, file_sha256 = [], server.file_sha256
    monkeypatch.setattr(server, "file_sha256", lambda path: hashed.append(path) or file_sha256(path))
    first, second = _pulls(server, monkeypatch, "mn", pull)
    assert next(line for line in first if '"completed": 500}' in line or line == "50%\n") == next(second)
    # A line comes also without new bytes, because only a line shows that the client left
    assert '"completed": 500}' in (line := next(second)) or line == "50%\n"
    first_end = _in_thread(lambda: list(first))
    lines = list(second)
    assert "rror" not in "".join(first_end() + lines)
    if pull is _api_pull:
        assert json.loads(lines[-1]) == json.loads(first_end()[-1]) == {"status": "success"}
    assert _ranges(hub) == [None] and len(hashed) == 1
    _assert_pulled(models / "m"), _assert_pulled(models / "n")
    assert (models / "m" / "f.rkllm").samefile(models / "n" / "f.rkllm")
    _assert_no_download(server, models)


def test_another_pull_goes_on_if_the_client_of_the_receiver_leaves(server, monkeypatch, hub, models):
    first, second, third = _pulls(server, monkeypatch, "mno")
    # The end of the first pull wakes the others
    monkeypatch.setattr(server, "WAIT_SECONDS", 6 * LIMIT_SECONDS)
    second_end, third_end = (_in_thread(lambda stream=stream: _last(stream)) for stream in (second, third))
    reset = [server.requests.ConnectionError("reset")]
    hub.change = lambda answer: setattr(hub, "chunks", reset if len(hub.gets) == 2 else CHUNKS)
    first.close()
    assert second_end() == third_end() == {"status": "success"}
    # The new receiver tries again after a network error, because the download has started
    assert _ranges(hub) == [None, "bytes=10-", "bytes=10-"] and len(hub.waits) == 1
    _assert_pulled(models / "n"), _assert_pulled(models / "o")
    assert not (models / "m").exists()
    _assert_no_download(server, models)


def test_the_receiver_closes_the_file_before_another_pull_opens_it(server, monkeypatch, hub, models):
    first, second = _pulls(server, monkeypatch, "mn")
    [download] = server._downloads.values()
    receiver, at_release = download.receiver, []

    def release():
        at_release.append((hub.closed, (models / PART).stat().st_size))
        receiver.release()

    download.receiver = types.SimpleNamespace(acquire=receiver.acquire, release=release)
    first.close()
    assert at_release == [(1, 10)]
    second.close()
    _assert_no_download(server, models, CONTENT[:10])


def test_the_download_stops_when_the_last_client_leaves(server, monkeypatch, hub, models):
    first, second = _pulls(server, monkeypatch, "mn")
    second.close()
    assert '"completed": 20}' in next(first)
    second, = _pulls(server, monkeypatch, "n")
    first.close()
    assert '"completed": 20}' in next(second) and '"completed": 25}' in next(second)
    second.close()
    assert _ranges(hub) == [None, "bytes=20-"] and hub.closed == 2
    _assert_no_download(server, models, CONTENT[:25])
    assert not (models / "m").exists() and not (models / "n").exists()


def test_a_client_that_leaves_before_the_check_leaves_the_check_to_another_pull(server, monkeypatch, hub, models):
    first, second = _pulls(server, monkeypatch, "mn")
    assert next(line for line in first if "verifying" in line)
    assert "verifying" in next(second)
    first.close()
    lines = list(second)
    assert json.loads(lines[-1]) == {"status": "success"} and "completed" not in "".join(lines)
    assert _ranges(hub) == [None]
    _assert_pulled(models / "n")
    _assert_no_download(server, models)


def test_a_waiting_pull_without_a_stream_notices_that_its_client_left(server, monkeypatch, hub, models):
    first, = _pulls(server, monkeypatch, "m")
    server_utils = sys.modules["rkllama.api.server_utils"]
    monkeypatch.setattr(server_utils, "_client_socket", lambda: "socket")
    monkeypatch.setattr(server_utils, "_peer_closed", lambda sock: True)
    with pytest.raises(server.ApiError) as info:
        _in_thread(lambda: _api_pull(server, monkeypatch, stream=False))()
    assert info.value.status == 499
    assert _last(first) == {"status": "success"} and _ranges(hub) == [None]
    _assert_no_download(server, models)


def test_an_error_of_the_download_reaches_each_waiting_client(server, monkeypatch, hub, models):
    hub.chunks = [*CHUNKS[:-1], b"56780"]
    first, second, third = _pulls(server, monkeypatch, "mno")
    error = _last(first)
    assert "digest mismatch" in error["error"] and not list(models.glob("*.part"))
    # The other two still have the old download
    hub.chunks = CHUNKS
    new, = _pulls(server, monkeypatch, "p")
    assert _last(second) == _last(third) == error and _ranges(hub) == [None, None]
    assert _last(new) == {"status": "success"} and len(hub.gets) == 2
    _assert_pulled(models / "p")
    _assert_no_download(server, models)


def test_an_unexpected_error_of_the_receiver_ends_each_waiting_pull(server, monkeypatch, hub, models):
    hub.chunks = [*CHUNKS[:50], OSError(28, "No space left on device")]
    for stream in _pulls(server, monkeypatch, "mno"):
        assert _last(stream) == {"error": INTERNAL}
    assert _ranges(hub) == [None]
    _assert_no_download(server, models, CONTENT[:250])


def test_an_error_names_the_repository_that_was_asked(server, monkeypatch, hub, models):
    def refuses_the_range(answer):
        answer.status_code = 403 if answer.start else 200

    lost = [*CHUNKS[:50], server.requests.ConnectionError("reset")]
    for chunks, change, message in (
            (CHUNKS[:50], lambda answer: None, "Download of 'f.rkllm' from 'x/one' is incomplete: 250 of 1000 bytes"),
            (lost, lambda answer: None, "Download of 'f.rkllm' from 'x/one' failed: ConnectionError"),
            (lost, refuses_the_range, "Hugging Face answered HTTP 403 for 'f.rkllm' of 'x/one'")):
        hub.chunks, hub.change = chunks, change
        first, second = _pulls(server, monkeypatch, "mn", repos=("x/one", "y/two"))
        assert _last(first) == _last(second) == {"error": message}
        assert not any("y/two" in url for url, _ in hub.gets)
        _assert_no_download(server, models, CONTENT[:250])
        (models / PART).unlink()


def test_an_error_before_the_download_is_a_status_for_each_client(server, monkeypatch, hub, models):
    def refuse(answer):
        _wait_until(lambda: [download.pulls for download in server._downloads.values()] == [2])
        answer.status_code = 403

    def status_and_message(repo):
        with pytest.raises(server.ApiError) as info:
            _api_pull(server, monkeypatch, model=f"{repo}/f.rkllm/m")
        return info.value.status, info.value.message

    hub.change = refuse
    first = _in_thread(lambda: status_and_message("x/gated"))
    _wait_until(lambda: hub.gets)
    second = _in_thread(lambda: status_and_message("y/open"))
    assert first() == second() == (404, "Hugging Face answered HTTP 403 for 'f.rkllm' of 'x/gated'")
    assert len(hub.gets) == 1
    # A new pull asks its own repository
    hub.change = lambda answer: None
    assert _last(_open_pull(server, monkeypatch, "y/open/f.rkllm/m")) == {"status": "success"}
    _assert_no_download(server, models)


def test_three_pulls_into_one_model_leave_no_second_name_of_the_file(server, monkeypatch, hub, models):
    streams = _pulls(server, monkeypatch, "mmm")
    for stream in streams:
        assert _last(stream) == {"status": "success"}
        assert len(list(models.glob("*.part"))) == (stream is not streams[-1])
        _assert_pulled(models / "m")
    assert _ranges(hub) == [None]
    _assert_no_download(server, models)


def test_a_pull_copies_the_file_if_a_hard_link_is_not_possible(server, monkeypatch, hub, models):
    monkeypatch.setattr(server.os, "link", _refuse_a_hard_link)
    for stream in _pulls(server, monkeypatch, "mn"):
        assert _last(stream) == {"status": "success"}
    _assert_pulled(models / "m"), _assert_pulled(models / "n")
    assert not (models / "m" / "f.rkllm").samefile(models / "n" / "f.rkllm")
    _assert_no_download(server, models)


def test_the_file_goes_if_the_last_pull_fails_after_another_one_has_the_model(server, monkeypatch, hub, models):
    first, second = _pulls(server, monkeypatch, "mn")
    assert _last(first) == {"status": "success"}
    # A pull that comes now needs no download
    third, = _pulls(server, monkeypatch, "o")
    assert _last(third) == {"status": "success"} and _ranges(hub) == [None]
    _fill_disk(server, monkeypatch)
    # Another pull can use the empty folder, so only the holder of the lock removes it
    locked, rmdir = [], os.rmdir
    monkeypatch.setattr(server.os, "rmdir",
                        lambda path: locked.append(server._install_locks[path].locked()) or rmdir(path))
    assert _last(second) == {"error": INTERNAL} and not (models / "n").exists() and locked == [True]
    _assert_pulled(models / "m"), _assert_pulled(models / "o")
    _assert_no_download(server, models)


def test_two_pulls_that_fail_leave_no_folder_of_a_new_model(server, monkeypatch, hub, models):
    class Lock:
        """The first pull asks for the lock again, to remove the folder, when the second one has given it back. The
        second one goes on after that."""
        def __init__(self):
            self.lock, self.asked, self.released = threading.Lock(), 0, 0

        def __enter__(self):
            self.asked += 1
            if self.asked == 3:
                _wait_until(lambda: self.released == 2)
            self.lock.acquire()

        def __exit__(self, *exc):
            self.lock.release()
            self.released += 1
            if self.released == 2:
                _wait_until(lambda: removed)

    def fail(download, target):
        _wait_until(lambda: lock.asked >= 2)
        raise OSError(28, "No space left on device")

    def remove(path):
        try:
            rmdir(path)
        finally:
            removed.append(path)

    lock, removed, rmdir = Lock(), [], os.rmdir
    server._install_locks[str(models / "m")] = lock
    monkeypatch.setattr(server, "_place_file", fail)
    monkeypatch.setattr(server.os, "rmdir", remove)
    first, second = (_in_thread(lambda stream=stream: _last(stream)) for stream in _pulls(server, monkeypatch, "mm"))
    assert first() == second() == {"error": INTERNAL}
    assert removed == [str(models / "m")] and not (models / "m").exists()
    _assert_no_download(server, models, CONTENT)


def test_a_pull_that_has_its_model_needs_the_unfinished_file_no_more(server, monkeypatch, hub, models):
    first, second = _pulls(server, monkeypatch, "mn")
    assert next(line for line in first if "tokenizer repository" in line)
    assert _last(second) == {"status": "success"}
    _assert_no_download(server, models)
    assert _last(first) == {"status": "success"}


def test_a_pull_that_comes_after_the_move_of_the_file_downloads_it(server, monkeypatch, hub, models, old_model):
    def pull_another_name(model_dir):
        ends.append(_last(_open_pull(server, monkeypatch, "o/r/f.rkllm/n")))

    ends = []
    (old_model / "Modelfile").write_text(OLD_MODELFILE.replace("f.rkllm", "old.rkllm"))
    monkeypatch.setattr(server, "_set_tokenizer_aside", pull_another_name)
    assert _last(_open_pull(server, monkeypatch)) == ends[0] == {"status": "success"}
    assert _ranges(hub) == [None, None]
    _assert_pulled(models / "m"), _assert_pulled(models / "n")
    _assert_no_download(server, models)


def test_two_pulls_into_one_model_that_end_together_make_one_backup(server, monkeypatch, hub, old_model):
    class Lock:
        def __init__(self):
            self.lock, self.asked = threading.Lock(), 0

        def __enter__(self):
            self.asked += 1
            self.lock.acquire()

        def __exit__(self, *exc):
            self.lock.release()

    def set_aside_slowly(model_dir):
        inside.append(model_dir)
        _wait_until(lambda: lock.asked == 2 or len(inside) == 2)
        return set_aside(model_dir)

    lock, inside, set_aside = Lock(), [], server._set_tokenizer_aside
    (old_model / "Modelfile").write_text(OLD_MODELFILE.replace("f.rkllm", "old.rkllm"))
    (old_model / "tokenizer").mkdir()
    (old_model / "tokenizer" / "old").write_text("by hand")
    server._install_locks[str(old_model)] = lock
    monkeypatch.setattr(server, "_set_tokenizer_aside", set_aside_slowly)
    first, second = (_in_thread(lambda stream=stream: _last(stream)) for stream in _pulls(server, monkeypatch, "mm"))
    assert first() == second() == {"status": "success"} and len(inside) == 1
    assert sorted(p.name for p in old_model.iterdir()) == ["Modelfile", "f.rkllm", "tokenizer", "tokenizer.old-1"]
    assert (old_model / "tokenizer.old-1" / "old").read_text() == "by hand"
    assert (old_model / "f.rkllm").read_bytes() == CONTENT
    _assert_no_download(server, old_model.parent)


def _completed(response):
    events = [json.loads(line) for line in response.response]
    assert events[-1] == {"status": "success"}
    return [event["completed"] for event in events if "completed" in event]


@pytest.mark.parametrize("pull", [_api_pull, _legacy_pull], ids=["/api/pull", "/pull"])
def test_a_stopped_pull_continues(server, monkeypatch, hub, models, pull):
    stopped = pull(server, monkeypatch, model="o/r/f.rkllm/other").response
    assert next(line for line in stopped if '"completed": 500}' in line or line == "50%\n")
    stopped.close()
    lines = list(pull(server, monkeypatch).response)
    assert _ranges(hub) == [None, "bytes=500-"]
    assert '"completed": 500}' in lines[1] or lines[1] == "50%\n"
    _assert_pulled(models / "m")
    assert sorted(p.name for p in models.iterdir()) == ["good", "m"]


def _ignore_the_range(answer):
    answer.status_code, answer.headers, answer.start = 200, {}, 0


def test_an_answer_that_does_not_continue_starts_from_zero(server, monkeypatch, hub, models):
    def has_another_range(answer):
        answer.headers = {"Content-Range": "bytes 501-999/1000"}

    def has_another_total(answer):
        answer.headers = {"Content-Range": "bytes 500-1000/1001"}

    def refuses_the_range(answer):
        answer.status_code = 416 if answer.start else 200

    for change, requests in ((_ignore_the_range, 1), (has_another_range, 2), (has_another_total, 2),
                             (refuses_the_range, 2)):
        (models / PART).write_bytes(b"x" * 500)
        hub.gets.clear()
        hub.change = change
        completed = _completed(_api_pull(server, monkeypatch))
        assert _ranges(hub) == ["bytes=500-", None][:requests], change
        assert completed[-1] == 1000 and 0 not in completed
        _assert_pulled(models / "m")


def test_a_file_that_became_smaller_is_downloaded_once(server, monkeypatch, hub, models):
    def has_800_bytes(answer):
        if answer.start:
            answer.status_code = 416

    def has_another_total(answer):
        answer.headers = {"Content-Range": f"bytes {answer.start}-799/800"}

    for change, status in ((has_800_bytes, 416), (has_another_total, 206)):
        hub.chunks, hub.change = CHUNKS[:160], change
        for ranges in ([None], ["bytes=800-", None]):
            hub.gets.clear()
            assert json.loads(list(_api_pull(server, monkeypatch).response)[-1]) == {
                "error": f"Hugging Face answered HTTP {status} for 'f.rkllm' of 'o/r'"}
            assert _ranges(hub) == ranges + ["bytes=800-"] * 5
            assert (models / PART).read_bytes() == CONTENT[:800]
        hub.chunks, hub.change = CHUNKS, lambda answer: None
        assert _completed(_api_pull(server, monkeypatch))[0] == 800
        _assert_pulled(models / "m")


def test_the_size_of_the_unfinished_file_decides_about_the_request(server, monkeypatch, hub, models):
    (models / PART).write_bytes(CONTENT)
    assert _completed(_api_pull(server, monkeypatch)) == [1000] and hub.gets == []
    _assert_pulled(models / "m")

    (models / PART).write_bytes(CONTENT + b"x")
    assert _completed(_api_pull(server, monkeypatch))[0] == 5 and _ranges(hub) == [None]
    _assert_pulled(models / "m")


def test_wrong_bytes_in_the_unfinished_file_are_removed(server, monkeypatch, hub, old_model, tmp_path):
    before = _snapshot_with_content(tmp_path)
    for size in (500, 1000):
        (old_model.parent / PART).write_bytes(bytes(size))
        assert "digest mismatch" in json.loads(list(_api_pull(server, monkeypatch).response)[-1])["error"]
        assert _snapshot_with_content(tmp_path) == before
    hub.gets.clear()
    _completed(_api_pull(server, monkeypatch))
    assert _ranges(hub) == [None]
    _assert_pulled(old_model)


def test_a_network_error_is_tried_again(server, monkeypatch, caplog, hub, models):
    lost = server.requests.ConnectionError(f"reset, {SIGNED_URL}")
    whole = CHUNKS
    answers = iter([[lost], [*whole[:20], lost], [*whole[:20], lost], lost, 503, [*whole[:100], lost], whole])

    def next_answer(answer):
        value = next(answers)
        if isinstance(value, Exception):
            raise value
        if value == 503:
            answer.status_code = 503
        else:
            hub.chunks = value

    hub.change = next_answer
    completed = _completed(_api_pull(server, monkeypatch))
    assert _ranges(hub) == [None, None, *["bytes=100-"] * 4, "bytes=500-"]
    # New bytes start the waits again. A line in each second shows whether the client is still there
    assert hub.waits == [1] * (1 + 1 + 2 + 4 + 8 + 1)
    assert completed.count(100) == 1 + 15 and completed.count(500) == 1 + 1
    assert completed == sorted(completed) and completed[0] == 5 and completed[-1] == 1000
    _assert_pulled(models / "m")
    assert "secret" not in caplog.text


@pytest.mark.parametrize("ranges", [True, False], ids=["Range", "no Range"])
def test_the_tries_end_without_new_bytes(server, monkeypatch, hub, ranges):
    hub.chunks = [*CHUNKS[:50], server.requests.ConnectionError("reset")]
    if not ranges:
        hub.change = _ignore_the_range
    assert "ConnectionError" in json.loads(list(_api_pull(server, monkeypatch).response)[-1])["error"]
    assert len(hub.gets) == 6 and len(hub.waits) == 1 + 2 + 4 + 8 + 16


def test_a_refusal_after_the_start_of_the_download_is_500(server, monkeypatch, hub, models):
    hub.chunks = [*CHUNKS[:50], server.requests.ConnectionError("reset")]
    for status in (401, 403, 404):
        hub.change = lambda answer: setattr(answer, "status_code", status if answer.start else 200)
        message = f"Hugging Face answered HTTP {status} for 'f.rkllm' of 'o/r'"
        with pytest.raises(server.ApiError) as info:
            _api_pull(server, monkeypatch, stream=False)
        assert (info.value.status, info.value.message) == (500, message)
        (models / PART).unlink()
        assert json.loads(list(_api_pull(server, monkeypatch).response)[-1]) == {"error": message}
        (models / PART).unlink()


def test_an_error_before_the_first_good_answer_keeps_the_unfinished_file(server, monkeypatch, hub, models):
    (models / PART).write_bytes(CONTENT[:500])
    for statuses, status in (([404], 404), ([500], 500), ([416, 500], 500), ([416, 206], 500)):
        hub.gets.clear()
        answers = iter(statuses)
        hub.change = lambda answer: setattr(answer, "status_code", next(answers))
        with pytest.raises(server.ApiError) as info:
            _api_pull(server, monkeypatch)
        assert (info.value.status, _ranges(hub)) == (status, ["bytes=500-", None][:len(statuses)])
    assert hub.waits == []
    assert (models / PART).read_bytes() == CONTENT[:500]


def test_a_full_disk_is_not_tried_again_and_keeps_the_file(server, monkeypatch, hub, models):
    def full_disk_open(path, mode="r", *args, **kwargs):
        file = open(path, mode, *args, **kwargs)
        if mode in ("wb", "ab"):
            write = file.write

            def write_or_fail(chunk):
                if file.tell() >= 300:
                    raise OSError(28, "No space left on device")
                return write(chunk)

            file.write = write_or_fail
        return file

    with monkeypatch.context() as patch:
        patch.setattr(server, "open", full_disk_open, raising=False)
        assert json.loads(list(_api_pull(server, monkeypatch).response)[-1]) == {"error": INTERNAL}
    assert len(hub.gets) == 1 and hub.waits == []
    assert (models / PART).read_bytes() == CONTENT[:300]
    assert _completed(_api_pull(server, monkeypatch))[0] == 300
    _assert_pulled(models / "m")


def test_a_client_that_leaves_in_a_wait_stops_the_pull(server, monkeypatch, hub, models):
    hub.chunks = [*CHUNKS[:50], server.requests.ConnectionError("reset")]
    server_utils = sys.modules["rkllama.api.server_utils"]
    monkeypatch.setattr(server_utils, "_client_socket", lambda: "socket")
    monkeypatch.setattr(server_utils, "_peer_closed", lambda sock: len(hub.waits) == 5)
    with pytest.raises(server.ApiError) as info:
        _api_pull(server, monkeypatch, stream=False)
    assert info.value.status == 499 and len(hub.waits) == 5 and len(hub.gets) == 3
    assert (models / PART).read_bytes() == CONTENT[:250]


def _refuse_a_hard_link(source, target):
    raise OSError(1, "Operation not permitted")


def _put_each_folder_on_its_own_disk(server, monkeypatch):
    replace = os.replace

    def replace_on_one_disk(source, target):
        if os.path.dirname(source) != os.path.dirname(target):
            raise OSError(18, "Cross-device link")
        replace(source, target)

    monkeypatch.setattr(server.os, "replace", replace_on_one_disk)
    monkeypatch.setattr(server.os, "link", _refuse_a_hard_link)


def test_a_copy_that_fails_leaves_only_the_unfinished_file(server, monkeypatch, hub, old_model, tmp_path):
    def copy_to_a_full_disk(source, target):
        with open(target, "wb") as f:
            f.write(CONTENT[:300])
        copies.append(target)
        raise OSError(28, "No space left on device")

    copies = []
    before = _snapshot_with_content(tmp_path)
    _put_each_folder_on_its_own_disk(server, monkeypatch)
    monkeypatch.setattr(server.shutil, "copyfile", copy_to_a_full_disk)
    assert json.loads(list(_api_pull(server, monkeypatch).response)[-1]) == {"error": INTERNAL}
    assert len(copies) == 1 and _snapshot_with_content(tmp_path) == _with_part(before, CONTENT)


def test_a_model_folder_on_another_disk_gets_a_copy(server, monkeypatch, hub, models):
    _put_each_folder_on_its_own_disk(server, monkeypatch)
    _completed(_api_pull(server, monkeypatch))
    _assert_pulled(models / "m")
    assert sorted(p.name for p in models.iterdir()) == ["good", "m"]


def test_a_stopped_pull_without_a_published_sha256_leaves_nothing(server, monkeypatch, hub, tmp_path):
    hub.info["lfs"] = None
    before = _snapshot_with_content(tmp_path)
    stream = _api_pull(server, monkeypatch).response
    for _ in range(5):
        next(stream)
    [part] = tmp_path.rglob("*.part")
    # The cleanup must know the name, because the server can stop now
    assert server.DOWNLOAD_FILE_NAME.fullmatch(part.name) and str(part.parent.relative_to(tmp_path)) == "root/models"
    stream.close()
    assert _snapshot_with_content(tmp_path) == before


def test_the_legacy_pull_keeps_its_text(server, monkeypatch, hub, models):
    response = _legacy_pull(server, monkeypatch)
    assert response.content_type == "text/plain"
    assert list(response.response) == ["Downloading f.rkllm (0.00 MB)...\n", *(f"{n}%\n" for n in range(101)),
                                       "tokenizer repository: o/r\n"]
    _assert_pulled(models / "m")


@pytest.mark.parametrize("body, line", [({}, "Error: Model not specified.\n"),
                                        ({"model": "gemma4"}, "Error: Invalid path 'gemma4'\n")])
def test_the_legacy_pull_keeps_its_errors_for_a_bad_body(server, monkeypatch, hub, body, line):
    monkeypatch.setattr(server, "request", FakeRequest("/pull", body))
    assert list(server.pull_model().response) == [line]


def test_the_legacy_pull_names_a_failure_in_the_download(server, monkeypatch, hub):
    _set_short_body(hub, server, monkeypatch)
    assert list(_legacy_pull(server, monkeypatch).response)[-1] == (
        "Error during download: Download of 'f.rkllm' from 'o/r' is incomplete: 995 of 1000 bytes\n")


@pytest.mark.parametrize("pull", [_api_pull, _legacy_pull], ids=["/api/pull", "/pull"])
def test_the_file_can_be_in_a_folder_of_the_repository(server, monkeypatch, hub, models, pull):
    for file, custom, name in (("f.rkllm", "", "f.rkllm"), ("f.gguf", "/m1", "m1"), ("f.rknn", "/library/m2", "m2"),
                               ("f.rkllm", "/m3.gguf", "m3.gguf"), ("RK3588/f.gguf", "", "f.gguf"),
                               ("RK3588/f.rknn", "/m4", "m4"), ("v1.3/RK3588/f.rkllm", "/library/m5", "m5")):
        hub.asked.clear(), hub.gets.clear()
        lines = list(pull(server, monkeypatch, model=f"o/r/{file}{custom}").response)
        assert f"pulling {file}" in lines[1] or lines[0].startswith(f"Downloading {file} (")
        assert [asked[0] for asked in hub.asked] == [f"o/r/{file}"]
        assert [url for url, _ in hub.gets] == [f"https://hub.example/o/r/{file}"]
        local_file = file.split("/")[-1]
        assert sorted(p.name for p in (models / name).iterdir()) == (
            ["Modelfile", local_file] + ["tokenizer"] * file.endswith(".rkllm"))
        assert (models / name / local_file).read_bytes() == CONTENT
        assert f'\nFROM="{local_file}"\n\nHUGGINGFACE_PATH="o/r"\n' in (models / name / "Modelfile").read_text()


def test_a_file_that_is_no_model_is_refused_before_hugging_face(server, monkeypatch, hub, tmp_path, old_model):
    (old_model / "config.ini").write_text("[ARGS]")
    before = _snapshot_with_content(tmp_path)
    for path in ("o/r/config.ini/m", "o/r/README.md", "o/r/f.GGUF/m", "o/r/f.rkllm.txt/m", "o/r/rkllm/m",
                 "o/f.rkllm/config.ini", "o/r/RK3588/m"):
        with pytest.raises(server.ApiError) as info:
            _api_pull(server, monkeypatch, model=path, model_name="m")
        assert info.value.status == 400
        assert all(ending in info.value.message for ending in (".rkllm", ".gguf", ".rknn"))
        assert list(_legacy_pull(server, monkeypatch, model=path, model_name="m").response) == [
            f"Error: {info.value.message}\n"]
    assert hub.asked == hub.gets == [] and _snapshot_with_content(tmp_path) == before


def test_the_client_sends_each_path_in_which_the_server_finds_a_file_and_a_name(server, client, monkeypatch, capsys):
    def server_finds_a_name(path):
        try:
            repo, file, _ = server._split_pull_path(path)
        except server.ApiError:
            return False
        return path != f"{repo}/{file}"

    assert client.MODEL_FILE_ENDINGS == server.MODEL_FILE_ENDINGS
    monkeypatch.setattr(client, "check_status", lambda: True)
    sent = []
    monkeypatch.setattr(client, "pull_model", lambda path: sent.append(path) or True)
    good = ["o/r/f.rkllm/m", "o/r/f.gguf/m", "o/r/f.rknn/library/m", "o/r/a/b/f.rkllm/m", "o/r/f.rkllm/my.gguf",
            "o/r/F.rkllm/M"]
    bad = ["o/r/f.rkllm", "o/r/a/f.gguf", "o/r/README.md/m", "o/r/a/m", "o/r/f.RKLLM/m", "o/r/f.Gguf/m",
           "o/r/f.RKNN/m", "o/r/f.GGUF/m.gguf", "o/f.rkllm/m", "f.rkllm/r/a/m"]
    for path in good + bad:
        _exit_code(client, monkeypatch, "pull", path)
    assert sent == good
    assert [path for path in good + bad if server_finds_a_name(path)] == good


def _pull_into_m(server, monkeypatch, file, pull=_api_pull):
    """The lines of the answer about the tokenizer, in the form of /pull."""
    lines = list(pull(server, monkeypatch, model=f"o/r/{file}/m").response)
    if pull is _legacy_pull:
        assert not [line for line in lines if line.startswith("Error")]
        return [line.strip() for line in lines[lines.index("100%\n") + 1:]]
    assert lines.pop() == '{"status": "success"}\n'
    return [json.loads(line)["status"] for line in lines[lines.index('{"status": "verifying sha256 digest"}\n') + 1:]]


BOTH_ROUTES = pytest.mark.parametrize("pull", [_api_pull, _legacy_pull], ids=["/api/pull", "/pull"])


@pytest.fixture
def old_tokenizer(old_model):
    (old_model / "tokenizer").mkdir()
    (old_model / "tokenizer" / "tokenizer.json").write_text("made by hand")
    return old_model / "tokenizer"


def test_another_rkllm_file_sets_the_tokenizer_aside(server, monkeypatch, caplog, hub, old_model, old_tokenizer):
    caplog.set_level(logging.INFO)
    first = _snapshot_with_content(old_tokenizer)
    _pull_into_m(server, monkeypatch, "RK3588/g.rkllm")
    assert _snapshot_with_content(old_model / "tokenizer.old-1") == first
    assert f"'{old_model / 'tokenizer.old-1'}'" in caplog.text

    second = _snapshot_with_content(old_tokenizer)
    _pull_into_m(server, monkeypatch, "h.rkllm", _legacy_pull)
    assert _snapshot_with_content(old_model / "tokenizer.old-2") == second != first
    assert _snapshot_with_content(old_model / "tokenizer.old-1") == first
    assert f"'{old_model / 'tokenizer.old-2'}'" in caplog.text

    (old_model / "Modelfile").write_bytes(b'FROM="h.rkllm"\nSYSTEM="caf\xe9"\n')  # no UTF-8
    _pull_into_m(server, monkeypatch, "i.rkllm")
    assert 'FROM="i.rkllm"' in (old_model / "Modelfile").read_text()
    assert sorted(p.name for p in old_model.glob("tokenizer*")) == ["tokenizer", "tokenizer.old-1", "tokenizer.old-2",
                                                                    "tokenizer.old-3"]


@pytest.mark.parametrize("modelfile", [OLD_MODELFILE, 'FROM="./f.rkllm"\n', None, 'SYSTEM="no FROM"\n'],
                         ids=["same file", "same file as a path", "no Modelfile", "no FROM"])
def test_a_pull_keeps_the_tokenizer_that_can_belong_to_the_model(server, monkeypatch, caplog, hub, old_model,
                                                                 old_tokenizer, modelfile):
    caplog.set_level(logging.INFO)
    (old_model / "Modelfile").unlink()
    if modelfile:
        (old_model / "Modelfile").write_text(modelfile)
    before = _snapshot_with_content(old_tokenizer)
    for card in ({"base_model": "b/one"}, None):
        hub.files, hub.card = ["f.rkllm"], card
        assert _pull_into_m(server, monkeypatch, "f.rkllm") == ["the existing tokenizer/ of 'm' stays"]
    assert "the existing tokenizer/ of 'm' stays" in caplog.text and "HUGGINGFACE_PATH" not in caplog.text
    assert _snapshot_with_content(old_tokenizer) == before
    assert hub.tokenizers == [] and len(list(old_model.glob("tokenizer*"))) == 1


def test_only_the_link_to_a_tokenizer_is_renamed(server, monkeypatch, hub, old_model, old_tokenizer, tmp_path):
    shared = tmp_path / "shared"
    old_tokenizer.rename(shared)
    old_tokenizer.symlink_to(shared)
    before = _snapshot_with_content(shared)
    _pull_into_m(server, monkeypatch, "g.rkllm")
    assert os.readlink(old_model / "tokenizer.old-1") == str(shared)
    assert not old_tokenizer.is_symlink() and _snapshot_with_content(shared) == before


def test_a_link_without_a_target_is_renamed_too(server, monkeypatch, hub, old_model):
    for name in ("tokenizer", "tokenizer.old-1"):
        (old_model / name).symlink_to(f"missing target of {name}")
    _pull_into_m(server, monkeypatch, "g.rkllm")
    assert os.readlink(old_model / "tokenizer.old-1") == "missing target of tokenizer.old-1"
    assert os.readlink(old_model / "tokenizer.old-2") == "missing target of tokenizer"


@pytest.mark.parametrize("function, failing", [("rename", "tokenizer.old-1"), ("replace", "Modelfile")])
def test_a_pull_that_fails_between_two_files_keeps_the_old_model(server, monkeypatch, hub, old_model, old_tokenizer,
                                                                 function, failing):
    before = _snapshot_with_content(old_tokenizer)
    real = getattr(os, function)

    def fail(source, target):
        if os.path.basename(target) == failing:
            raise OSError(5, "Input/output error")
        real(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(os, function, fail)
        assert json.loads(list(_api_pull(server, monkeypatch, model="o/r/g.rkllm/m").response)[-1]) == {
            "error": INTERNAL}
    assert (old_model / "Modelfile").read_text() == OLD_MODELFILE
    assert _snapshot_with_content(old_tokenizer) == before and not list(old_model.glob("tokenizer.old*"))

    _pull_into_m(server, monkeypatch, "g.rkllm")
    assert 'FROM="g.rkllm"' in (old_model / "Modelfile").read_text()
    assert _snapshot_with_content(old_model / "tokenizer.old-1") == before


def test_a_failed_pull_of_another_file_changes_nothing(server, monkeypatch, hub, old_model, old_tokenizer, tmp_path):
    def assert_unchanged(content):
        before = _snapshot_with_content(tmp_path)
        assert "error" in json.loads(list(_api_pull(server, monkeypatch, model="o/r/g.rkllm/m").response)[-1])
        assert _snapshot_with_content(tmp_path) == _with_part(before, content)
        (old_model.parent / PART).unlink()

    hub.chunks = CHUNKS[:-1]
    assert_unchanged(CONTENT[:-5])
    hub.chunks = CHUNKS
    # The download is complete, but the file cannot be replaced
    monkeypatch.setattr(server.os, "replace", _refuse_the_model_file)
    assert_unchanged(CONTENT)


@pytest.mark.parametrize("pull", [_api_pull, _legacy_pull], ids=["/api/pull", "/pull"])
def test_a_vision_encoder_keeps_the_modelfile(server, monkeypatch, hub, old_model, old_tokenizer, pull):
    modelfile = b'FROM="f.rkllm"\r\nSYSTEM="caf\xe9"\n'  # no UTF-8
    (old_model / "Modelfile").write_bytes(modelfile)
    assert _pull_into_m(server, monkeypatch, "f.rknn", pull) == []
    assert (old_model / "Modelfile").read_bytes() == modelfile
    assert (old_model / "f.rknn").read_bytes() == CONTENT and (old_tokenizer / "tokenizer.json").is_file()
    assert not list(old_model.glob("*.part")) and hub.looked_up == hub.tokenizers == []


def test_a_gguf_file_still_writes_its_modelfile(server, monkeypatch, hub, old_model, old_tokenizer):
    assert _pull_into_m(server, monkeypatch, "f.gguf") == []
    assert 'FROM="f.gguf"' in (old_model / "Modelfile").read_text()
    assert (old_tokenizer / "tokenizer.json").is_file() and hub.looked_up == hub.tokenizers == []


def _huggingface_path(models):
    return [line for line in (models / "m" / "Modelfile").read_text().splitlines() if "HUGGINGFACE_PATH" in line]


@BOTH_ROUTES
def test_the_base_model_gives_the_missing_tokenizer(server, monkeypatch, caplog, hub, models, pull):
    caplog.set_level(logging.INFO)
    hub.files = ["f.rkllm", "sub/tokenizer.json", "README.md"]
    for base, repo in (("b/one", "b/one"), (["b/two"], "b/two"), ("gpt2", "gpt2")):
        hub.card = {"base_model": base}
        hub.tokenizers.clear()
        assert _pull_into_m(server, monkeypatch, "f.rkllm", pull) == [f"tokenizer repository: {repo}"]
        assert _huggingface_path(models) == [f'HUGGINGFACE_PATH="{repo}"'] and hub.tokenizers == [repo]
        assert f"The tokenizer repository of 'm' is '{repo}'" in caplog.text
        shutil.rmtree(models / "m" / "tokenizer")


def test_the_tokenizer_of_the_repository_wins_over_the_base_model(server, monkeypatch, hub, models):
    hub.card = {"base_model": "b/one"}
    for file in ("tokenizer.json", "tokenizer_config.json", "tokenizer.model", "vocab.json"):
        hub.files = ["f.rkllm", file]
        _pull_into_m(server, monkeypatch, "f.rkllm")
        assert _huggingface_path(models) == ['HUGGINGFACE_PATH="o/r"']
    assert hub.tokenizers == ["o/r"]


@BOTH_ROUTES
def test_without_one_base_model_a_line_says_what_to_set(server, monkeypatch, caplog, hub, models, pull):
    hub.files = ["f.rkllm"]
    for card in (None, *({"base_model": base} for base in (None, [], ["b/one", "b/two"], "", 5, 'b/one"\nSYSTEM="x',
                                                           "../../etc/passwd", "a/b/c"))):
        hub.card = card
        caplog.clear()
        [line] = _pull_into_m(server, monkeypatch, "f.rkllm", pull)
        assert line == ("'o/r' has no tokenizer files, and its model card does not name exactly one base model. "
                        "Set HUGGINGFACE_PATH in the Modelfile of 'm'")
        assert line in caplog.text
        assert _huggingface_path(models) == ['HUGGINGFACE_PATH="o/r"'] and hub.tokenizers == []


@BOTH_ROUTES
def test_a_tokenizer_that_does_not_download_leaves_a_complete_pull(server, monkeypatch, caplog, hub, models, pull):
    hub.files, hub.card = ["f.rkllm"], {"base_model": "b/one"}
    hub.tokenizer_error = PermissionError("gated")
    _, line = _pull_into_m(server, monkeypatch, "f.rkllm", pull)
    assert line.startswith("the tokenizer of b/one could not be downloaded") and line in caplog.text
    assert "'m' did not load: PermissionError" in caplog.text and "secret" not in caplog.text
    assert _huggingface_path(models) == ['HUGGINGFACE_PATH="b/one"']
    assert sorted(p.name for p in (models / "m").iterdir()) == ["Modelfile", "f.rkllm"]


@pytest.mark.parametrize("card, line", [({"base_model": "b/one"}, "tokenizer repository: b/one"),
                                        (None, "Set HUGGINGFACE_PATH")], ids=["base model", "no base model"])
@BOTH_ROUTES
def test_a_client_drop_at_the_first_tokenizer_line_keeps_the_new_model(server, monkeypatch, hub, models, pull, card,
                                                                       line):
    hub.files, hub.card = ["f.rkllm"], card
    stream = pull(server, monkeypatch).response
    assert next(text for text in stream if line in text)
    stream.close()
    assert sorted(p.name for p in (models / "m").iterdir()) == ["Modelfile", "f.rkllm"]
    assert (models / "m" / "f.rkllm").read_bytes() == CONTENT


def test_a_client_that_leaves_after_the_download_does_not_stop_the_pull(server, monkeypatch, caplog, hub, models):
    caplog.set_level(logging.INFO)
    hub.tokenizer_error = PermissionError("gated")
    server_utils = sys.modules["rkllama.api.server_utils"]
    monkeypatch.setattr(server_utils, "_client_socket", lambda: "socket")
    monkeypatch.setattr(server_utils, "_peer_closed", lambda sock: bool(hub.looked_up))
    _, status = _api_pull(server, monkeypatch, stream=False)
    assert status == 200 and hub.tokenizers == ["o/r"] and "pull stopped" not in caplog.text
    assert (models / "m" / "f.rkllm").read_bytes() == CONTENT


def test_a_tokenizer_that_is_not_saved_has_a_line(server, monkeypatch, hub):
    monkeypatch.setattr(sys.modules["rkllama.api.server_utils"].EndpointHandler, "load_tokenizer",
                        lambda model_name: None)
    assert "could not be downloaded or saved" in _pull_into_m(server, monkeypatch, "f.rkllm")[-1]


def test_a_failed_lookup_does_not_stop_the_pull(server, monkeypatch, caplog, hub, models):
    hub.files = server.requests.ConnectTimeout(f"timeout for {SIGNED_URL}")
    assert _pull_into_m(server, monkeypatch, "f.rkllm") == ["tokenizer repository: o/r"]
    assert _huggingface_path(models) == ['HUGGINGFACE_PATH="o/r"'] and hub.tokenizers == ["o/r"]
    assert "of 'o/r' failed: ConnectTimeout" in caplog.text and "secret" not in caplog.text


def test_a_pulled_model_has_its_chat_template_at_once(server, monkeypatch, hub):
    response, status = _api_pull(server, monkeypatch, stream=False)
    assert (status, json.loads(response.response)) == (200, {"status": "success"})
    assert "tools" in server._default_chat_template("m") and server._thinking_capability("m") is True


TOKEN = "hf_invented"


@pytest.fixture
def hub_with_redirect(server, models, monkeypatch):
    """A local Hugging Face that redirects a download to a signed address on another host, with the real
    requests.get. Its value is the list of (path without the query, Authorization header)."""
    seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            path, _, query = self.path.partition("?")
            seen.append((path, self.headers["Authorization"]))
            self.send_response(200 if query else 302)
            if not query:
                self.send_header("Location", f"http://localhost:{hub.server_port}/signed?X-Amz-Signature=secret")
            self.send_header("Content-Length", str(len(CONTENT) if query else 0))
            self.end_headers()
            self.wfile.write(CONTENT if query else b"")

        def log_message(self, *args):
            pass

    monkeypatch.setenv("NO_PROXY", "*")
    _fake_hub(server, models, monkeypatch)
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) as hub:
        monkeypatch.setattr(server, "hf_hub_url",
                            lambda repo_id, filename: f"http://127.0.0.1:{hub.server_port}/{filename}")
        threading.Thread(target=hub.serve_forever, daemon=True).start()
        yield seen
        hub.shutdown()


@pytest.mark.parametrize("pull", [_api_pull, _legacy_pull], ids=["/api/pull", "/pull"])
@pytest.mark.parametrize("token", [TOKEN, None], ids=["token", "no token"])
def test_only_hugging_face_gets_the_token(server, monkeypatch, hub_with_redirect, caplog, models, pull, token):
    caplog.set_level(logging.DEBUG)
    monkeypatch.setattr(server, "DEBUG_MODE", True)
    headers = {"authorization": f"Bearer {token}"} if token else {}
    monkeypatch.setattr(server, "build_hf_headers", lambda: headers)
    answer = "".join(pull(server, monkeypatch).response)
    assert hub_with_redirect == [("/f.rkllm", headers.get("authorization")), ("/signed", None)]
    _assert_pulled(models / "m")
    assert TOKEN not in answer + caplog.text + (models / "m" / "Modelfile").read_text()


@pytest.mark.parametrize("flag", [True, False], ids=["--debug", "RKLLAMA_DEBUG"])
def test_the_debug_log_of_a_pull_has_no_credential(server, monkeypatch, hub_with_redirect, start, caplog, flag):  # noqa: F811
    if flag:
        start(server, "--debug")
    else:
        caplog.set_level(logging.DEBUG)
        monkeypatch.setattr(server, "DEBUG_MODE", True)
    list(_api_pull(server, monkeypatch, username="marked-user", password="marked-password").response)
    [line] = [r.getMessage() for r in caplog.records if "pull request" in r.getMessage()]
    assert "o/r/f.rkllm/m" in line and "'password'" in line and "'username'" in line
    assert "marked" not in caplog.text and "secret" not in caplog.text


HEX = "0123456789abcdef"


def _age(path, seconds):
    os.utime(path, (time.time() - seconds,) * 2)


def test_the_start_removes_what_a_stopped_server_left(server, monkeypatch, caplog, hub, models, tmp_path):
    caplog.set_level(logging.INFO)
    stopped = _api_pull(server, monkeypatch).response
    for _ in range(5):
        next(stopped)
    stopped.close()
    unpublished = "ab" * 32 + ".part"
    (models / unpublished).write_text("x")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (models / "linked").symlink_to(elsewhere)
    parts = [models / PART, models / unpublished, *(type(models)(server._write_modelfile_part(str(folder), "x"))
                                          for folder in (models / "good", models / "linked"))]
    for part in parts:
        _age(part, 3601)
    _start(server, monkeypatch)
    assert not [part for part in parts if part.exists()]
    assert all(str(part) in caplog.text for part in parts)


def test_the_start_keeps_each_other_file(server, monkeypatch, models, tmp_path):
    names = [f"{HEX}.part.txt", f"{HEX}0.part", f"{HEX[1:]}.part", f"{'A' * 16}.part", f"{HEX}.part.part",
             f"{HEX}.other.part", "Modelfile.part", "model.part", "f.rkllm.part", "Modelfile", "f.rkllm"]
    (models / "good" / "sub").mkdir()
    long = HEX * 4
    old = [*(models / n for n in (f"{long}0.part", f"{long[1:]}.part", f"{'A' * 64}.part", f"{long}.part.txt",
                                  f"{long}.Modelfile.part")),
           models / "good" / f"{long}.part", models / f"{HEX}.part", models / "good" / "sub" / f"{HEX}.part", *(models / "good" / n for n in names)]
    new = [models / f"{long}.part", models / "good" / f"{HEX}.part", models / "good" / f"{HEX}.Modelfile.part"]
    for path in old + new:
        path.write_text("x")
        _age(path, 86400 if path in old else 3500)
    before = _snapshot_with_content(tmp_path)
    _start(server, monkeypatch)
    assert _snapshot_with_content(tmp_path) == before


def test_the_start_keeps_a_file_that_a_pull_uses(server, monkeypatch, hub, models):
    (models / PART).write_bytes(CONTENT[:500])
    stream = _api_pull(server, monkeypatch).response
    next(stream), next(stream)
    _age(models / PART, 7200)
    server._remove_old_part_files()
    assert json.loads(list(stream)[-1]) == {"status": "success"} and _ranges(hub) == ["bytes=500-"]
    _assert_pulled(models / "m")


def test_the_start_does_not_wait_for_the_cleanup(server, monkeypatch, models):
    serving, done, released, daemon = threading.Event(), threading.Event(), [], []

    def cleanup_that_hangs():
        daemon.append(threading.current_thread().daemon)
        released.append(serving.wait(10))
        done.set()

    monkeypatch.setattr(server, "_remove_old_part_files", cleanup_that_hangs)
    _start(server, monkeypatch, at_run=serving.set)
    assert done.wait(10) and released == [True] and daemon == [True]


def test_an_error_in_one_place_does_not_stop_the_cleanup(server, monkeypatch, models):
    # unlink() refuses a folder, also for root
    not_removable, removable = models / "b" / f"{HEX}.part", models / "c" / f"{HEX}.part"
    not_removable.mkdir(parents=True)
    for folder in (models / "a", removable.parent):
        folder.mkdir()
    removable.write_text("x")
    for part in (not_removable, removable):
        _age(part, 7200)
    listdir = os.listdir

    def sorted_or_error(path):
        if os.fspath(path) == str(models / "a"):
            raise OSError(5, "Input/output error", str(path))
        return sorted(listdir(path))

    monkeypatch.setattr(server.os, "listdir", sorted_or_error)
    not_searched, not_removed = _start(server, monkeypatch)
    assert str(models / "a") in not_searched and "Input/output error" in not_searched
    assert str(not_removable) in not_removed
    assert not_removable.exists() and not removable.exists()


def test_a_pull_removes_no_unfinished_file_of_another_one(server, monkeypatch, hub, old_model):
    part = old_model / f"{HEX}.part"
    part.write_text("x")
    _age(part, 7200)
    list(_api_pull(server, monkeypatch).response)
    assert part.read_text() == "x"
