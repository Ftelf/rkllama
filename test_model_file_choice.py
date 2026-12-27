import datetime
import json
import os
import re
import shutil
import types

import pytest

from test_gguf_proxy_busy import FakeManager, FakeRequest, flask_answer, _load_server, _real_model_utils
from test_ps_context_length import summer_offset  # noqa: F401  (fixture)

# Not UTF-8, so a read as text raises
NOT_TEXT = b"FROM=\xff\xfe\n"


@pytest.fixture
def manager():
    return FakeManager()


@pytest.fixture
def utils():
    return _real_model_utils()


@pytest.fixture
def server(monkeypatch, tmp_path, manager, utils):
    mod = _load_server(monkeypatch, tmp_path, manager)
    monkeypatch.setattr(mod, "extract_model_details", utils.extract_model_details)
    monkeypatch.setattr(mod, "modelfile_context_length", lambda model_name, models_dir: 2048)
    monkeypatch.setattr(mod, "get_huggingface_model_info", lambda repo: None)
    return mod


@pytest.fixture(params=[False, True], ids=["ascending", "descending"])
def listing_order(request, monkeypatch):
    listdir, walk = os.listdir, os.walk

    def ordered_walk(top):
        for root, dirs, files in walk(top):
            dirs.sort(reverse=request.param)
            yield root, dirs, sorted(files, reverse=request.param)

    monkeypatch.setattr(os, "listdir", lambda path: sorted(listdir(path), reverse=request.param))
    monkeypatch.setattr(os, "walk", ordered_walk)


def _model(tmp_path, files, name="m", **texts):
    """`files` maps the name of a model file to its size in bytes."""
    for file, size in files.items():
        path = tmp_path / name / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"\0" * size)
    for file, content in texts.items():
        (tmp_path / name / file.replace("_", ".")).write_bytes(content if isinstance(content, bytes) else content.encode())


def _show(server, monkeypatch, name="m", expected_status=200):
    monkeypatch.setattr(server, "request", FakeRequest("/api/show", {"model": name}))
    response, status = flask_answer(server, server.show_model_info)
    assert status == expected_status
    return json.loads(response.response)


def _tags(server):
    return {entry["name"]: entry for entry in json.loads(server.list_ollama_models()[0].response)["models"]}


def _ps(server, manager, name="m"):
    now = datetime.datetime(2026, 7, 1)
    manager.workers[name] = types.SimpleNamespace(worker_model_info=types.SimpleNamespace(
        size=1, expires_at=now, loaded_at=now, last_call=now, num_ctx=None, base_domain_id=[0], loaded_by="test"))
    return json.loads(server.get_current_models()[0].response)["models"][0]


TWO_RKLLM = {"a-1.5b_w4a16.rkllm": 11, "b-3b_w8a8.rkllm": 22}
MODEL_AND_PROJECTOR = {"zoo-4b.gguf": 40, "mmproj-9b-F16.gguf": 7}


@pytest.mark.parametrize("files, texts, size, expected", [
    (TWO_RKLLM, {"Modelfile": 'FROM="b-3b_w8a8.rkllm"\n'}, 22,
     {"format": "rkllm", "parameter_size": "3B", "quantization_level": "Q8_0"}),
    (MODEL_AND_PROJECTOR, {}, 40, {"format": "gguf", "parameter_size": "4B", "quantization_level": ""}),
], ids=["rkllm", "gguf"])
def test_the_model_routes_describe_the_file_that_loads(server, manager, monkeypatch, tmp_path, listing_order, files,
                                                       texts, size, expected):
    _model(tmp_path, files, **texts)
    show, tags, ps = _show(server, monkeypatch), _tags(server)["m"], _ps(server, manager)

    assert (show["size"], tags["size"]) == (size, size)
    for answer in (show, tags, ps):
        assert {key: answer["details"][key] for key in expected} == expected


@pytest.mark.parametrize("file, size, quantization", [
    ("qwen-8bit-3B.rkllm", "3B", ""), ("Qwen2.5-0.5B-Instruct_w8a8.rkllm", "0.5B", "Q8_0"),
    ("Qwen3.5-2B_RK3588_w8a8.rkllm", "2B", "Q8_0"), ("v3.bin-7B.gguf", "7B", ""), ("v3.b-7B.gguf", "7B", ""),
    ("m-8b2-3B.gguf", "3B", ""), ("gemma-3n-E2B.gguf", "2B", ""), ("x4bit.rkllm", "", ""), ("tiny-1.1b.rkllm", "1.1B", ""), ("m-w8a8_g128.rkllm", "", "Q8_0"),
    ("m-w8a8_g256.rkllm", "", "Q8_0"), ("m-w8a8_g512.rkllm", "", "Q8_0"), ("m-w4a16_g128.rkllm", "", "Q4_K_M"),
    (None, "", "")])
def test_size_and_quantization_from_the_file_name(utils, file, size, quantization):
    path = file and f"/models/llama-70b_w4a16/{file}"
    assert utils.extract_model_details(path) == {"parameter_size": size, "quantization_level": quantization}


def test_unknown_size_and_quantization_are_empty_on_the_model_routes(server, manager, monkeypatch, tmp_path):
    _model(tmp_path, {"a.rkllm": 1})
    show, tags, ps = _show(server, monkeypatch), _tags(server)["m"], _ps(server, manager)
    for answer in (show, tags, ps):
        assert (answer["details"]["parameter_size"], answer["details"]["quantization_level"]) == ("", "")
    assert (show["parameters"], show["model_info"]["general.base_model.0.name"]) == ("", "m")


def test_the_parameters_of_show_come_from_the_model_name_if_the_file_name_has_none(server, monkeypatch, tmp_path):
    _model(tmp_path, {"a.rkllm": 1}, name="x-7b")
    show = _show(server, monkeypatch, name="x-7b")
    assert (show["parameters"], show["details"]["parameter_size"]) == ("7B", "")


def test_modified_at_is_the_time_of_the_file_with_the_offset_of_the_server(server, monkeypatch, tmp_path, summer_offset):
    _model(tmp_path, {"a.rkllm": 1})
    local_time = datetime.datetime(2026, 7, 1, 12, 30, 5, 250000)
    os.utime(tmp_path / "m" / "a.rkllm", (local_time.timestamp(),) * 2)
    expected = "2026-07-01T12:30:05.250" + summer_offset
    assert (_tags(server)["m"]["modified_at"], _show(server, monkeypatch)["modified_at"]) == (expected, expected)


@pytest.mark.parametrize("modelfile, expected", [
    ("FROM = 'b.rkllm' # new\n", "b.rkllm"), ("FROM=sub/c.rkllm\n", "sub/c.rkllm"), ("FROM=\n", "a.rkllm"),
    ("TOP_K=1\n", "a.rkllm"), ("FROM=gone.rkllm\n", "a.rkllm"), ("FROM=notes.txt\n", "a.rkllm"),
    (NOT_TEXT, "a.rkllm"), (None, "a.rkllm")],
    ids=["from", "subfolder", "empty", "no-from", "missing-file", "other-type", "not-text", "no-modelfile"])
def test_rkllm_file_is_from_or_the_first_by_name(server, utils, tmp_path, listing_order, modelfile, expected):
    _model(tmp_path, {"b.rkllm": 1, "a.rkllm": 1, "0.gguf": 1, "notes.txt": 1, "sub/c.rkllm": 1},
           **({} if modelfile is None else {"Modelfile": modelfile}))
    assert utils.find_model_file("m") == str(tmp_path / "m" / expected)


@pytest.mark.parametrize("value", ["../out-7b_w8a8.rkllm", "{outside}"], ids=["relative", "absolute"])
def test_the_model_routes_do_not_describe_a_file_outside_the_model_folder(server, manager, monkeypatch, tmp_path, value):
    outside = tmp_path / "out-7b_w8a8.rkllm"
    outside.write_bytes(b"\0" * 99)
    _model(tmp_path, TWO_RKLLM, Modelfile=f"FROM={value.format(outside=outside)}\n")
    show, tags, ps = _show(server, monkeypatch), _tags(server)["m"], _ps(server, manager)
    assert (show["size"], tags["size"]) == (11, 11)
    assert [answer["details"]["parameter_size"] for answer in (show, tags, ps)] == ["1.5B"] * 3


def test_a_linked_file_in_the_model_folder_is_the_model(server, utils, tmp_path):
    (tmp_path / "shared.rkllm").write_bytes(b"")
    _model(tmp_path, {"a.rkllm": 1}, Modelfile="FROM=linked.rkllm\n")
    (tmp_path / "m" / "linked.rkllm").symlink_to(tmp_path / "shared.rkllm")
    assert utils.find_model_file("m") == str(tmp_path / "m" / "linked.rkllm")


@pytest.mark.parametrize("files, config, expected", [
    (["model.gguf", "MMPROJ-F16.gguf"], None, "model.gguf"),
    (["model.gguf", "b.gguf"], None, "b.gguf"),
    (["z/model.gguf", "y/model.gguf"], None, "y/model.gguf"),
    (["model.gguf", "a-vision.gguf"], "[ARGS]\nmmproj = a-vision.gguf\n", "model.gguf"),
    (["model.gguf", "sub/a.gguf", "a-draft.gguf"], "[ARGS]\nmodel-draft = a-draft.gguf\n", "model.gguf"),
    (["model.gguf", "mmproj.gguf"], "[ARGS]\nmmproj =\nmodel-draft =\n", "model.gguf"),
], ids=["projector", "two-models", "subfolders", "config-projector", "config-draft", "empty-entries"])
def test_gguf_file_does_not_depend_on_the_listing_order(server, utils, tmp_path, listing_order, files, config, expected):
    _model(tmp_path, dict.fromkeys(files, 1), **({"config_ini": config} if config else {}))
    assert utils.get_gguf_model_path("m") == str(tmp_path / "m" / expected)
    assert utils.find_model_file("m") == str(tmp_path / "m" / expected)


@pytest.mark.parametrize("files, args, expected", [
    (["model.gguf", "a-vision.gguf"], "mmproj = ./a-vision.gguf", "model.gguf"),
    (["big-model.gguf", "model.gguf"], "model-draft = model.gguf", "big-model.gguf"),
    (["a.gguf", "sub/a.gguf"], "model-draft = a.gguf", "sub/a.gguf"),
    (["sub/a.gguf", "sub/model.gguf"], "model-draft = other/../sub/a.gguf", "sub/model.gguf"),
    (["a.gguf", "b.gguf", "c.gguf", "d.gguf", "e.gguf", "f.gguf", "model.gguf"],
     "mmproj = a.gguf\n--mmproj = b.gguf\nmodel-draft = c.gguf\n--model-draft = d.gguf\n"
     "spec-draft-model = e.gguf\n--spec-draft-model = f.gguf", "model.gguf"),
    (["a.gguf", "b.gguf"], "mmproj = a.gguf\nmodel-draft = b.gguf", None),
    (["50%.gguf", "60%%.gguf", "model.gguf"], "mmproj = 50%.gguf\nmodel-draft = 60%%.gguf", "model.gguf"),
], ids=["projector", "draft-name-in-model-name", "same-name-in-a-subfolder", "subfolder", "all-entries", "no-model-left",
        "percent-sign"])
def test_gguf_file_is_not_one_that_config_ini_names(server, utils, tmp_path, files, args, expected):
    _model(tmp_path, dict.fromkeys(files, 1), config_ini=f"[ARGS]\n{args}\n")
    expected = expected and str(tmp_path / "m" / expected)
    assert utils.get_gguf_model_path("m") == expected
    assert utils.find_model_file("m") == expected


@pytest.mark.parametrize("models, entry", [
    ("real", "{tmp_path}/real/m/a.gguf"), ("real", "{tmp_path}/link/m/a.gguf"), ("link", "{tmp_path}/real/m/a.gguf"),
    ("real", "current.gguf")], ids=["absolute", "entry-through-a-link", "models-folder-is-a-link", "linked-file"])
def test_config_ini_can_name_a_gguf_file_through_another_path(server, utils, monkeypatch, tmp_path, models, entry):
    _model(tmp_path / "real", {"a.gguf": 1, "model.gguf": 1},
           config_ini=f"[ARGS]\nmmproj = {entry.format(tmp_path=tmp_path)}\n")
    (tmp_path / "link").symlink_to(tmp_path / "real")
    (tmp_path / "real" / "m" / "current.gguf").symlink_to("a.gguf")
    monkeypatch.setattr(utils.rkllama.config, "get_path", lambda key: str(tmp_path / models))
    assert utils.get_gguf_model_path("m") == str(tmp_path / models / "m" / "model.gguf")


@pytest.mark.parametrize("config", ["mmproj = x\n", NOT_TEXT, "[ARGS]\nmmproj = x\0\n"],
                         ids=["no-section", "not-text", "nul-byte"])
def test_a_broken_config_ini_does_not_hide_the_model(server, utils, tmp_path, config):
    _model(tmp_path, MODEL_AND_PROJECTOR, config_ini=config)
    assert utils.find_model_file("m") == str(tmp_path / "m" / "zoo-4b.gguf")


def test_an_unreadable_modelfile_gives_the_first_file_by_name(server, utils, monkeypatch, tmp_path):
    def denied(*args):
        raise PermissionError

    _model(tmp_path, TWO_RKLLM, Modelfile="FROM=b-3b_w8a8.rkllm\n")
    monkeypatch.setattr(utils, "get_property_modelfile", denied)
    assert utils.find_model_file("m") == str(tmp_path / "m" / "a-1.5b_w4a16.rkllm")


def test_tags_and_ps_answer_with_a_modelfile_that_is_not_text(server, manager, tmp_path):
    _model(tmp_path, {"a.rkllm": 5}, name="broken", Modelfile=NOT_TEXT)
    _model(tmp_path, {"b.rkllm": 6}, name="good", Modelfile="FROM=b.rkllm\n")

    assert {name: entry["size"] for name, entry in _tags(server).items()} == {"broken": 5, "good": 6}
    assert _ps(server, manager, "broken")["details"]["format"] == "rkllm"


@pytest.mark.parametrize("files", [["decoder.rknn"], ["mmproj.gguf"]], ids=["rknn", "only-a-projector"])
def test_a_folder_without_a_model_file_has_no_model(server, monkeypatch, utils, tmp_path, files):
    _model(tmp_path, dict.fromkeys(files, 1))
    assert utils.find_model_file("m") is None
    assert _tags(server) == {}
    assert _show(server, monkeypatch, expected_status=404) == {"error": "Model file not found in 'm' directory"}


def test_the_vision_encoder_is_the_first_rknn_file_by_name(server, utils, tmp_path, listing_order):
    _model(tmp_path, dict.fromkeys(["b.rknn", "a.rknn", "0.rkllm", "sub/0.rknn"], 1))
    (tmp_path / "m" / "0.rknn").symlink_to("missing.rknn")
    assert utils.get_encoder_model_path("m") == str(tmp_path / "m" / "a.rknn")


def test_v1_models_has_the_models_of_tags_and_the_rknn_models(server, tmp_path, listing_order):
    """The files of each folder, and the one whose date is `created`, or None if the folder is not in the list."""
    folders = {
        "rkllm": (["a.rkllm", "b.rkllm", "a-vision.rknn"], "b.rkllm"), "projector": (["m.gguf", "a-mmproj.gguf"], "m.gguf"),
        "subfolder": (["sub/m.gguf"], "sub/m.gguf"), "rknn": (["b.rknn", "a.rknn", "piper.json"], "a.rknn"),
        "diffusion": (["unet/model.rknn", "vae/model.rknn"], "unet"), "only-a-projector": (["mmproj.gguf"], None),
        "no-file-to-load": (["sub/x.rkllm", "vision.rknn"], None)}
    expected = {}
    for name, (files, model_file) in folders.items():
        _model(tmp_path, dict.fromkeys(files, 1), name=name, **({"Modelfile": "FROM=b.rkllm\n"} if name == "rkllm" else {}))
        for path in (tmp_path / name).iterdir():
            os.utime(path, (100, 100))
        if model_file:
            os.utime(tmp_path / name / model_file, (200, 200))
            expected[name] = 200
    (tmp_path / "plain.rkllm").write_bytes(b"")
    (tmp_path / "broken-link").mkdir()
    (tmp_path / "broken-link" / "a.rknn").symlink_to("missing.rknn")

    assert {entry["id"]: entry["created"] for entry in server._openai_models()} == expected
    assert set(_tags(server)) == {"rkllm", "projector", "subfolder"}


@pytest.fixture
def added(server, manager, monkeypatch, utils):
    """The model paths that load_model gives to the worker manager."""
    calls = []
    for name in ("is_rkllm_model", "is_gguf_model", "get_gguf_model_path", "get_property_modelfile",
                 "get_model_full_options"):
        monkeypatch.setattr(server, name, getattr(utils, name))
    manager.add_worker = lambda model_name, model_path, *args, **kwargs: calls.append(model_path) or True
    return calls


@pytest.mark.parametrize("files", [[], ["notes.txt", "sub/config.json"]], ids=["only-a-modelfile", "other-files"])
def test_a_load_of_a_folder_without_a_model_file_is_404_and_starts_no_worker(server, tmp_path, added, files):
    _model(tmp_path, dict.fromkeys(files, 1))
    (tmp_path / "m").mkdir(exist_ok=True)
    (tmp_path / "m" / "Modelfile").write_text("FROM=x.rkllm\nHUGGINGFACE_PATH=a/b\n")
    with pytest.raises(server.ApiError) as info:
        server.load_model("m", loaded_by="test")
    assert (info.value.status, info.value.message, info.value.type) == (
        404, "Model file not found in 'm' directory", "not_found_error")
    assert added == []


@pytest.mark.parametrize("files, path", [
    (["model.rknn"], None), (["model.onnx"], None), (["sub/encoder.rknn"], None), (["sub/encoder.onnx"], None),
    (["a.rkllm", "vision.rknn"], "a.rkllm"), (["a.gguf"], "a.gguf")],
    ids=["rknn", "onnx", "rknn-in-a-subfolder", "onnx-in-a-subfolder", "multimodal", "gguf"])
def test_a_folder_with_a_model_file_loads(server, tmp_path, added, files, path):
    _model(tmp_path, dict.fromkeys(files, 1), Modelfile="FROM=a.rkllm\nHUGGINGFACE_PATH=a/b\n")
    assert server.load_model("m", loaded_by="test") == (None, None)
    assert added == [path and str(tmp_path / "m" / path)]


@pytest.mark.parametrize("rkllm", ["x-3b_w8a8.rkllm", "sub/x-3b_w8a8.rkllm"], ids=["model-folder", "subfolder"])
def test_the_rkllm_file_wins_over_a_gguf_file(server, manager, monkeypatch, utils, tmp_path, added, rkllm):
    class RkllmPath(Exception):
        pass

    def rkllm_path(data, model_name):
        raise RkllmPath

    _model(tmp_path, {rkllm: 22, "y-9b.gguf": 7}, Modelfile=f"FROM={rkllm}\nHUGGINGFACE_PATH=a/b\n")
    monkeypatch.setattr(server, "ROUTES", {"/api/chat": types.SimpleNamespace(rkllm=rkllm_path)})
    monkeypatch.setattr(server, "request", FakeRequest("/api/chat", {"model": "m"}))
    with pytest.raises(server.ApiError) as info:
        server.chat_ollama()
    assert isinstance(info.value.__cause__, RkllmPath)

    assert (utils.is_rkllm_model("m"), utils.is_gguf_model("m")) == (True, False)
    assert server.load_model("m", loaded_by="test") == (None, None)
    assert added == [str(tmp_path / "m" / rkllm)]
    show, tags, ps = _show(server, monkeypatch), _tags(server)["m"], _ps(server, manager)
    assert (show["size"], tags["size"]) == (22, 22)
    assert [answer["details"]["format"] for answer in (show, tags, ps)] == ["rkllm"] * 3


def test_a_file_with_an_upper_case_ending_is_no_model(server, utils, tmp_path, added):
    _model(tmp_path, {"X.GGUF": 5})
    assert (utils.is_gguf_model("m"), utils.get_gguf_model_path("m"), utils.get_model_size("m")) == (False, None, 0)
    assert _tags(server) == {}
    with pytest.raises(server.ApiError) as info:
        server.load_model("m", loaded_by="test")
    assert info.value.status == 404
    assert added == []


def test_a_broken_link_in_a_subfolder_is_not_the_model(server, utils, tmp_path):
    _model(tmp_path, {"sub/z.gguf": 3})
    (tmp_path / "m" / "sub" / "a.gguf").symlink_to(tmp_path / "gone.gguf")
    assert utils.find_model_file("m") == str(tmp_path / "m" / "sub" / "z.gguf")
    assert _tags(server)["m"]["size"] == 3


def test_a_request_to_a_folder_with_only_a_projector_names_the_cause(server, manager, monkeypatch, utils, tmp_path):
    _model(tmp_path, {"mmproj.gguf": 1})
    monkeypatch.setattr(server, "get_gguf_model_path", utils.get_gguf_model_path)
    request = FakeRequest("/api/chat", {"model": "m", "messages": [{"role": "user", "content": "x"}]})
    with pytest.raises(server.ApiError) as info:
        server.forward_request_to_llama_cpp_worker(request)
    assert (info.value.status, info.value.message) == (500, "No model file found in 'm' directory")
    assert manager.begin_calls == 0


def test_ps_answers_while_another_model_loads(server, manager, monkeypatch):
    now = datetime.datetime(2026, 7, 1)
    worker = types.SimpleNamespace(worker_model_info=types.SimpleNamespace(
        size=1, expires_at=now, loaded_at=now, last_call=now, num_ctx=None, base_domain_id=[0], loaded_by="t"))
    manager.workers = {"m": worker}

    def find_model_file(name):
        manager.workers["loaded-meanwhile"] = worker

    monkeypatch.setattr(server, "find_model_file", find_model_file)
    response, status = server.get_current_models()
    assert status == 200
    assert [m["name"] for m in json.loads(response.response)["models"]] == ["m"]


SHA256_TEXT = re.compile("[0-9a-f]{64}")


def test_tags_and_ps_give_the_same_digest_after_a_restart_and_a_rename(server, manager, monkeypatch, tmp_path):
    walk = os.walk
    _model(tmp_path, dict.fromkeys(["b.rkllm", "vision.rknn"], 1), name="rkllm", Modelfile="FROM=b.rkllm\n")
    _model(tmp_path, dict.fromkeys(["m.gguf", "mmproj.gguf"], 1), name="gguf")
    _model(tmp_path, dict.fromkeys(["decoder.rknn", "encoder.onnx", "unet/model.rknn"], 1), name="rknn")
    ps = {}
    for name in ("rkllm", "gguf", "rknn"):
        manager.workers.clear()
        ps[name] = _ps(server, manager, name)["digest"]
    tags = {name: entry["digest"] for name, entry in _tags(server).items()}

    assert all(SHA256_TEXT.fullmatch(digest) for digest in ps.values())
    assert len(set(ps.values())) == 3
    assert tags == {name: ps[name] for name in ("rkllm", "gguf")}

    monkeypatch.setattr(os, "walk", lambda top: [(root, dirs, files[::-1]) for root, dirs, files in walk(top)][::-1])
    restarted = _real_model_utils()
    for name in ps:
        (tmp_path / name).rename(tmp_path / f"new-{name}")
    assert {name: restarted.model_digest(f"new-{name}") for name in ps} == ps


def test_the_digest_changes_with_a_model_file_or_the_modelfile(server, utils, tmp_path):
    folder, time_ns = tmp_path / "m", 1_700_000_000_000_000_000
    _model(tmp_path, dict.fromkeys(["a.rkllm", "a.rknn", "a.onnx", "a.gguf", "sub/b.rknn"], 1))
    files = [path for path in folder.rglob("*") if path.is_file()]
    for path in files:
        os.utime(path, ns=(time_ns, time_ns))
    digests = [utils.model_digest("m")]
    for path in files:
        os.utime(path, ns=(time_ns, time_ns + 1000))
        digests.append(utils.model_digest("m"))
        path.write_bytes(b"22")
        os.utime(path, ns=(time_ns, time_ns + 1000))
        digests.append(utils.model_digest("m"))
    (folder / "sub").rename(folder / "other")
    digests.append(utils.model_digest("m"))
    for modelfile in (b"NUM_CTX=1\n", b"NUM_CTX=2\n", b"\xff", b"\xfe"):
        (folder / "Modelfile").write_bytes(modelfile)
        digests.append(utils.model_digest("m"))

    assert len(set(digests)) == len(digests) == 16


def test_the_files_that_rkllama_writes_do_not_change_the_digest(server, utils, tmp_path):
    _model(tmp_path, {"a.rkllm": 1}, Modelfile="FROM=a.rkllm\n")
    before = utils.model_digest("m")
    _model(tmp_path, dict.fromkeys(["cache/Zm9v_003", "tokenizer/tokenizer.json", "images/out_image_1.png",
                                    "0a1b.part", "speech.wav"], 1))
    assert utils.model_digest("m") == before


def test_a_file_or_folder_that_is_gone_still_gives_a_digest(server, manager, utils, monkeypatch, tmp_path):
    def walk_then_delete(top, walk=os.walk):
        entries = list(walk(top))
        shutil.rmtree(top)
        return entries

    _model(tmp_path, {"b.rkllm": 1})
    before = utils.model_digest("m")
    (tmp_path / "m" / "a.rkllm").symlink_to(tmp_path / "gone.rkllm")
    assert utils.model_digest("m") == before
    with monkeypatch.context() as patch:
        patch.setattr(utils, "read_data_from_file", lambda path: (_ for _ in ()).throw(PermissionError(path)))
        assert utils.model_digest("m") == before

    with monkeypatch.context() as patch:
        patch.setattr(os, "walk", walk_then_delete)
        assert SHA256_TEXT.fullmatch(utils.model_digest("m"))
    assert SHA256_TEXT.fullmatch(_ps(server, manager)["digest"])
