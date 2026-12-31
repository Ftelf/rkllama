"""converter/convert.py with fakes for Hugging Face, transformers and rkllm-toolkit."""
import fcntl
import importlib.util
import json
import os
import shutil
import signal
import struct
import subprocess
import sys
import time
import types
from fnmatch import fnmatchcase
from pathlib import Path

import pytest

from test_context_length import _model_utils

SCRIPT = Path(__file__).parent / "converter" / "convert.py"
COMMIT = "0123456789abcdef0123456789abcdef01234567"
TOKEN = "hf_secret_token"
NAME = "Tiny-0.6B-w8a8-rk3588"

LOG = '''
import json, os
def log(call, **values):
    with open(os.environ["FAKE_LOG"], "a") as f:
        f.write(json.dumps({"call": call, "token": os.environ.get("HF_TOKEN"), **values}) + "\\n")
'''
HUB = '''
import json, os, struct, types
from pathlib import Path
from fake_log import log
class HfApi:
    def model_info(self, repo, revision):
        log("model_info", repo=repo, revision=revision)
        if os.environ.get("FAKE_NO_REPO"):
            raise ValueError("404 not found")
        return types.SimpleNamespace(sha=os.environ["FAKE_COMMIT"])
def snapshot_download(repo, revision, local_dir, allow_patterns, ignore_patterns):
    log("download", repo=repo, revision=revision, allow=allow_patterns, ignore=ignore_patterns)
    if os.environ.get("FAKE_GATED"):
        from huggingface_hub.errors import GatedRepoError
        raise GatedRepoError("the request awaits a review")
    folder = Path(local_dir)
    folder.mkdir(parents=True, exist_ok=True)
    if "*.json" in allow_patterns:
        template = {} if os.environ.get("FAKE_NO_TEMPLATE") else {"chat_template": "x"}
        if os.environ.get("FAKE_TEMPLATE_FILE") and "*.jinja" in allow_patterns:
            (folder / "chat_template.jinja").write_text("x")
        if os.environ.get("FAKE_TEMPLATE_JSON"):
            (folder / "chat_template.json").write_text("{}")
        tokenizer = json.loads(os.environ.get("FAKE_TOKENIZER", "{}"))
        kept = os.environ.get("FAKE_KEEP") and (folder / "tokenizer_config.json").exists()
        if not os.environ.get("FAKE_NO_TOKENIZER_CONFIG") and not kept:
            (folder / "tokenizer_config.json").write_text(json.dumps({**template, **tokenizer}))
        if os.environ.get("FAKE_TOKENIZER_MODEL"):
            (folder / "tokenizer.model").write_text("m")
        if not os.environ.get("FAKE_NO_CONFIG"):
            (folder / "config.json").write_text(os.environ.get("FAKE_CONFIG", '{"max_position_embeddings": 8192}'))
        if not os.environ.get("FAKE_NO_TOKENIZER_JSON"):
            (folder / "tokenizer.json").write_text("{}")
        (folder / "model.safetensors.index.json").write_text(os.environ.get("FAKE_INDEX", "{}"))
        (folder / "vocab.txt").write_text("a")
    else:
        if os.environ.get("FAKE_FAIL") == "download":
            raise OSError("connection lost")
        if os.environ.get("FAKE_NO_WEIGHTS"):
            return
        header = json.dumps({"__metadata__": {}, "w": {"dtype": "F32", "shape": [1000, 1000]}}).encode()
        weights = struct.pack("<Q", len(header)) + header
        if os.environ.get("FAKE_INDEX") and not os.environ.get("FAKE_SINGLE"):
            (folder / "model-1.safetensors").write_bytes(weights)
            if os.environ.get("FAKE_FAIL") == "second file":
                raise OSError("connection lost")
            (folder / "model-2.safetensors").write_bytes(weights)
        else:
            (folder / "model.safetensors").write_bytes(weights)
'''
TRANSFORMERS = '''
import json, os
from fake_log import log
class Ids(list):
    shape = (1, 3)
class AutoConfig:
    @classmethod
    def from_pretrained(cls, path, trust_remote_code):
        assert not trust_remote_code
        if os.environ.get("FAKE_UNSUPPORTED") == "configuration":
            raise ValueError("unknown model type")
class AutoTokenizer:
    @classmethod
    def from_pretrained(cls, path, trust_remote_code=None):
        if os.environ.get("FAKE_UNSUPPORTED") == "tokenizer":
            raise ValueError("custom code")
        assert os.path.isdir(path), "the tokenizer must come from the downloaded commit"
        tokenizer, config = cls(), os.path.join(path, "tokenizer_config.json")
        tokenizer.name = json.load(open(config)).get("tokenizer_class") if os.path.exists(config) else None
        return tokenizer
    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return f"<{messages[0]['role']}>" + messages[0]["content"] + ("<assistant>" if add_generation_prompt else "")
    def __call__(self, text, add_special_tokens, return_tensors=None):
        assert not add_special_tokens, "the template already has the special tokens"
        if return_tensors is None:
            if os.environ.get("FAKE_NO_VOCABULARY"):
                return {"input_ids": []}
            wrong = os.environ.get("FAKE_WRONG_TOKENS") or self.name in ("LlamaTokenizer", "LlamaTokenizerFast")
            return {"input_ids": text.split() if wrong else list(text)}
        assert text.startswith("<user>"), "the model must read the template"
        return {"input_ids": Ids()}
    def decode(self, ids, skip_special_tokens):
        if os.environ.get("FAKE_EMPTY_ANSWER"):
            return " \\n" if skip_special_tokens else "<eos>"
        return "answer " + "".join(i for i in ids if not (skip_special_tokens and i == "<eos>"))
class AutoModelForCausalLM:
    @classmethod
    def from_pretrained(cls, path, output_loading_info):
        log("calibrate", path=str(path))
        return cls(), {"missing_keys": {"score.weight"} if os.environ.get("FAKE_MISSING") else set()}
    def eval(self): return self
    def generate(self, **kwargs):
        assert "input_ids" in kwargs
        assert (kwargs["do_sample"], kwargs["max_new_tokens"]) == (False, 128)
        return [["p", "p", "p", "o", "k", "<eos>"]]
'''
TOKENIZATION_AUTO = '''
def tokenizer_class_from_name(name):
    return object if name in ("Qwen2Tokenizer", "LlamaTokenizer") else None
'''
TOKENIZERS = '''
import os, types
class Tokenizer:
    @classmethod
    def from_file(cls, path):
        assert os.path.isfile(path)
        return cls()
    length, padding = 9, ["<pad>"]
    def no_padding(self): self.padding = []
    def no_truncation(self): self.length = None
    def encode(self, text, add_special_tokens):
        return types.SimpleNamespace(
            ids=list(text)[:self.length] + self.padding + (["<eos>"] if add_special_tokens else []))
'''
RKLLM = '''
import os, shutil, signal, sys, time, types
from fake_log import log
def disk_usage(path):
    assert os.path.basename(path) == "lib"
    return types.SimpleNamespace(free=int(os.environ.get("FAKE_FREE", 2**30)))
shutil.disk_usage = disk_usage
class RKLLM:
    def load_huggingface(self, load_weight=True, **kwargs):
        if not load_weight:
            log("check", config=open(kwargs["model"] + "/config.json").read(), **kwargs)
            time.sleep(float(os.environ.get("FAKE_CHECK_SECONDS", 0)))
            stream = getattr(sys, os.environ.get("FAKE_CHECK_STREAM", "stdout"))
            stream.buffer.write(os.environ.get("FAKE_CHECK", "No weight file found").encode("latin-1"))
            stream.flush()
            if os.environ.get("FAKE_FAIL") == "check":
                os.kill(os.getpid(), signal.SIGSEGV)
            return -1
        log("load", **kwargs)
        return -1 if os.environ.get("FAKE_FAIL") == "load" else 0
    def build(self, **kwargs):
        log("build", **kwargs)
        if os.environ.get("FAKE_FAIL") == "hang":
            signal.pause()
        if os.environ.get("FAKE_FAIL") == "exit":
            raise SystemExit(0)
        return -1 if os.environ.get("FAKE_FAIL") == "build" else 0
    def export_rkllm(self, path):
        if os.environ.get("FAKE_FAIL") == "skip":
            return 0
        with open(path, "w") as f:
            f.write("" if os.environ.get("FAKE_FAIL") == "empty" else "model")
        if os.environ.get("FAKE_FAIL") == "kill":
            os.kill(os.getpid(), signal.SIGKILL)
        if os.environ.get("FAKE_FAIL") == "crash":
            os.kill(os.getpid(), signal.SIGTERM)
        return -1 if os.environ.get("FAKE_FAIL") == "export" else 0
'''


class Converter:
    def __init__(self, tmp_path):
        self.work, self.log, fakes = tmp_path / "work", tmp_path / "log", tmp_path / "fakes"
        for name, text in {"fake_log.py": LOG, "huggingface_hub/__init__.py": HUB,
                           "huggingface_hub/errors.py": "class GatedRepoError(OSError): pass",
                           "transformers/__init__.py": TRANSFORMERS, "transformers/models/__init__.py": "",
                           "transformers/models/auto/__init__.py": "",
                           "transformers/models/auto/tokenization_auto.py": TOKENIZATION_AUTO,
                           "tokenizers.py": TOKENIZERS, "rkllm/__init__.py": "", "rkllm/api.py": RKLLM}.items():
            (fakes / name).parent.mkdir(parents=True, exist_ok=True)
            (fakes / name).write_text(text)
        self.env = {"PATH": os.environ["PATH"], "PYTHONPATH": str(fakes), "PYTHONDONTWRITEBYTECODE": "1",
                    "FAKE_LOG": str(self.log), "FAKE_COMMIT": COMMIT, "HF_TOKEN": TOKEN,
                    "TOOLKIT_VERSION": "1.3.1"}
        self.output = self.work / "out" / NAME

    def run(self, *args, repo="owner/Tiny-0.6B", **env):
        self.log.write_text("")
        result = subprocess.run([sys.executable, str(SCRIPT), repo, "--work", str(self.work), *args],
                                env={**self.env, **env}, capture_output=True, text=True, timeout=60)
        result.calls = [json.loads(line) for line in self.log.read_text().splitlines()]
        result.names = [call["call"] for call in result.calls]
        return result


@pytest.fixture
def converter(tmp_path):
    return Converter(tmp_path)


@pytest.fixture
def module():
    spec = importlib.util.spec_from_file_location("hf_model_converter", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_one_command_makes_a_model_folder(converter):
    result = converter.run()
    assert result.returncode == 0, result.stderr
    assert sorted(str(p.relative_to(converter.output)) for p in converter.output.rglob("*") if p.is_file()) == [
        "Modelfile", f"{NAME}.rkllm", "conversion.json", "tokenizer/config.json",
        "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json", "tokenizer/vocab.txt"]
    modelfile = (converter.output / "Modelfile").read_text()
    assert _model_utils().read_modelfile(modelfile) == {
        "FROM": f"{NAME}.rkllm", "HUGGINGFACE_PATH": "owner/Tiny-0.6B", "NUM_CTX": "4096"}
    assert list((converter.work / "build").iterdir()) == [], "an interrupted copy can look like a finished model"


def test_the_calibration_data_has_the_prompt_in_the_template_and_only_the_new_tokens(converter, tmp_path):
    prompts = tmp_path / "prompts"
    prompts.write_text("žluťoučký\n  \n two \n", encoding="utf-8-sig")
    result = converter.run("--prompts", str(prompts))
    dataset = next(call for call in result.calls if call["call"] == "build")["dataset"]
    assert json.loads(Path(dataset).read_text()) == [
        {"input": "<user>žluťoučký<assistant>", "target": "answer ok"},
        {"input": "<user>two<assistant>", "target": "answer ok"}]


@pytest.mark.parametrize("target, cores, quant", [("rk3588", 3, "w8a8_g128"), ("rk3576", 2, "w4a16")])
def test_the_options_reach_the_toolkit(converter, target, cores, quant):
    result = converter.run("--target", target, "--quant", quant.upper(), "--revision", "v2")
    calls = {call["call"]: call for call in result.calls}
    assert calls["load"]["dtype"] == "float32"
    build = calls["build"]
    assert (build["target_platform"], build["num_npu_core"], build["quantized_dtype"], build["max_context"]) == (
        target, cores, quant, 16384)
    assert (build["do_quantization"], build["optimization_level"], build["quantized_algorithm"],
            build["hybrid_rate"]) == (True, 1, "normal", 0)
    assert calls["model_info"]["revision"] == "v2" and calls["download"]["revision"] == COMMIT


def test_a_second_run_repeats_no_finished_step(converter):
    converter.run()
    result = converter.run("--context", "2048")
    assert (result.returncode, result.names) == (0, ["model_info"])
    assert "NUM_CTX=2048\n" in (converter.output / "Modelfile").read_text()


@pytest.mark.parametrize("args, env, steps", [
    ([], {"TOOLKIT_VERSION": "2.0.0"}, ["load", "build"]),
    (["--prompts", "other"], {}, ["calibrate", "load", "build"]),
    ([], {"FAKE_COMMIT": "f" * 40}, ["download", "download", "calibrate", "load", "build"])],
    ids=["toolkit", "prompts", "commit"])
def test_a_changed_input_repeats_the_steps_that_use_it(converter, tmp_path, monkeypatch, args, env, steps):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "other").write_text("other")
    converter.run()
    assert converter.run(*args, **env).names == ["model_info", *steps]


def test_a_new_model_never_stays_beside_the_old_modelfile_and_tokenizer(converter):
    converter.run()
    for step in ("download", "calibrate", "convert"):
        assert converter.run("--step", step, FAKE_COMMIT="f" * 40).returncode == 0
    assert {p.name for p in converter.output.iterdir()} == {f"{NAME}.rkllm", "conversion.json"}


def test_an_interrupted_download_is_not_finished(converter):
    result = converter.run(FAKE_FAIL="download")
    assert result.returncode == 1 and "The step 'download' failed" in result.stderr
    assert "connection lost" in result.stderr and "restricted" not in result.stderr
    assert "download" in converter.run().names


def test_a_deleted_source_folder_is_downloaded_again(converter):
    converter.run("--step", "download")
    for folder in (converter.work / "source").iterdir():
        shutil.rmtree(folder)
    assert converter.run().returncode == 0


@pytest.mark.parametrize("missing", ["FAKE_NO_TEMPLATE", "FAKE_NO_TOKENIZER_CONFIG"])
def test_a_template_in_a_file_of_its_own_is_enough(converter, missing):
    assert converter.run(FAKE_TEMPLATE_FILE="1", **{missing: "1"}).returncode == 0
    assert (converter.output / "tokenizer" / "chat_template.jinja").exists()


def test_a_model_with_missing_weights_stops(converter):
    result = converter.run(FAKE_MISSING="1")
    assert result.returncode == 1 and "Missing weights: score.weight" in result.stderr
    assert "build" not in result.names


def test_an_unknown_model_stops_without_a_traceback(converter):
    result = converter.run(FAKE_NO_REPO="1")
    assert result.returncode == 1 and "404 not found" in result.stderr and "Traceback" not in result.stderr


def test_the_memory_warning_comes_before_the_conversion(converter, module, monkeypatch, capsys):
    converter.run("--step", "download")
    converter.run("--step", "calibrate")
    monkeypatch.setattr(sys, "argv", ["convert.py", "owner/Tiny-0.6B", "--work", str(converter.work),
                                      "--step", "convert"])
    monkeypatch.setattr(module, "find_commit", lambda repo, revision: COMMIT)
    monkeypatch.setattr(module, "memory_limit", lambda: 1)
    monkeypatch.setattr(module, "run_step", lambda step, job, token: print("run", step))
    module.main()
    out = capsys.readouterr().out
    assert 0 <= out.index("WARNING: the conversion can need") < out.index("run convert")


@pytest.mark.parametrize("failure, text", [
    ("load", "could not load"), ("build", "could not quantize"), ("export", "could not export"),
    ("skip", "wrote no model file"), ("empty", "wrote no model file"), ("exit", "ended without a result"), ("kill", "memory was full"),
    ("crash", "The step 'convert' failed (SIGTERM)")])
def test_a_failed_conversion_leaves_no_model_and_continues_later(converter, failure, text):
    result = converter.run(FAKE_FAIL=failure)
    assert result.returncode == 1 and text in result.stderr
    assert not converter.output.exists()
    result = converter.run()
    assert (result.returncode, result.names) == (0, ["model_info", "load", "build"])


def test_a_full_disk_of_the_container_stops_before_the_conversion(converter):
    result = converter.run(FAKE_FREE=str(2**30 - 1))
    assert result.returncode == 1 and "has 1023 MiB of free space, but the conversion needs 1024 MiB" in result.stderr
    assert "load" not in result.names and not converter.output.exists()


@pytest.mark.parametrize("failure", ["build", "skip"])
def test_a_failed_new_conversion_keeps_the_old_model(converter, failure):
    converter.run()
    old = sorted(converter.output.rglob("*"))
    assert converter.run(TOOLKIT_VERSION="2.0.0", FAKE_FAIL=failure).returncode == 1
    assert sorted(converter.output.rglob("*")) == old
    assert "build" not in converter.run().names
    assert "build" in converter.run(TOOLKIT_VERSION="2.0.0").names


def test_a_partial_file_of_a_killed_export_is_never_used(converter):
    converter.run(FAKE_FAIL="kill")
    assert list((converter.work / "build").iterdir())
    assert converter.run(FAKE_FAIL="skip").returncode == 1
    assert not converter.output.exists()


def group_exists(pid):
    try:
        os.killpg(pid, 0)
        return True
    except (ProcessLookupError, PermissionError):  # macOS refuses the signal to a group of ended processes
        return False


def test_a_running_step_holds_the_lock_and_stops_at_an_interrupt(converter):
    converter.log.write_text("")
    process = subprocess.Popen([sys.executable, str(SCRIPT), "owner/Tiny-0.6B", "--work", str(converter.work)],
                               env={**converter.env, "FAKE_FAIL": "hang"}, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, start_new_session=True,
                               # A shell starts background jobs with SIGINT ignored, and children inherit that
                               preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))
    try:
        deadline = time.monotonic() + 30
        while '"build"' not in converter.log.read_text():
            assert process.poll() is None and time.monotonic() < deadline
            time.sleep(0.02)
        folder = os.open(converter.work, os.O_RDONLY)
        try:
            with pytest.raises(BlockingIOError):
                fcntl.flock(folder, fcntl.LOCK_SH | fcntl.LOCK_NB)
        finally:
            os.close(folder)
        process.send_signal(signal.SIGINT)
        assert process.wait(timeout=10) == 1
        while group_exists(process.pid):
            assert time.monotonic() < deadline
            time.sleep(0.02)
    finally:
        if group_exists(process.pid):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def test_a_model_of_another_owner_is_not_replaced(converter):
    converter.run()
    result = converter.run(repo="other/Tiny-0.6B")
    assert (result.returncode, result.names) == (1, ["model_info"])
    assert "holds a model of owner/Tiny-0.6B" in result.stderr
    shutil.rmtree(converter.output)
    assert converter.run(repo="other/Tiny-0.6B").returncode == 0


@pytest.mark.skipif(os.geteuid() == 0, reason="root can write everywhere")
@pytest.mark.parametrize("folder", ["", "source", f"source/owner--Tiny-0.6B-{COMMIT[:12]}", "calibration", "build", "out",
                                    f"out/{NAME}", f"out/{NAME}/tokenizer"])
def test_a_folder_without_write_permission_stops_before_the_first_step(converter, folder):
    if folder:
        converter.run()
    else:
        converter.work.mkdir()
    (converter.work / folder).chmod(0o500)
    try:
        result = converter.run(TOOLKIT_VERSION="2.0.0")
    finally:
        (converter.work / folder).chmod(0o700)
    assert (result.returncode, result.names) == (1, ["model_info"])
    assert "No permission to write" in result.stderr


def test_a_file_in_place_of_a_folder_is_named(converter):
    converter.work.mkdir()
    (converter.work / "build").write_text("")
    assert "Cannot use" in converter.run().stderr
    (converter.work / "build").unlink()
    converter.output.parent.mkdir(exist_ok=True)
    converter.output.write_text("")
    result = converter.run()
    assert (result.returncode, result.names) == (1, ["model_info"]) and "is not a folder" in result.stderr


INDEX = '{"weight_map": {"a": "model-1.safetensors", "b": "model-2.safetensors"}}'


@pytest.mark.parametrize("index", [INDEX, '{"weight_map": {}}'])
def test_an_interrupted_second_download_never_counts_as_finished(converter, index):
    converter.env["FAKE_INDEX"] = index
    assert converter.run().returncode == 0
    for file in converter.work.rglob("*.safetensors"):
        file.unlink()
    assert converter.run(TOOLKIT_VERSION="2.0.0", FAKE_FAIL="second file").returncode == 1
    result = converter.run(TOOLKIT_VERSION="2.0.0")
    assert (result.returncode, result.names) == (0, ["model_info", "download", "download", "load", "build"])


def test_one_deleted_weight_file_is_downloaded_again(converter):
    converter.env["FAKE_INDEX"] = INDEX
    converter.run("--step", "download")
    next(converter.work.rglob("model-2.safetensors")).unlink()
    assert "download" in converter.run().names


def test_a_public_model_needs_no_token(converter):
    del converter.env["HF_TOKEN"]
    result = converter.run()
    assert result.returncode == 0, result.stderr


def test_a_model_without_its_settings_file_is_converted_again_with_a_message(converter):
    converter.run()
    (converter.output / "conversion.json").unlink()
    result = converter.run()
    assert (result.returncode, result.names) == (0, ["model_info", "load", "build"])
    assert "has no settings file" in result.stdout


def test_a_failed_write_leaves_no_file(module, tmp_path):
    with pytest.raises(UnicodeEncodeError):
        module.write_text(tmp_path / "result.json", "\udc80")
    assert not (tmp_path / "result.json").exists()


def test_a_model_without_a_context_limit_keeps_the_option(converter):
    assert converter.run(FAKE_CONFIG="{}").returncode == 0
    assert "NUM_CTX=4096\n" in (converter.output / "Modelfile").read_text()


def test_deleted_weights_are_downloaded_again(converter):
    converter.run("--step", "download")
    for file in converter.work.rglob("*.safetensors"):
        file.unlink()
    assert "download" in converter.run().names


@pytest.mark.parametrize("env", [
    {"FAKE_NO_TEMPLATE": "1", "FAKE_TEMPLATE_JSON": "1"}, {"FAKE_TOKENIZER": '{"chat_template": null}'}],
    ids=["missing", "null"])
def test_a_model_without_a_chat_template_stops_before_the_weights(converter, env):
    result = converter.run(**env)
    assert result.returncode == 1 and "has no chat template" in result.stderr
    assert result.names == ["model_info", "download"]


TINY = '{"architectures": ["TinyLM"]}'
REFUSED = "\x1b[31mE Not support TinyLM!\x1b[0m\n"


@pytest.mark.parametrize("config, stream", [
    (TINY, "stdout"), (TINY, "stderr"), ('{"architectures": ["OtherLM", "TinyLM"]}', "stdout")],
    ids=["one", "on stderr", "second of two"])
def test_an_architecture_that_the_toolkit_refuses_stops_before_the_weights(converter, config, stream):
    result = converter.run(FAKE_CONFIG=config, FAKE_CHECK=REFUSED, FAKE_CHECK_STREAM=stream)
    assert (result.returncode, result.names) == (1, ["model_info", "download", "check"])
    assert "rkllm-toolkit 1.3.1 does not support the architecture TinyLM of owner/Tiny-0.6B" in result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize("env", [
    {}, {"FAKE_CHECK": "Not support the tokenization TinyLM!"}, {"FAKE_CHECK": "Not support TinyLMForVision!"},
    {"FAKE_CHECK": "\xff\xfe"}],
    ids=["supported", "other message", "longer name", "not UTF-8"])
def test_a_check_without_a_refusal_continues(converter, env):
    result = converter.run(FAKE_CONFIG=TINY, **env)
    assert result.returncode == 0, result.stderr
    assert result.names[:4] == ["model_info", "download", "check", "download"] and converter.output.exists()
    assert "No weight file" not in result.stdout + result.stderr and "did not work" not in result.stdout


def test_a_crash_of_the_check_is_reported_and_continues(converter):
    result = converter.run(FAKE_CONFIG=TINY, FAKE_FAIL="check", FAKE_CHECK="Catch exception\n2\n3\n4\n5\n6\n")
    assert result.returncode == 0 and converter.output.exists(), result.stderr
    assert "did not work (exit code -11)" in result.stdout
    assert "The last output was:\n2\n3\n4\n5\n6\n" in result.stdout


def test_an_error_that_the_toolkit_catches_is_reported_and_continues(converter):
    result = converter.run(FAKE_CONFIG=TINY, FAKE_CHECK="Catch exception when loading model: " + "x" * 2000)
    assert result.returncode == 0 and converter.output.exists(), result.stderr
    assert "did not work (an error in the toolkit)" in result.stdout
    assert "The last output was:\n" + "x" * 1000 + "\n" in result.stdout


def test_a_refusal_before_a_crash_stops(converter):
    result = converter.run(FAKE_CONFIG=TINY, FAKE_CHECK=REFUSED, FAKE_FAIL="check")
    assert (result.returncode, result.names) == (1, ["model_info", "download", "check"])


def test_a_python_file_in_the_work_folder_does_not_replace_a_module_of_the_check(converter, monkeypatch, tmp_path):
    (tmp_path / "current").mkdir()
    (tmp_path / "current" / "fake_log.py").write_text("raise ImportError")
    monkeypatch.chdir(tmp_path / "current")
    assert converter.run(FAKE_CONFIG=TINY, FAKE_CHECK=REFUSED).names == ["model_info", "download", "check"]


def test_the_check_reads_the_downloaded_model_as_the_conversion_does(converter):
    calls = {call["call"]: call for call in converter.run(FAKE_CONFIG=TINY).calls}
    del calls["check"]["config"]
    assert {**calls["check"], "call": "load"} == calls["load"]


@pytest.mark.parametrize("config", ["{}", '{"architectures": null}'], ids=["missing", "null"])
def test_a_config_without_architectures_is_not_checked(converter, config):
    result = converter.run(FAKE_CONFIG=config)
    assert result.returncode == 0 and "check" not in result.names


def test_a_check_above_the_time_limit_is_reported_and_continues(converter, module, monkeypatch, tmp_path, capsys):
    (tmp_path / "config.json").write_text(TINY)
    for name, value in {**converter.env, "FAKE_CHECK_SECONDS": "10", "FAKE_CHECK": REFUSED}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(module, "ARCHITECTURE_CHECK_SECONDS", 1)
    module.check_architecture(types.SimpleNamespace(source=tmp_path, repo="owner/Tiny-0.6B",
                                                    settings={"toolkit": "1.3.1"}))
    report = capsys.readouterr().out
    assert "did not work (no end after 1 seconds)" in report and report.endswith("The last output was:\nnone\n")


def test_a_refusal_before_the_time_limit_stops(module, monkeypatch, tmp_path):
    def run(command, stdout, timeout, **kwargs):
        stdout.write(REFUSED.encode())
        raise subprocess.TimeoutExpired(command, timeout)
    (tmp_path / "config.json").write_text(TINY)
    monkeypatch.setattr(module.subprocess, "run", run)
    with pytest.raises(SystemExit, match="does not support the architecture TinyLM"):
        module.check_architecture(types.SimpleNamespace(source=tmp_path, repo="owner/Tiny-0.6B",
                                                        settings={"toolkit": "1.3.1"}))


def test_an_empty_answer_stops_the_calibration(converter):
    result = converter.run(FAKE_EMPTY_ANSWER="1")
    assert result.returncode == 1 and "empty answer to prompt 1" in result.stderr
    assert "build" not in result.names


def test_the_token_reaches_only_hugging_face(converter):
    result = converter.run(FAKE_CONFIG=TINY)
    assert {call["call"]: call["token"] for call in result.calls} == {
        "model_info": TOKEN, "download": TOKEN, "check": None, "calibrate": None, "load": None, "build": None}
    assert TOKEN not in result.stdout + result.stderr
    assert all(TOKEN.encode() not in p.read_bytes() for p in converter.work.rglob("*") if p.is_file())


def test_the_token_does_not_reach_a_single_later_step(converter):
    converter.run("--step", "download")
    assert [call["token"] for call in converter.run("--step", "calibrate").calls] == [TOKEN, None]


def test_a_single_step_needs_the_steps_before_it(converter):
    result = converter.run("--step", "convert")
    assert result.returncode == 1 and "needs the step 'download' for commit" in result.stderr
    assert converter.run("--step", "download").names == ["model_info", "download", "download"]
    assert "needs the step 'calibrate' for commit" in converter.run("--step", "convert").stderr
    assert converter.run("--step", "calibrate").names == ["model_info", "calibrate"]
    assert converter.run("--step", "calibrate").names == ["model_info"]


def test_num_ctx_is_not_longer_than_the_model_supports(converter):
    result = converter.run("--context", "16384")
    assert "NUM_CTX=8192\n" in (converter.output / "Modelfile").read_text()
    assert "NUM_CTX is 8192" in result.stdout


@pytest.mark.parametrize("args", [["--context", "16385"], ["--context", "0"], ["--quant", "w4a16"], ["--target", "rk1"],
                                  ["--quant", "w8a8_g128", "--target", "rk3576"], ["--prompts", "missing"]])
def test_a_wrong_option_starts_nothing(converter, args):
    result = converter.run(*args)
    assert (result.returncode, result.names) == (2, [])


def test_the_parameters_of_all_weight_files_count(module, tmp_path):
    header = json.dumps({"a": {"shape": [2, 3]}}).encode()
    for name in ("model-1.safetensors", "model-2.safetensors"):
        (tmp_path / name).write_bytes(struct.pack("<Q", len(header)) + header)
    assert module.parameter_count(tmp_path) == 12


def test_the_memory_warning_compares_three_times_the_weights(module, tmp_path):
    header = json.dumps({"__metadata__": {}, "a": {"shape": [2**20, 2**10]}, "b": {"shape": []}}).encode()
    (tmp_path / "m.safetensors").write_bytes(struct.pack("<Q", len(header)) + header)
    parameters = module.parameter_count(tmp_path)
    assert parameters == 2**30 + 1
    assert "about 12 GiB of memory, but the container has 11 GiB" in module.memory_warning(parameters, 11 * 2**30)
    assert module.memory_warning(parameters, 13 * 2**30) is None


def test_the_memory_limit_is_the_smaller_of_machine_and_container(module, tmp_path):
    meminfo, cgroup = tmp_path / "meminfo", tmp_path / "memory.max"
    meminfo.write_text("MemTotal:       2048 kB\nMemFree: 1 kB\n")
    assert module.memory_limit(meminfo, cgroup) == 2048 * 1024
    cgroup.write_text("max\n")
    assert module.memory_limit(meminfo, cgroup) == 2048 * 1024
    cgroup.write_text("1000\n")
    assert module.memory_limit(meminfo, cgroup) == 1000


def test_the_toolkit_reads_the_downloaded_model(converter):
    calls = {call["call"]: call for call in converter.run().calls}
    assert Path(calls["load"]["model"]).parent == converter.work / "source"
    assert calls["load"]["device"] == "cpu"
    assert calls["calibrate"]["path"] == calls["load"]["model"]


def test_the_download_leaves_out_subfolders_and_the_second_copy_of_the_weights(converter):
    calls = [c for c in converter.run().calls if c["call"] == "download"]
    files = ["config.json", "tokenizer.model", "chat_template.jinja", "merges.txt", "model.safetensors",
             "original/model.safetensors", "onnx/config.json", "consolidated.safetensors"]
    assert {call["repo"] for call in calls} == {"owner/Tiny-0.6B"}
    wanted = {f for c in calls for f in files if any(fnmatchcase(f, p) for p in c["allow"])
              and not any(fnmatchcase(f, p) for p in c["ignore"])}
    assert wanted == {"config.json", "tokenizer.model", "chat_template.jinja", "merges.txt", "model.safetensors"}


def test_a_model_without_safetensors_stops_and_is_not_finished(converter):
    result = converter.run(FAKE_NO_WEIGHTS="1")
    assert result.returncode == 1 and "has no complete set of .safetensors files" in result.stderr
    assert "calibrate" not in result.names


def test_num_ctx_respects_the_limit_in_text_config(converter):
    converter.run(FAKE_CONFIG='{"text_config": {"max_position_embeddings": 2048}}')
    assert "NUM_CTX=2048\n" in (converter.output / "Modelfile").read_text()


def test_a_prompts_file_without_prompts_starts_nothing(converter, tmp_path):
    (tmp_path / "empty").write_text(" \n\n")
    result = converter.run("--prompts", str(tmp_path / "empty"))
    assert (result.returncode, result.names) == (1, []) and "has no prompts" in result.stderr


def test_a_removed_model_file_is_converted_again(converter):
    converter.run()
    (converter.output / f"{NAME}.rkllm").unlink()
    assert converter.run().names == ["model_info", "load", "build"]
    assert (converter.output / f"{NAME}.rkllm").exists()


@pytest.mark.parametrize("repo", ["Tiny-0.6B", "https://huggingface.co/owner/Tiny-0.6B"])
def test_a_wrong_model_name_starts_nothing(converter, repo):
    result = converter.run(repo=repo)
    assert (result.returncode, result.names) == (2, [])


def test_the_toolkit_and_the_model_folder_get_a_config_without_auto_map(converter):
    config = {"max_position_embeddings": 8192, "architectures": ["TinyLM"]}
    auto_map = {"auto_map": {"AutoConfig": "configuration_tiny.TinyConfig"}}
    result = converter.run(FAKE_CONFIG=json.dumps({**config, **auto_map}))
    assert json.loads(next(call for call in result.calls if call["call"] == "check")["config"]) == config
    source = next(call for call in result.calls if call["call"] == "load")["model"]
    for folder in (Path(source), converter.output / "tokenizer"):
        assert json.loads((folder / "config.json").read_text()) == config


def test_a_restored_older_model_folder_is_converted_again(converter):
    converter.run()
    shutil.copytree(converter.output, converter.work / "saved")
    newer = {"FAKE_COMMIT": "f" * 40}
    converter.run(**newer)
    shutil.rmtree(converter.output)
    shutil.move(converter.work / "saved", converter.output)
    assert converter.run(**newer).names == ["model_info", "load", "build"]


def test_a_complete_single_file_wins_over_an_index(converter):
    result = converter.run(FAKE_INDEX=INDEX, FAKE_SINGLE="1")
    assert result.returncode == 0, result.stderr


def test_a_failed_setup_is_reported(converter):
    converter.run()
    (converter.output / "Modelfile.part").mkdir()
    result = converter.run()
    assert result.returncode == 1 and "The step 'setup' failed" in result.stderr


def test_a_prompts_file_in_another_encoding_is_named(converter, tmp_path):
    prompts = tmp_path / "prompts"
    prompts.write_bytes("žluťoučký".encode("cp1250"))
    result = converter.run("--prompts", str(prompts))
    assert (result.returncode, result.names) == (1, [])
    assert result.stderr == f"{prompts} is not a UTF-8 text file.\n"


@pytest.mark.parametrize("original, env, expected", [
    ({"tokenizer_class": "TokenizersBackend"}, {}, {"tokenizer_class": "PreTrainedTokenizerFast"}),
    ({"tokenizer_class": "Qwen3_5Tokenizer"}, {}, {"tokenizer_class": "PreTrainedTokenizerFast"}),
    ({"tokenizer_class": "LlamaTokenizer"}, {"FAKE_NO_TOKENIZER_JSON": "1"}, {"tokenizer_class": "LlamaTokenizer"}),
    ({"tokenizer_class": "LlamaTokenizer", "add_prefix_space": True}, {},
     {"tokenizer_class": "PreTrainedTokenizerFast", "add_prefix_space": True}),
    ({"tokenizer_class": "LlamaTokenizer", "add_prefix_space": False}, {},
     {"tokenizer_class": "PreTrainedTokenizerFast", "add_prefix_space": False}),
    ({"tokenizer_class": "Qwen2Tokenizer", "auto_map": {"AutoTokenizer": ["tokenization_tiny.Tiny", None]}}, {},
     {"tokenizer_class": "Qwen2Tokenizer"}),
    ({"tokenizer_class": "Qwen2Tokenizer", "extra_special_tokens": {"a": "<a>"}}, {},
     {"tokenizer_class": "Qwen2Tokenizer", "extra_special_tokens": {"a": "<a>"}}),
    ({"extra_special_tokens": ["<b>"], "additional_special_tokens": ["<a>"]}, {},
     {"additional_special_tokens": ["<a>", "<b>"]}),
    ({"extra_special_tokens": ["<b>"], "additional_special_tokens": None}, {}, {"additional_special_tokens": ["<b>"]})],
    ids=["transformers 5", "qwen 3.5", "no tokenizer.json", "llama without tokenizer.model",
         "llama without prefix space", "auto_map of a known class", "unchanged", "two lists", "one list"])
def test_the_container_and_the_board_can_read_the_tokenizer(converter, original, env, expected):
    result = converter.run(FAKE_TOKENIZER=json.dumps(original), **env)
    assert ("cannot compare the tokenizer" in result.stdout) == ("FAKE_NO_TOKENIZER_JSON" in env)
    source = next(call for call in result.calls if call["call"] == "load")["model"]
    for folder in (Path(source), converter.output / "tokenizer"):
        assert json.loads((folder / "tokenizer_config.json").read_text()) == {"chat_template": "x", **expected}


@pytest.mark.parametrize("name, config, env", [
    ("LlamaTokenizer", {}, {}), ("LlamaTokenizerFast", {}, {}),
    ("LlamaTokenizer", {"add_prefix_space": True}, {"FAKE_TOKENIZER_MODEL": "1"})])
def test_only_the_container_replaces_a_llama_tokenizer_class(converter, name, config, env):
    result = converter.run(FAKE_TOKENIZER=json.dumps({"tokenizer_class": name, **config}), **env)
    source = next(call for call in result.calls if call["call"] == "load")["model"]
    in_container = json.loads((Path(source) / "tokenizer_config.json").read_text())
    assert in_container["tokenizer_class"] == "PreTrainedTokenizerFast"
    assert json.loads((converter.output / "tokenizer" / "tokenizer_config.json").read_text()) == {
        "chat_template": "x", "tokenizer_class": name, **config}


def test_a_rerun_after_a_failed_download_keeps_the_llama_tokenizer_class_for_the_board(converter):
    env = {"FAKE_TOKENIZER": json.dumps({"tokenizer_class": "LlamaTokenizer"}), "FAKE_KEEP": "1"}
    assert converter.run(FAKE_FAIL="download", **env).returncode == 1
    assert converter.run(**env).returncode == 0
    config = json.loads((converter.output / "tokenizer" / "tokenizer_config.json").read_text())
    assert config == {"chat_template": "x", "tokenizer_class": "LlamaTokenizer"}


def test_a_second_conversion_in_the_same_work_folder_stops(converter):
    converter.work.mkdir()
    folder = os.open(converter.work, os.O_RDONLY)
    try:
        fcntl.flock(folder, fcntl.LOCK_EX)
        result = converter.run()
    finally:
        os.close(folder)
    assert (result.returncode, result.names) == (1, ["model_info"])
    assert "Another conversion uses" in result.stderr
    assert converter.run().returncode == 0


def test_a_work_folder_without_lock_support_gives_a_message(module, monkeypatch, tmp_path, capsys):
    def flock(folder, operation):
        raise OSError(95, "Operation not supported")
    monkeypatch.setattr(module.fcntl, "flock", flock)
    module.lock_work_folder(tmp_path)
    assert "Operation not supported" in capsys.readouterr().out


UNKNOWN_CLASS = {"auto_map": {"AutoTokenizer": ["tokenization_tiny.Tiny", None]}}


@pytest.mark.parametrize("env, text", [
    ({"FAKE_WRONG_TOKENS": "1"}, "does not work correctly in this container"),
    ({"FAKE_NO_CONFIG": "1"}, "has no config.json"),
    ({"FAKE_UNSUPPORTED": "configuration"}, "cannot load the configuration of owner/Tiny-0.6B"),
    ({"FAKE_UNSUPPORTED": "tokenizer"}, "cannot load the tokenizer of owner/Tiny-0.6B"),
    ({"FAKE_UNSUPPORTED": "tokenizer"}, "The error was: ValueError: custom code"),
    ({"FAKE_NO_VOCABULARY": "1", "FAKE_NO_TOKENIZER_JSON": "1"}, "does not work correctly in this container"),
    ({"FAKE_TOKENIZER": json.dumps({"tokenizer_class": "TinyTokenizer", **UNKNOWN_CLASS})}, "needs its own Python code"),
    ({"FAKE_TOKENIZER": json.dumps(UNKNOWN_CLASS)}, "needs its own Python code"),
    ({"FAKE_GATED": "1"}, "add -e HF_TOKEN"), ({"FAKE_GATED": "1"}, "the request awaits a review")],
    ids=["wrong tokens", "no config", "configuration", "tokenizer", "original error", "no vocabulary", "unknown class", "no class",
         "restricted", "reason of the restriction"])
def test_an_unusable_model_stops_before_the_weights(converter, env, text):
    result = converter.run(**env)
    assert (result.returncode, result.names) == (1, ["model_info", "download"])
    assert text in result.stderr and "Traceback" not in result.stderr
