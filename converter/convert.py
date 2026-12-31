"""Convert a Hugging Face text model into an rkllama model folder.

Runs in the container that converter/Dockerfile builds.
"""
import argparse
import fcntl
import hashlib
import json
import math
import multiprocessing
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

STEPS = ("download", "calibrate", "convert", "setup")
NPU_CORES = {"rk3588": 3, "rk3576": 2}
# RKLLM SDK 1.3.1, quantized_dtype of build()
QUANT_TYPES = {"rk3588": ("w8a8", "w8a8_g128", "w8a8_g256", "w8a8_g512"),
               "rk3576": ("w8a8", "w4a16", "w4a16_g32", "w4a16_g64", "w4a16_g128")}
MAX_CONTEXT = 16384  # RKLLM SDK 1.3.1, max_context of build()
CALIBRATION_TOKENS = 128
FREE_SPACE = 2**30  # Qwen3.5-0.8B needed 58 MB
TEXT_FILES = ["*.json", "*.jinja", "*.model", "*.txt"]
# Some repositories hold the same weights a second time as consolidated*.safetensors
IGNORED_FILES = ["*/*", "consolidated*"]
# With these classes, transformers 5.8.0 in the container ignores a part of tokenizer.json. The board needs them,
# because transformers 4.57.6 adds no BOS token to a raw prompt of some models if the class is another one
LLAMA_TOKENIZERS = ["LlamaTokenizer", "LlamaTokenizerFast"]
BOARD_CLASS = "board_tokenizer_class"
ARCHITECTURE_CHECK = """
import sys
from rkllm.api import RKLLM
RKLLM().load_huggingface(model=sys.argv[1], device="cpu", dtype="float32", load_weight=False)
"""
ARCHITECTURE_CHECK_SECONDS = 120
TOKENIZER_TEST = "Explain in two sentences: why is the sky blue?\n  x = 12.5 # 你好, žluťoučký"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", help="Hugging Face model, for example Qwen/Qwen3-0.6B")
    parser.add_argument("--revision", default="main", help="branch, tag or commit (default: main)")
    parser.add_argument("--target", choices=NPU_CORES, default="rk3588",
                        help="NPU of the board (default: rk3588)")
    quant_types = "; ".join(f"{target}: {', '.join(types)}" for target, types in QUANT_TYPES.items())
    parser.add_argument("--quant", type=str.lower, default="w8a8",
                        help=f"quantization type (default: w8a8). {quant_types}")
    parser.add_argument("--context", type=int, default=4096,
                        help=f"NUM_CTX in the Modelfile, at most {MAX_CONTEXT} (default: 4096)")
    parser.add_argument("--prompts", type=Path, default=Path(__file__).with_name("prompts.txt"),
                        help="calibration prompts, one on each line")
    parser.add_argument("--step", choices=STEPS, help="run only this step")
    parser.add_argument("--work", type=Path, default=Path("/work"), help="work folder (default: /work)")
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", args.repo, re.ASCII):
        parser.error(f"'{args.repo}' is not a Hugging Face model name: use <owner>/<name>")
    if args.quant not in QUANT_TYPES[args.target]:
        parser.error(f"--quant for {args.target} must be one of: {', '.join(QUANT_TYPES[args.target])}")
    if not args.prompts.is_file():
        parser.error(f"the prompts file {args.prompts} does not exist in the container")
    if not 1 <= args.context <= MAX_CONTEXT:
        parser.error(f"--context must be from 1 to {MAX_CONTEXT}")
    return args


class Job:
    def __init__(self, args, commit, prompts):
        self.repo, self.commit, self.prompts = args.repo, commit, prompts
        self.target, self.quant, self.context = args.target, args.quant, args.context
        self.name = f"{args.repo.split('/')[1]}-{args.quant}-{args.target}"
        key = f"{args.repo.replace('/', '--')}-{commit[:12]}"
        prompts_hash = hashlib.sha256("\n".join(prompts).encode()).hexdigest()[:12]
        self.source = args.work / "source" / key
        self.downloaded = self.source / ".done"
        self.calibration = args.work / "calibration" / f"{key}-{prompts_hash}.json"
        self.build = args.work / "build" / f"{self.name}.rkllm"
        self.output = args.work / "out" / self.name
        self.model = self.output / f"{self.name}.rkllm"
        self.record = self.output / "conversion.json"
        self.settings = {"repo": args.repo, "commit": commit, "target": args.target, "quant": args.quant,
                         "prompts": prompts_hash, "toolkit": os.environ.get("TOOLKIT_VERSION", "unknown")}

    def is_finished(self, step):
        if step == "download":
            return self.downloaded.exists() and has_weights(self.source)
        if step == "calibrate":
            return self.calibration.exists()
        if step == "convert":
            return self.model.exists() and self.record.exists() and read_json(self.record) == self.settings
        return False


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_text(text, encoding="utf-8")
    os.replace(part, path)


def has_chat_template(source):
    if (source / "chat_template.jinja").exists():
        return True
    config = source / "tokenizer_config.json"
    return config.exists() and bool(read_json(config).get("chat_template"))


def has_weights(source):
    index = source / "model.safetensors.index.json"
    if index.exists() and not (source / "model.safetensors").exists():
        files = set(read_json(index).get("weight_map", {}).values())
        if files:
            return all((source / file).exists() for file in files)
    return any(source.glob("*.safetensors"))


def adapt_configs(source):
    # rkllm-toolkit 1.3.1 imports the Python files that auto_map names, also for models that transformers has
    # built in. The download does not contain these files
    config = read_json(source / "config.json")
    if config.pop("auto_map", None):
        write_text(source / "config.json", json.dumps(config, indent=2))
    if not (source / "tokenizer_config.json").exists():
        return
    config = read_json(source / "tokenizer_config.json")
    name = config.get("tokenizer_class")
    if config.pop("auto_map", None):
        from transformers.models.auto.tokenization_auto import tokenizer_class_from_name
        # For an unknown class, transformers 5.8.0 can use a general class without an error
        if not name or tokenizer_class_from_name(name) is None:
            sys.exit("The tokenizer of this model needs its own Python code, which this tool does not support.")
    # transformers 4.57.6 does not know TokenizersBackend and Qwen3_5Tokenizer
    if name in ["TokenizersBackend", "Qwen3_5Tokenizer", *LLAMA_TOKENIZERS] and (source / "tokenizer.json").exists():
        config["tokenizer_class"] = "PreTrainedTokenizerFast"
        # With add_prefix_space, transformers 4.57.6 loads the original class only from tokenizer.model
        if name in LLAMA_TOKENIZERS and (config.get("add_prefix_space") is None
                                         or (source / "tokenizer.model").exists()):
            config[BOARD_CLASS] = name
    # transformers 4.57.6 accepts only a dictionary in extra_special_tokens
    if isinstance(config.get("extra_special_tokens"), list):
        config["additional_special_tokens"] = [*(config.get("additional_special_tokens") or []),
                                               *config.pop("extra_special_tokens")]
    write_text(source / "tokenizer_config.json", json.dumps(config, ensure_ascii=False, indent=2))


def check_support(job):
    from transformers import AutoConfig, AutoTokenizer

    for part, loader in (("configuration", AutoConfig), ("tokenizer", AutoTokenizer)):
        try:
            loader.from_pretrained(job.source, trust_remote_code=False)
        except Exception as e:
            sys.exit(f"transformers in this container cannot load the {part} of {job.repo}. The model can need its "
                     "own Python code or a newer transformers version, which this tool does not support, or its files "
                     f"can be incomplete or damaged. The error was: {type(e).__name__}: {e}")


def check_architecture(job):
    """Stop if the output of rkllm-toolkit refuses the architecture, also before a crash or the time limit. Without a
    refusal, the converter continues."""
    names = read_json(job.source / "config.json").get("architectures")
    if not names:
        return
    print("Asking rkllm-toolkit if it supports the architecture. This can take a minute.", flush=True)
    env = {name: value for name, value in os.environ.items() if name != "HF_TOKEN"}
    # A file, because a process that the toolkit left behind can hold a pipe open until the time limit
    with tempfile.TemporaryFile() as output:
        try:
            # -P keeps the Python files of the work folder out of the imports of the toolkit
            code = subprocess.run([sys.executable, "-P", "-c", ARCHITECTURE_CHECK, str(job.source)], env=env,
                                  stdout=output, stderr=subprocess.STDOUT, timeout=ARCHITECTURE_CHECK_SECONDS).returncode
            problem = f"exit code {code}" if code else None
        except subprocess.TimeoutExpired:
            problem = f"no end after {ARCHITECTURE_CHECK_SECONDS} seconds"
        output.seek(0)
        text = output.read().decode(errors="replace")
    # rkllm-toolkit 1.3.1 returns -1 for a supported architecture too, because the folder has no weights
    for name in names:
        if f"Not support {name}!" in text:
            sys.exit(f"rkllm-toolkit {job.settings['toolkit']} does not support the architecture {name} of {job.repo}.")
    # rkllm-toolkit 1.3.1 catches an error in the loading of a model, prints it and ends with exit code 0
    if not problem and "Catch exception" in text:
        problem = "an error in the toolkit"
    if problem:
        last = "\n".join(text.strip().splitlines()[-5:])[-1000:] or "none"
        print(f"The check of the architecture did not work ({problem}), so the converter continues without it. "
              f"The last output was:\n{last}", flush=True)


def tokenizer_is_correct(source):
    """transformers can split a text in another way than tokenizer.json, without an error."""
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer

    ids = AutoTokenizer.from_pretrained(source)(TOKENIZER_TEST, add_special_tokens=False)["input_ids"]
    if not (source / "tokenizer.json").exists():
        print("The model has no tokenizer.json, so the tool cannot compare the tokenizer.", flush=True)
        # Without vocabulary files, transformers 5.8.0 makes an empty tokenizer and reports no error
        return bool(ids)
    tokenizer = Tokenizer.from_file(str(source / "tokenizer.json"))
    # Some fine-tuned models store a fixed text length, which transformers does not use here
    tokenizer.no_padding()
    tokenizer.no_truncation()
    return ids == tokenizer.encode(TOKENIZER_TEST, add_special_tokens=False).ids


def download(job):
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import GatedRepoError

    def fetch(patterns):
        try:
            snapshot_download(job.repo, revision=job.commit, local_dir=job.source,
                              allow_patterns=patterns, ignore_patterns=IGNORED_FILES)
        except GatedRepoError as e:
            sys.exit(f"Access to {job.repo} is restricted. Accept the license on its Hugging Face page, export "
                     "HF_TOKEN in your shell and add -e HF_TOKEN after --rm in the docker run command. "
                     f"The answer of Hugging Face was: {e}")

    job.downloaded.unlink(missing_ok=True)
    fetch(TEXT_FILES)
    if not has_chat_template(job.source):
        sys.exit(f"{job.repo} has no chat template. rkllama cannot chat with it, so the conversion stops.")
    if not (job.source / "config.json").exists():
        sys.exit(f"{job.repo} has no config.json, so it is not a complete model.")
    adapt_configs(job.source)
    check_support(job)
    if not tokenizer_is_correct(job.source):
        sys.exit(f"The tokenizer of {job.repo} does not work correctly in this container. The calibration would use "
                 "wrong text, so the conversion stops.")
    check_architecture(job)
    fetch(["*.safetensors"])
    if not has_weights(job.source):
        sys.exit(f"{job.repo} has no complete set of .safetensors files.")
    write_text(job.downloaded, job.commit)


def calibrate(job):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(job.source)
    model, info = AutoModelForCausalLM.from_pretrained(job.source, output_loading_info=True)
    if info["missing_keys"]:
        sys.exit(f"{job.repo} is not a complete text generation model. Missing weights: "
                 f"{', '.join(sorted(info['missing_keys'])[:5])}")
    model.eval()
    samples = []
    for number, prompt in enumerate(job.prompts, 1):
        text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                             add_generation_prompt=True)
        # The template already has the special tokens
        inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False)
        output = model.generate(**inputs, max_new_tokens=CALIBRATION_TOKENS, do_sample=False)
        answer = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        if not answer.strip():
            sys.exit(f"The model gave an empty answer to prompt {number}: {prompt}")
        samples.append({"input": text, "target": answer})
        print(f"Calibration prompt {number} of {len(job.prompts)} is done.", flush=True)
    write_text(job.calibration, json.dumps(samples, ensure_ascii=False, indent=1))


def convert(job):
    import rkllm
    from rkllm.api import RKLLM

    # rkllm-toolkit 1.3.1 writes temporary files into this folder. If the disk is full, it reports no error and
    # writes a damaged model
    free = shutil.disk_usage(Path(rkllm.__path__[0]) / "lib").free
    if free < FREE_SPACE:
        sys.exit(f"The disk of the container has {free // 2**20} MiB of free space, but the conversion needs "
                 f"{FREE_SPACE // 2**20} MiB for temporary files. Give Docker more disk space, or delete images "
                 "that you do not need.")

    def check(action, result):
        if result != 0:
            sys.exit(f"rkllm-toolkit could not {action} the model. Read its messages above.")

    job.build.unlink(missing_ok=True)
    llm = RKLLM()
    # On a CPU, rkllm-toolkit 1.3.1 replaces float16 and bfloat16 by float32
    check("load", llm.load_huggingface(model=str(job.source), device="cpu", dtype="float32"))
    check("quantize", llm.build(do_quantization=True, optimization_level=1, quantized_dtype=job.quant,
                                quantized_algorithm="normal", target_platform=job.target,
                                num_npu_core=NPU_CORES[job.target], dataset=str(job.calibration),
                                hybrid_rate=0, max_context=MAX_CONTEXT))
    check("export", llm.export_rkllm(str(job.build)))
    if not job.build.exists() or job.build.stat().st_size == 0:
        sys.exit("rkllm-toolkit reported no error, but it wrote no model file. Read its messages above.")
    # The old Modelfile and tokenizer do not always fit the new model
    if job.output.exists():
        shutil.rmtree(job.output)
    job.output.mkdir(parents=True)
    write_text(job.record, json.dumps(job.settings, indent=1))
    os.replace(job.build, job.model)


def model_context(source):
    config = read_json(source / "config.json")
    return config.get("max_position_embeddings") or config.get("text_config", {}).get("max_position_embeddings")


def setup(job):
    context, limit = job.context, model_context(job.source)
    if limit and context > limit:
        print(f"NUM_CTX is {limit}, because the model supports at most {limit} tokens.")
        context = limit
    tokenizer = job.output / "tokenizer"
    shutil.rmtree(tokenizer, ignore_errors=True)
    tokenizer.mkdir(parents=True)
    for pattern in TEXT_FILES:
        for file in job.source.glob(pattern):
            if not file.name.endswith(".safetensors.index.json"):
                shutil.copyfile(file, tokenizer / file.name)
    if (tokenizer / "tokenizer_config.json").exists():
        config = read_json(tokenizer / "tokenizer_config.json")
        if BOARD_CLASS in config:
            config["tokenizer_class"] = config.pop(BOARD_CLASS)
            write_text(tokenizer / "tokenizer_config.json", json.dumps(config, ensure_ascii=False, indent=2))
    write_text(job.output / "Modelfile",
               f'FROM="{job.model.name}"\n\nHUGGINGFACE_PATH="{job.repo}"\n\nNUM_CTX={context}\n')


def parameter_count(source):
    count = 0
    for file in source.glob("*.safetensors"):
        with file.open("rb") as f:
            header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        count += sum(math.prod(tensor["shape"]) for name, tensor in header.items() if name != "__metadata__")
    return count


def memory_limit(meminfo=Path("/proc/meminfo"), cgroup=Path("/sys/fs/cgroup/memory.max")):
    limits = []
    if meminfo.exists():
        limits.append(int(re.search(r"MemTotal:\s+(\d+) kB", meminfo.read_text()).group(1)) * 1024)
    if cgroup.exists() and cgroup.read_text().strip() != "max":
        limits.append(int(cgroup.read_text()))
    return min(limits, default=None)


def memory_warning(parameters, limit):
    # Measured with Qwen3.5-2B: 1.9 times the size of the float32 weights was too little, 3.8 times was enough
    needed = 3 * parameters * 4
    if limit is None or limit >= needed:
        return None
    return (f"WARNING: the conversion can need about {needed / 2**30:.0f} GiB of memory, but the container has "
            f"{limit / 2**30:.0f} GiB. If it stops, give Docker more memory.")


def find_commit(repo, revision):
    from huggingface_hub import HfApi
    try:
        return HfApi().model_info(repo, revision=revision).sha
    except Exception as e:
        sys.exit(f"Hugging Face gave no information about {repo} at '{revision}': {e}")


def run_step(step, job, token):
    """Run a step in a process of its own, because the system kills the process that uses too much memory."""
    if step == "download" and token:
        os.environ["HF_TOKEN"] = token
    process = multiprocessing.get_context("spawn").Process(target=globals()[step], args=(job,))
    process.start()
    os.environ.pop("HF_TOKEN", None)
    try:
        process.join()
    except KeyboardInterrupt:
        process.kill()
        process.join()
        sys.exit(f"The step '{step}' was interrupted. Run the command again to continue.")
    if process.exitcode == -signal.SIGKILL:
        sys.exit(f"The step '{step}' was killed, probably because the memory was full. "
                 "Give Docker more memory, or use a computer with more memory. "
                 "Then run the command again: finished steps are not repeated.")
    if process.exitcode:
        reason = f" ({signal.Signals(-process.exitcode).name})" if process.exitcode < 0 else ""
        sys.exit(f"The step '{step}' failed{reason}.")
    if step != "setup" and not job.is_finished(step):
        sys.exit(f"The step '{step}' ended without a result. Read its messages above.")


def check_output(job):
    if job.output.exists() and not job.record.exists():
        print(f"{job.output} has no settings file {job.record.name}. The conversion replaces this folder.", flush=True)
    elif job.output.exists():
        other = read_json(job.record)["repo"]
        if other != job.repo:
            sys.exit(f"{job.output} holds a model of {other}. Move this folder away first.")
    parents = [path.parent for path in (job.source, job.calibration, job.build, job.output)]
    for folder in [*parents, job.source, job.output, job.output / "tokenizer"]:
        try:
            if folder in parents:
                folder.mkdir(parents=True, exist_ok=True)
            if folder.exists() and not folder.is_dir():
                sys.exit(f"{folder} is not a folder. Move this file away first.")
            writable = not folder.exists() or os.access(folder, os.W_OK | os.X_OK)
        except PermissionError:
            writable = False
        except OSError as e:
            sys.exit(f"Cannot use {folder}: {e.strerror}.")
        if not writable:
            sys.exit(f"No permission to write to {folder}. Docker or an earlier run can have created it as another "
                     "user. Change the owner of the work folder on your computer, then run the command again.")


def lock_work_folder(work):
    folder = os.open(work, os.O_RDONLY)
    try:
        fcntl.flock(folder, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(f"Another conversion uses {work}. Wait until it ends, or use another work folder.")
    except OSError as e:
        print(f"Cannot lock {work}: {e.strerror}. Do not start a second conversion with this folder.", flush=True)


def main():
    args = parse_args()
    try:
        text = args.prompts.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        sys.exit(f"{args.prompts} is not a UTF-8 text file.")
    prompts = [line.strip() for line in text.splitlines() if line.strip()]
    if not prompts:
        sys.exit(f"{args.prompts} has no prompts.")
    commit = find_commit(args.repo, args.revision)
    token = os.environ.pop("HF_TOKEN", None)
    job = Job(args, commit, prompts)
    print(f"{args.repo} at commit {commit}", flush=True)

    check_output(job)
    lock_work_folder(args.work)
    steps = [args.step] if args.step else STEPS
    for step in steps:
        missing = [s for s in STEPS[:STEPS.index(step)] if not job.is_finished(s)]
        if missing:
            sys.exit(f"The step '{step}' needs the step '{missing[0]}' for commit {commit} first.")
        if job.is_finished(step):
            print(f"Step {step}: already finished.", flush=True)
            continue
        if step == "convert":
            warning = memory_warning(parameter_count(job.source), memory_limit())
            if warning:
                print(warning, flush=True)
        print(f"Step {step}: started.", flush=True)
        run_step(step, job, token)
        print(f"Step {step}: finished.", flush=True)
    if "setup" in steps:
        print(f"The model folder is {job.output}. Copy it into the models directory of rkllama.")


if __name__ == "__main__":
    main()
