import hashlib
import json
import math
import os
import re
import logging
import requests
from pathlib import Path
import rkllama.config
from rkllama.api.errors import ApiError
import time
import configparser

logger = logging.getLogger("rkllama.model_utils")

def get_huggingface_model_info(model_path):
    """Return the Hugging Face API metadata of a model repository. Returns None if model_path has no
    "/" or on any failure. A failure is logged only in debug mode.

    Some values can be guesses from the repository id, the tags and the description:
    cardData.params, quantization, architecture, languages (["en"] if nothing matches) and some tags.

    Args:
        model_path: The repository id, for example "Qwen/Qwen2.5-3B-Instruct", not a local path"""
    try:
        if not model_path or '/' not in model_path:
            return None
        
        debug_mode = rkllama.config.is_debug_mode()
        
        url = f"https://huggingface.co/api/models/{model_path}"
        response = requests.get(url, timeout=5)
        
        if response.status_code == 200:
            data = response.json()
            
            if 'tags' not in data:
                data['tags'] = []
            
            if 'cardData' not in data:
                data['cardData'] = {}
            
            if 'params' not in data['cardData']:
                param_pattern = re.search(r'(\d+\.?\d*)([bB])', model_path + ' ' + (data.get('description') or ''))
                if param_pattern:
                    size_value = float(param_pattern.group(1))
                    size_unit = param_pattern.group(2).lower()
                    if size_unit == 'b':
                        data['cardData']['params'] = int(size_value * 1_000_000_000)
            
            description = data.get('description', '')
            if description:
                quant_pattern = re.search(r'([qQ]\d+_\d+|int4|int8|fp16|4bit|8bit)', description)
                if quant_pattern:
                    data['quantization'] = quant_pattern.group(1)
                
                architectures = {
                    'llama': 'llama',
                    'mistral': 'mistral',
                    'qwen': 'qwen',
                    'deepseek': 'deepseek',
                    'phi': 'phi',
                    'gemma': 'gemma',
                    'baichuan': 'baichuan',
                    'yi': 'yi'
                }
                
                for arch_name, arch_value in architectures.items():
                    if arch_name.lower() in description.lower():
                        data['architecture'] = arch_value
                        if arch_name.lower() not in data['tags']:
                            data['tags'].append(arch_name.lower())
            
            languages = []
            language_patterns = {
                'english': 'en',
                'chinese': 'zh',
                'multilingual': None,
                'french': 'fr',
                'german': 'de',
                'spanish': 'es',
                'japanese': 'ja'
            }
            
            for lang_name, lang_code in language_patterns.items():
                if lang_name.lower() in description.lower() or lang_name.lower() in ' '.join(data['tags']).lower():
                    if lang_name == 'multilingual':
                        languages.extend(['en', 'zh', 'fr', 'de', 'es', 'ja'])
                    elif lang_code and lang_code not in languages:
                        languages.append(lang_code)
            
            if languages:
                data['languages'] = list(set(languages))
            elif 'en' not in data.get('languages', []):
                data['languages'] = ['en']
            
            rk_patterns = ['rk3588', 'rk3576', 'rkllm', 'rockchip']
            for pattern in rk_patterns:
                if pattern in model_path.lower() or pattern in ' '.join(data['tags']).lower() or pattern in description.lower():
                    if 'rockchip' not in data['tags']:
                        data['tags'].append('rockchip')
                    if pattern not in data['tags'] and pattern != 'rockchip':
                        data['tags'].append(pattern)
            
            if 'sibling_models' in data:
                for sibling in data.get('sibling_models', []):
                    if sibling.get('rfilename', '').endswith('.rkllm'):
                        data['has_rkllm'] = True
                        break
            
            if 'license' in data and data['license']:
                license_mapping = {
                    'apache-2.0': 'Apache 2.0',
                    'mit': 'MIT',
                    'cc-by-4.0': 'Creative Commons Attribution 4.0',
                    'cc-by-sa-4.0': 'Creative Commons Attribution-ShareAlike 4.0',
                    'cc-by-nc-4.0': 'Creative Commons Attribution-NonCommercial 4.0',
                    'cc-by-nc-sa-4.0': 'Creative Commons Attribution-NonCommercial-ShareAlike 4.0'
                }
                
                license_id = data['license'].lower()
                data['license_name'] = license_mapping.get(license_id, data['license'])
                data['license_url'] = f"https://huggingface.co/{model_path}/blob/main/LICENSE"
            
            if debug_mode:
                logger.debug(f"Enhanced model info from HF API: {model_path}")
            
            return data
        else:
            if debug_mode:
                logger.debug(f"Failed to get HF data: {response.status_code}")
            return None
    except Exception as e:
        debug_mode = rkllama.config.is_debug_mode()
        if debug_mode:
            logger.exception(f"Error fetching HF model info: {str(e)}")
        return None


def leaves_model_dir(from_value):
    """Whether a FROM= value is an absolute path or has a ".." part. Reads only the text, so a symbolic
    link in the model folder can lead to a file outside."""
    return os.path.isabs(from_value) or ".." in from_value.split("/")


def rkllm_file(model_dir, from_value):
    """The path of the .rkllm file that a FROM= value names in the model folder or a subfolder. None if
    there is no such file."""
    path = os.path.join(model_dir, from_value)
    if leaves_model_dir(from_value) or not path.endswith(".rkllm") or not os.path.isfile(path):
        return None
    return path


def find_model_file(model_name):
    """The path of the .rkllm or .gguf file that load_model loads, or None if there is none.

    If FROM= names no .rkllm file of the model folder, or if the Modelfile or config.ini cannot be read,
    the model cannot load. It then gets the first file by name in the model folder, because /api/tags
    lists it."""
    models_dir = rkllama.config.get_path("models")
    model_dir = os.path.join(models_dir, model_name)
    is_rkllm = is_rkllm_model(model_name)
    if not is_rkllm and not is_gguf_model(model_name):
        return None

    try:
        if not is_rkllm:
            return get_gguf_model_path(model_name)
        if os.path.isfile(os.path.join(model_dir, "Modelfile")):
            path = rkllm_file(model_dir, get_property_modelfile(model_name, "FROM", models_dir) or "")
            if path:
                return path
    except (OSError, ValueError, configparser.Error) as e:
        logger.warning(f"Cannot read the Modelfile or config.ini of model {model_name}: {e}")

    for file in sorted(os.listdir(model_dir)):
        path = os.path.join(model_dir, file)
        if file.endswith(".rkllm" if is_rkllm else ".gguf") and "mmproj" not in file.lower() and os.path.isfile(path):
            return path
    return None


def extract_model_details(model_name):
    """Guess parameter_size and quantization_level from the name of a model file. A value that the name
    does not give is "", and so are both values for None.

    quantization_level is an RKLLM type (w8a8), translated to a GGUF-style name (Q8_0). The type in
    the name of a .gguf file (Q4_K_M) is not recognized."""
    details = {
        "parameter_size": "",
        "quantization_level": ""
    }
    
    if isinstance(model_name, str):
        basename = os.path.basename(model_name).replace('.rkllm', '')
    else:
        basename = str(model_name)
    
    param_size_match = re.search(r'(\d+(?:\.\d+)?)[bB](?![A-Za-z0-9])', basename)
    if param_size_match:
        size = param_size_match.group(1)
        if '.' in size:
            details["parameter_size"] = f"{size}B"
        else:
            details["parameter_size"] = f"{size}B"
    
    quant_patterns = [
        ('w4a16', r'w4a16(?!_g)'),
        ('w4a16_g32', r'w4a16_g32'),
        ('w4a16_g64', r'w4a16_g64'),
        ('w4a16_g128', r'w4a16_g128'),
        ('w8a8', r'w8a8(?!_g)'),
        ('w8a8_g128', r'w8a8_g128'),
        ('w8a8_g256', r'w8a8_g256'),
        ('w8a8_g512', r'w8a8_g512')
    ]
    
    quant_mapping = {
        'w4a16': 'Q4_0',
        'w4a16_g32': 'Q4_K_M',
        'w4a16_g64': 'Q4_K_M',
        'w4a16_g128': 'Q4_K_M',
        'w8a8': 'Q8_0',
        'w8a8_g128': 'Q8_0',
        'w8a8_g256': 'Q8_0',
        'w8a8_g512': 'Q8_0'
    }
    
    for quant_type, pattern in quant_patterns:
        if re.search(pattern, basename, re.IGNORECASE):
            details["quantization_level"] = quant_mapping.get(quant_type, quant_type)
            break
            
    return details


import os
import re
from typing import Union

MODEL_SPECS = {
    "qwen2":    (4096, [r'(?i)qwen']),
    "mistral":  (4096,  [r'(?i)mistral']),
    "llama3":   (4096,  [r'(?i)llama[-_]?3']),
    "llama2":   (4096,  [r'(?i)llama[-_]?2']),
    "gemma":    (4096,  [r'(?i)gemma']),
    "phi":      (2048,  [r'(?i)phi']),
    "llama":    (4096,  [])
}

def detect_family(text: str) -> str:
    return next((name for name, (_, patterns) in MODEL_SPECS.items()
                 for p in patterns if re.search(p, text)), "llama")


# The value is quoted or plain. In a quoted value, the first alternative ends on the same line and can
# have unescaped quotes inside, the second can span lines
_MODELFILE_LINE = re.compile(r"""
    ^[^\S\n]*(?:export[^\S\n]+)?([^\s=\#]+)[^\S\n]*=[^\S\n]*
    (?:(["'])((?:\\[^\n]|[^\\\n])*?|(?:\\.|(?!\2)[^\\])*)\2[^\S\n]*(?:\#[^\n]*)?
    |((?:[^\s"'][^\n]*)?))$""", re.M | re.S | re.X)


def read_modelfile(text: str) -> dict:
    r"""The values of the KEY=value lines of a Modelfile, stripped. The last line of a key wins. A line
    that does not parse is skipped. An unclosed quote takes the following lines up to the
    next such quote if that quote ends its line. If not, only its own line is skipped.

    A value in quotes can span lines. Its only escapes are the backslash and the quote itself, so \n
    stays as written. An unescaped quote inside is kept if the value is on one line. A comment after a
    plain value needs a space before the #. Without a value there is no comment: "K= # a" gives "# a"."""
    values = {}
    for key, quote, quoted, plain in _MODELFILE_LINE.findall(text):
        if quote:
            value = re.sub(r"\\([\\" + quote + "])", r"\1", quoted)
        else:
            value = re.split(r"\s#", plain, maxsplit=1)[0]
        values[key] = value.strip()
    return values


def unparsed_modelfile_lines(text: str) -> list:
    """The numbers of the lines that read_modelfile skips, without empty lines and comments."""
    rest = _MODELFILE_LINE.sub(lambda match: "\n" * match.group().count("\n"), text)
    return [number for number, line in enumerate(rest.split("\n"), 1)
            if line.strip() and not line.lstrip().startswith("#")]


def get_property_modelfile(model_name: str, property: str, models_path: str = "models"):
    """The value of `property` in the Modelfile (read_modelfile). None if there is no such line or no
    Modelfile. Raises if the Modelfile exists but cannot be read."""
    modelfile = os.path.join(models_path, model_name, "Modelfile")

    try:
        with open(modelfile, 'r') as file:
            return read_modelfile(file.read()).get(property)
    except FileNotFoundError:
        logger.error(f"Error: File '{modelfile}' not found.")
        return None

def prompt_too_long_message(n_prompt_tokens: int, max_context: int) -> str:
    return (
        f"The prompt has {n_prompt_tokens} tokens, more than the model's context length of {max_context} tokens. "
        "Shorten the prompt (chat history, system prompt, tool definitions) or use a model converted with a larger context."
    )


def context_length_from_options(options) -> int:
    """The context length of an .rkllm model that loads with these options: num_ctx, or default_num_ctx
    of the configuration."""
    return int(float((options or {}).get("num_ctx", rkllama.config.get("model", "default_num_ctx"))))


# The options with a number that rkllama reads, with the type names of Ollama (api/types.go, Options).
# Ollama does not have max_new_tokens and the mirostat options
NUMBER_OPTIONS = {
    "num_ctx": "integer",
    "num_predict": "integer",
    "max_new_tokens": "integer",
    "top_k": "integer",
    "mirostat": "integer",
    "temperature": "float32",
    "top_p": "float32",
    "repeat_penalty": "float32",
    "frequency_penalty": "float32",
    "presence_penalty": "float32",
    "mirostat_tau": "float32",
    "mirostat_eta": "float32",
}


def check_number_options(options: dict, status: int) -> dict:
    """The options of a request, with a float of an integer option cut to an integer (Ollama
    api/types.go, Options.FromMap). Null counts as not sent. An option that is not in NUMBER_OPTIONS is
    not checked.

    Raises ApiError with ``status`` for a value that is not a number, also for a number as text, and
    with 400 for a number that is too large for a float64: Ollama cannot decode that JSON."""
    checked = dict(options)
    for option, value in options.items():
        name = option.lower().strip()
        if value is None or name not in NUMBER_OPTIONS:
            continue
        kind = NUMBER_OPTIONS[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ApiError(status, f'option "{name}" must be of type {kind}', type="invalid_request_error", param=name)
        try:
            finite = math.isfinite(value)
        except OverflowError:
            finite = False
        if not finite:
            raise ApiError(400, f'option "{name}" must be a finite number', type="invalid_request_error", param=name)
        if kind == "integer":
            checked[option] = int(value)
    return checked


def modelfile_value_error(model_name, key, value, expected):
    """Logs the error and returns it, and the caller raises it."""
    message = f"Modelfile of model '{model_name}': {key} must be {expected}, not {json.dumps(value, ensure_ascii=False)}"
    logger.error(message)
    return ApiError(500, message)


def _modelfile_lines(model_name, models_path):
    """The lines of the Modelfile with a value, as {key in lower case: (key, value)}. {} if there is no
    Modelfile."""
    modelfile = os.path.join(models_path, model_name, "Modelfile")
    if not os.path.isfile(modelfile):
        return {}
    with open(modelfile, 'r') as file:
        return {key.lower(): (key, value) for key, value in read_modelfile(file.read()).items() if value}


def _modelfile_number(model_name, key, value):
    """The value of a NUMBER_OPTIONS line of the Modelfile. The text of an integer option is cut to an
    integer. Raises modelfile_value_error if it is not a finite number."""
    try:
        number = float(value)
    except ValueError:
        number = math.nan
    if not math.isfinite(number):
        raise modelfile_value_error(model_name, key, value, "a number")
    return str(int(number)) if NUMBER_OPTIONS[key.lower()] == "integer" else value


def get_model_full_options(model_name: str, models_path: str = "models", request_options: dict = None) -> dict:
    """The configured defaults, overridden by the Modelfile and then by the request. An empty value
    overrides nothing.

    The keys are lower case. The values from the Modelfile and the request are strings.
    check_number_options checks the options of a request. A wrong number in the Modelfile raises
    ApiError 500, but not if the request has a value for this option. Each
    Modelfile key with a value becomes an option, also FROM. num_predict becomes max_new_tokens,
    the name in the RKLLM runtime. A NUM_PREDICT line wins over a MAX_NEW_TOKENS line at each place,
    because it is the name of Ollama (docs/modelfile.mdx)."""
    default_options = {
        "temperature": rkllama.config.get("model", "default_temperature"),
        "num_ctx": rkllama.config.get("model", "default_num_ctx"),
        "max_new_tokens": rkllama.config.get("model", "default_max_new_tokens"),
        "top_k": rkllama.config.get("model", "default_top_k"),
        "top_p": rkllama.config.get("model", "default_top_p"),
        "repeat_penalty": rkllama.config.get("model", "default_repeat_penalty"),
        "frequency_penalty": rkllama.config.get("model", "default_frequency_penalty"),
        "presence_penalty": rkllama.config.get("model", "default_presence_penalty"),
        "mirostat": rkllama.config.get("model", "default_mirostat"),
        "mirostat_tau": rkllama.config.get("model", "default_mirostat_tau"),
        "mirostat_eta": rkllama.config.get("model", "default_mirostat_eta")
    }

    request = {}
    if request_options and isinstance(request_options, dict):
        for option, value in request_options.items():
            if value is not None and str(value).strip() != "":
                
                if option.lower().strip() == "num_predict":
                    option = "max_new_tokens"
                
                request[option.lower().strip()] = str(value).strip()

    lines = _modelfile_lines(model_name, models_path)
    if "num_predict" in lines:
        lines["max_new_tokens"] = lines.pop("num_predict")
    for option, (key, value) in lines.items():
        if option not in request:
            default_options[option] = _modelfile_number(model_name, key, value) if option in NUMBER_OPTIONS else value

    default_options.update(request)
    return default_options
            
    
def modelfile_context_length(model_name: str, models_path: str = "models") -> int:
    """The context length of an .rkllm model if the request that loads it has no num_ctx. Raises
    ApiError 500 for a wrong NUM_CTX line. The other lines are not checked."""
    lines = _modelfile_lines(model_name, models_path)
    return context_length_from_options({"num_ctx": _modelfile_number(model_name, *lines["num_ctx"])}
                                       if "num_ctx" in lines else None)


def get_model_size(model_name) -> int:
    """The size of all .rkllm, .rknn and .gguf files of the model in bytes, also in subfolders. 0 if
    there is no such file or no model folder. The .onnx files of an RKNN model do not count."""
    models_dir = rkllama.config.get_path("models")
    model_path = os.path.join(models_dir, model_name)
    
    size = 0
    if os.path.isdir(model_path):
        for root, dirs, files in os.walk(model_path):
            for file in files:
                file_path = os.path.join(root, file)
                if file_path.endswith(".rkllm") or file_path.endswith(".rknn") or file_path.endswith(".gguf"):
                    size = size + os.path.getsize(file_path)

    return size


def model_digest(model_name) -> str:
    """An identifier of the model as 64 hexadecimal characters, no checksum of its contents: the SHA-256
    of the path in the model folder, the size and the modification time of each .rkllm, .rknn, .onnx and
    .gguf file, also in subfolders, and of the text of the Modelfile.

    A model file that is gone and a Modelfile that cannot be read do not count. Without any file the result still has 64
    characters, because the client reads the first 12 without a check (Ollama cmd/cmd.go, ListHandler and
    ListRunningHandler)."""
    model_dir = os.path.join(rkllama.config.get_path("models"), model_name)
    paths = [os.path.join(root, file) for root, dirs, files in os.walk(model_dir) for file in files
             if file.endswith((".rkllm", ".rknn", ".onnx", ".gguf"))]

    digest = hashlib.sha256()
    for path in sorted(paths):
        try:
            status = os.stat(path)
        except OSError:
            continue
        digest.update(os.fsencode(f"{os.path.relpath(path, model_dir)}\0{status.st_size}\0{status.st_mtime_ns}\0"))
    try:
        digest.update(read_data_from_file(os.path.join(model_dir, "Modelfile")))
    except OSError:
        pass
    return digest.hexdigest()


def get_rknn_onnx_files_from_model(model_dir) -> int:
    """The list of the paths of all .rknn and .onnx files in the folder and its subfolders."""
    models_path = []
    if os.path.isdir(model_dir):
        for root, dirs, files in os.walk(model_dir):
            for file in files:
                file_path = os.path.join(root, file)
                if file_path.endswith(".onnx") or file_path.endswith(".rknn"):
                    models_path.append(file_path)

    return models_path



def is_rkllm_model(model_name) -> int:
    """True if the model folder or a subfolder has an .rkllm file. False does not mean an RKNN model,
    because a .gguf model and a missing folder also give False."""
    models_dir = rkllama.config.get_path("models")
    model_path = os.path.join(models_dir, model_name)
    
    if os.path.isdir(model_path):
        for root, dirs, files in os.walk(model_path):
            for file in files:
                file_path = os.path.join(root, file)
                if file_path.endswith(".rkllm"):
                    return True

    return False

def is_gguf_model(model_name) -> int:
    """True if the model folder or a subfolder has a .gguf file and none of them has an .rkllm file. False
    also for a missing folder."""
    models_dir = rkllama.config.get_path("models")
    model_path = os.path.join(models_dir, model_name)
    
    if os.path.isdir(model_path) and not is_rkllm_model(model_name):
        for root, dirs, files in os.walk(model_path):
            for file in files:
                file_path = os.path.join(root, file)
                if file_path.endswith(".gguf"):
                    return True

    return False


# The arguments of llama-server for a .gguf file that is not the model
GGUF_FILE_ARGS = ("--mmproj", "--model-draft", "--spec-draft-model")


def get_gguf_model_path(model_name) -> str:
    """The path of the .gguf file to load as the model: the first one by name, in the model folder before
    its subfolders. None if there is no such file. Raises if config.ini cannot be parsed.

    It skips a file with "mmproj" in its name, and the files that the GGUF_FILE_ARGS entries in
    config.ini name. Without these entries, the result can be the draft model, or a projector without
    "mmproj" in its name."""
    models_dir = rkllama.config.get_path("models")
    model_path = os.path.join(models_dir, model_name)
    
    if os.path.isdir(model_path):

        config_file = os.path.join(model_path, "config.ini")
        configuration = configparser.ConfigParser(interpolation=None)
        configuration.read(config_file)

        args = configuration["ARGS"] if "ARGS" in configuration else {}
        # realpath, because an entry can name the file through another path, for example if the models
        # folder is a symbolic link
        other_files = {os.path.realpath(os.path.join(model_path, args[key]))
                       for arg in GGUF_FILE_ARGS for key in (arg, arg[2:]) if key in args}

        for root, dirs, files in os.walk(model_path):
            dirs.sort()
            for file in sorted(files):
                file_path = os.path.join(root, file)
                if file.endswith(".gguf") and "mmproj" not in file.lower() and os.path.isfile(file_path) and os.path.realpath(file_path) not in other_files:
                    return file_path

    return None


def read_data_from_file(path: str) -> bytes:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"File not found: {path}")
    
    with open(path, "rb") as f:
        return f.read()



def get_encoder_model_path(model_name: str) -> Union[str, None]:
    """The path of the first .rknn file by name in the model folder, not in a subfolder, or None."""
    models_dir = rkllama.config.get_path("models")
    model_path = os.path.join(models_dir, model_name)
    
    encoder_filename = None
    if os.path.isdir(model_path):
        for file in sorted(os.listdir(model_path)):
            if file.endswith(".rknn"):
                size = os.path.getsize(os.path.join(model_path, file))
                encoder_filename = file
                break
    
    if encoder_filename:
        return os.path.join(model_path, encoder_filename)
    else:
        return None



def wait_for_service(
    process,
    output,
    url,
    timeout=5,
    interval=2,
    max_wait=120,
    expected_status=200
):
    """Wait until llama-server answers `url` with expected_status. Returns two values:
    - True, None: it answers.
    - False, True: it exited because its NPU domains have too little memory.
    - False, False: it exited for another reason, or it did not answer in max_wait seconds and is now
      killed.

    Args:
        process (Popen): Its stdout must also get stderr, because the memory error goes to stderr
        output (LlamaServerOutput): The started thread that reads the stdout of the process
        timeout: Seconds for one request, not for the whole wait"""
    for name, value in {
        "timeout": timeout,
        "interval": interval,
        "max_wait": max_wait,
    }.items():
        if not isinstance(value, (int, float)) or value <= 0:
            raise ValueError(f"{name} must be a positive number")

    start_time = time.time()

    while True:
        try:
            
            if process.poll() is not None:

                output.join(timeout=5)

                if output.has_memory_error:
                	logger.error(f"Detected memory exception in llama-server process")
                	return False, True
                else:
                    logger.error(f"Unexpected exception in llama-server process: {''.join(output.last_lines)}")
                    return False, False  

            response = requests.get(url, timeout=timeout)
            if response.status_code == expected_status:
                return True, None
            
        except requests.RequestException:
            pass

        if time.time() - start_time >= max_wait:
            process.kill()
            output.join(timeout=5)
            logger.error(f"Timeout waiting for llama-server process to start: {''.join(output.last_lines)}")
            process.wait(timeout=5)

            return False, False

        time.sleep(interval)
