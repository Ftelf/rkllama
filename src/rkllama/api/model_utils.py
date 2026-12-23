import os
import re
import logging
import requests
from pathlib import Path
import rkllama.config
import time
import configparser

logger = logging.getLogger("rkllama.model_utils")

QUANT_MAPPING = {
    'w4a16': 'Q4_0',
    'w4a16_g32': 'Q4_K_M',
    'w4a16_g64': 'Q4_K_M',
    'w4a16_g128': 'Q4_K_M',
    'w8a8': 'Q8_0',
    'w8a8_g128': 'Q8_K_M',
    'w8a8_g256': 'Q8_K_M',
    'w8a8_g512': 'Q8_K_M',
}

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


def find_rkllm_model_name(model_dir):
    """Return the name of an .rkllm file in the folder, or None. If there is more than one, the order
    of os.listdir decides, not FROM= in the Modelfile."""
    for file in os.listdir(model_dir):
        if file.endswith(".rkllm") and os.path.isfile(os.path.join(model_dir, file)):
            return file
    return None


def extract_model_details(model_name):
    """Guess parameter_size and quantization_level from the name of a model file. A value that the name
    does not give is "Unknown", and so are both values for None (find_rkllm_model_name found no file).

    quantization_level is an RKLLM type (w8a8), translated to a GGUF-style name (Q8_0). The type in
    the name of a .gguf file (Q4_K_M) is not recognized."""
    details = {
        "parameter_size": "Unknown",
        "quantization_level": "Unknown"
    }
    
    if isinstance(model_name, str):
        basename = os.path.basename(model_name).replace('.rkllm', '')
    else:
        basename = str(model_name)
    
    param_size_match = re.search(r'(\d+\.?\d*)(b|B)', basename)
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
        'w8a8_g128': 'Q8_K_M',
        'w8a8_g256': 'Q8_K_M',
        'w8a8_g512': 'Q8_K_M'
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


def get_property_modelfile(model_name: str, property: str, models_path: str = "models"):
    """    Get a specific property from the Modelfile of a model."""
    modelfile = os.path.join(models_path, model_name, "Modelfile")

    modelfile_dict = {}

    try:
        with open(modelfile, 'r') as file:
            for line in file:
                line = line.strip()
                if '=' in line:
                    key, value = line.split('=', 1)
                    modelfile_dict[key] = value
    except FileNotFoundError:
        logger.error(f"Error: File '{modelfile}' not found.")

    return modelfile_dict.get(property, None)

def prompt_too_long_message(n_prompt_tokens: int, max_context: int) -> str:
    return (
        f"The prompt has {n_prompt_tokens} tokens, more than the model's context length of {max_context} tokens. "
        "Shorten the prompt (chat history, system prompt, tool definitions) or use a model converted with a larger context."
    )


def context_length_from_options(options) -> int:
    """The context length (num_ctx) an RKLLM model is loaded with for these options:
    the options' num_ctx, else the configured default. Same value RKLLM passes to
    rkllm_init as max_context_len."""
    return int(float((options or {}).get("num_ctx", rkllama.config.get("model", "default_num_ctx"))))


def get_model_full_options(model_name: str, models_path: str = "models", request_options: dict = None) -> dict:
    """
    Get model options from Modelfile or return default options if not found.
    
    Args:
        model_name: The name of the model directory
        models_path: The base path where models are stored
        request_options: The options provided in the request (optional)
    
    Returns:
        A dictionary of model options
    """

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

    modelfile = os.path.join(models_path, model_name, "Modelfile")
    
    if os.path.exists(modelfile) and os.path.isfile(modelfile):
       with open(modelfile, 'r') as file:
            for line in file:
                line = line.strip()
                if '=' in line:
                    key, value = line.split('=', 1)
                    if value is not None and str(value).strip() != "":
                        default_options[key.lower().strip()] = str(value).strip()
    
    if request_options and isinstance(request_options, dict):
        for option, value in request_options.items():
            if value is not None and str(value).strip() != "":
                
                if option.lower().strip() == "num_predict":
                    option = "max_new_tokens"
                
                default_options[option.lower().strip()] = str(value).strip()



    return default_options
            
    
def modelfile_context_length(model_name: str, models_path: str = "models") -> int:
    """Context length a model loads with when the request sets no num_ctx:
    the Modelfile's NUM_CTX, else the configured default."""
    return context_length_from_options(get_model_full_options(model_name, models_path))


def get_model_size(model_name) -> int:
    """
    Get the size of a model
    Args:
        model_name: The name of the model directory
    Returns:
        The size of the model in bytes or None if not found
    """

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


def get_rknn_onnx_files_from_model(model_dir) -> int:
    """
    Get the RKNN and ONNX files path
    Args:
        model_dir: The path of the model directory
    Returns:
        The list of files
    """

    models_path = []
    if os.path.isdir(model_dir):
        for root, dirs, files in os.walk(model_dir):
            for file in files:
                file_path = os.path.join(root, file)
                if file_path.endswith(".onnx") or file_path.endswith(".rknn"):
                    models_path.append(file_path)

    return models_path



def is_rkllm_model(model_name) -> int:
    """
    CHeck if the model is RKLLM or RKNN
    Args:
        model_name: The name of the model directory
    Returns:
        True if it is RKLLM. False if RKNN
    """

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
    """
    CHeck if the model is GGUF
    Args:
        model_name: The name of the model directory
    Returns:
        True if it is GGUF. False if not
    """

    models_dir = rkllama.config.get_path("models")
    model_path = os.path.join(models_dir, model_name)
    
    if os.path.isdir(model_path):
        for root, dirs, files in os.walk(model_path):
            for file in files:
                file_path = os.path.join(root, file)
                if file_path.endswith(".gguf"):
                    return True

    return False

def get_gguf_model_path(model_name) -> str:
    """
    Get the model file path of the GGUF
    Args:
        model_name: The name of the model directory
    Returns:
        Model file path for .gguf
    """

    models_dir = rkllama.config.get_path("models")
    model_path = os.path.join(models_dir, model_name)
    
    if os.path.isdir(model_path):

        config_file = os.path.join(model_path, "config.ini")
        configuration = configparser.ConfigParser()
        configuration.read(config_file)

        expected_mmproj_subname = None
        if configuration is not None and "ARGS" in configuration.keys() and any(x in configuration["ARGS"].keys() for x in ["mmproj","--mmproj"]):
            expected_mmproj_subname = configuration["ARGS"]["--mmproj"] if "--mmproj" in configuration["ARGS"].keys() else configuration["ARGS"]["mmproj"]

        expected_mtp_subname = None
        if configuration is not None and "ARGS" in configuration.keys() and any(x in configuration["ARGS"].keys() for x in ["model-draft","--model-draft", "spec-draft-model", "--spec-draft-model"]):
            if any(x in configuration["ARGS"].keys() for x in ["model-draft","--model-draft"]):
                expected_mtp_subname = configuration["ARGS"]["--model-draft"] if "--model-draft" in configuration["ARGS"].keys() else configuration["ARGS"]["model-draft"]
            else:
                expected_mtp_subname = configuration["ARGS"]["--spec-draft-model"] if "--spec-draft-model" in configuration["ARGS"].keys() else configuration["ARGS"]["spec-draft-model"]
            
        for root, dirs, files in os.walk(model_path):
            for file in files:
                file_path = os.path.join(root, file)
                if file_path.lower().endswith(".gguf") and all((x is None) or (x not in file_path) for x in [expected_mmproj_subname, expected_mtp_subname]):
                    return file_path

    return None


def read_data_from_file(path: str) -> bytes:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"File not found: {path}")
    
    with open(path, "rb") as f:
        return f.read()



def get_encoder_model_path(model_name: str) -> Union[str, None]:
    """
    Get the path of the vision encoder model if exists.
    
    Args:
        model_name: The name of the model directory
    
    Returns:
        The path to the vision encoder model or None if not found
    """
    models_dir = rkllama.config.get_path("models")
    model_path = os.path.join(models_dir, model_name)
    
    encoder_filename = None
    if os.path.isdir(model_path):
        for file in os.listdir(model_path):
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
    url,
    timeout=5,
    interval=2,
    max_wait=120,
    expected_status=200
):
    """
    Wait until an HTTP service becomes available.

    Parameters:
        process (dict): Popen process to check status
        url (str): URL to check.
        timeout (float): Requests timeout in seconds.
        interval (float): Seconds to wait between retry attempts.
        max_wait (float): Maximum total wait time before failing.
        expected_status (int): Desired HTTP status code.

    Returns:
        bool: True if service became available, False otherwise.
    """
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

                stdout, _ = process.communicate()

                process.kill()
                process.wait(timeout=5)

                if "RKNPU ERROR: Out of memory in allowed IOMMU domains" in stdout: 
                	logger.error(f"Detected memory exception in llama-server process")
                	return False, True
                else:
                    logger.error(f"Unexpected exception in llama-server process: {stdout}")
                    return False, False  

            response = requests.get(url, timeout=timeout)
            if response.status_code == expected_status:
                return True, None
            
        except requests.RequestException:
            pass

        if time.time() - start_time >= max_wait:
            logger.error(f"Timeout waiting for llama-server process to start....")
            
            process.kill()
            process.wait(timeout=5)

            return False, False

        time.sleep(interval)
