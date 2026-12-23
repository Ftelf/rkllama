# Import libs
import sys, os, subprocess, resource, argparse, shutil, time, requests, json, datetime, logging
import re
from dotenv import load_dotenv
from huggingface_hub import hf_hub_url, HfFileSystem
from flask import Flask, request, jsonify, Response, stream_with_context, send_file
from flask_cors import CORS
from pathlib import Path
from dataclasses import dataclass
from typing import Callable, Optional
import random

# Local file
from rkllama.api.classes import *
from rkllama.api.rkllm import *
import rkllama.api.variables as variables
from rkllama.api.debug_utils import check_response_format
from rkllama.api.format_utils import strtobool, openai_to_ollama_chat_request, openai_to_ollama_generate_request, ollama_to_openai_chat, openai_to_ollama_response, OpenAIToOllamaStreamConverter, openai_answer, handle_ollama_embedding_response, ollama_chat_to_generate, ollama_empty_answer, openai_embeddings_to_ollama
from rkllama.api.model_utils import (
    extract_model_details, 
    get_huggingface_model_info,
    get_property_modelfile, get_model_full_options, modelfile_context_length, find_rkllm_model_name, is_rkllm_model, is_gguf_model, get_gguf_model_path
)
from rkllama.api.worker import WorkerManager
from rkllama.api.errors import ApiError, protocol_of, error_body, OLLAMA, OPENAI

# Import the config module
import rkllama.config

# Check for debug mode using the improved method
DEBUG_MODE = rkllama.config.is_debug_mode()

# Ensure logs directory exists before configuring logging
logs_dir = rkllama.config.get_path("logs")
os.makedirs(logs_dir, exist_ok=True)

# Set up logging with appropriate level based on debug mode
logging_level = logging.DEBUG if DEBUG_MODE else logging.INFO
logging.basicConfig(
    level=logging_level,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(logs_dir, "rkllama_server.log"))
    ]
)
logger = logging.getLogger("rkllama.server")

def print_color(message, color):
    # Function for displaying color messages
    colors = {
        "red": "\033[91m",
        "green": "\033[92m",
        "yellow": "\033[93m",
        "blue": "\033[94m",
        "magenta": "\033[95m",
        "cyan": "\033[96m",
        "reset": "\033[0m"
    }
    print(f"{colors.get(color, colors['reset'])}{message}{colors['reset']}")


# loaded_models = [] # Global variable to store the models loaded into memory
variables.worker_manager_rkllm = WorkerManager()


def _model_dir(model_name):
    """The directory of ``model_name`` inside the models dir. A name that is not a single
    directory name directly inside it (not a string, "", ".", "..", or any "/" left after the
    namespace strip) answers 400 before any filesystem access (issue #122): delete, create,
    pull and load would otherwise act on a path outside the models dir. A NUL byte cannot be
    part of a path; the filesystem call would raise ValueError, a 500 (issue #128). A name longer
    than 255 bytes in the filesystem encoding (the common NAME_MAX), or one that cannot be encoded
    (a lone surrogate), is a 400 as well: the filesystem call would raise OSError or
    UnicodeEncodeError (issue #137). Ollama model names are [namespace/]model[:tag] (docs/specs
    ollama docs/api.md "Model names")."""
    if (not isinstance(model_name, str) or model_name in ("", ".", "..") or "/" in model_name
            or "\0" in model_name):
        raise ApiError(400, "Invalid model name", type="invalid_request_error", param="model")
    try:
        name_bytes = len(os.fsencode(model_name))
    except UnicodeEncodeError as e:
        raise ApiError(400, "Invalid model name", type="invalid_request_error", param="model") from e
    if name_bytes > 255:
        raise ApiError(400, "Invalid model name", type="invalid_request_error", param="model")
    return os.path.join(rkllama.config.get_path("models"), model_name)


def _model_or_name(data):
    """The model of an /api/create or /api/delete body: ``model`` (Ollama's CreateRequest and
    DeleteRequest require it, docs/specs ollama docs/openapi.yaml), falling back to the legacy
    ``name`` these routes read before (issue #121). A missing, null, empty or non-string value
    answers 400 before the namespace strip, which would crash on it."""
    model = data.get('model')
    if model is None:
        model = data.get('name')
    if not isinstance(model, str) or not model:
        raise ApiError(400, "Missing model name", type="invalid_request_error", param="model")
    return model


def _request_model_name(name):
    """The model name of a request with its optional namespace stripped ([namespace/]model).
    Both parts must be single directory names, or the request answers 400 before any
    filesystem access (issue #123): loads, /api/show and the .gguf check, which takes the
    name as sent, would otherwise read outside the models dir. Same check as _model_dir."""
    if not isinstance(name, str):
        raise ApiError(400, "Invalid model name", type="invalid_request_error", param="model")
    namespace, sep, model = name.partition("/")
    if not sep:
        model = namespace
    elif namespace in ("", ".", ".."):
        raise ApiError(400, "Invalid model name", type="invalid_request_error", param="model")
    _model_dir(model)
    return model


def _modelfile_value(modelfile_lines, key):
    """The value of the last ``key=`` line of a Modelfile, or None when there is no such line.
    The last duplicate counts and a value that is empty, only whitespace or an empty pair of
    quotes is empty, as in load_model, which reads the Modelfile with python-dotenv (issue #147)."""
    lines = [line for line in modelfile_lines if line.startswith(key + '=')]
    if not lines:
        return None
    value = lines[-1].split('=', 1)[1].strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
        value = value[1:-1].strip()
    return value


def _modelfile_system(modelfile_content):
    """The SYSTEM="..." value of a Modelfile, which can have more than one line; "" without one."""
    system_match = re.search(r'SYSTEM="(.*?)"', modelfile_content, re.DOTALL)
    return system_match.group(1).strip() if system_match else ""


def _default_system(model_name):
    """The system prompt of a request that has none: the SYSTEM value of the Modelfile."""
    modelfile_path = os.path.join(_model_dir(model_name), "Modelfile")
    if not os.path.isfile(modelfile_path):
        return ""
    with open(modelfile_path, "r") as f:
        return _modelfile_system(f.read())


def _join_system(contents):
    """One system prompt from several, because a chat template can refuse a system message that is
    not the first message (Qwen3.5 does). Empty prompts do not count, but if all are empty, the last one is
    returned. A single prompt keeps its form, for example a list of text parts."""
    def texts(content):
        if isinstance(content, list):
            return [part["text"] for part in content if isinstance(part, dict) and part.get("text")]
        return [content] if content else []

    filled = [content for content in contents if texts(content)]
    if len(filled) < 2:
        return filled[0] if filled else contents[-1]
    dropped = [part for content in filled if isinstance(content, list) for part in content
               if not (isinstance(part, dict) and "text" in part)]
    if dropped:
        logger.warning(f"Dropped {len(dropped)} parts without text from the system messages of a chat")
    return "\n\n".join(str(text) for content in filled for text in texts(content))


def create_modelfile(huggingface_path, From, system="", model_name=None):
    struct_modelfile = f"""
FROM="{From}"

HUGGINGFACE_PATH="{huggingface_path}"

SYSTEM="{system}"

TEMPERATURE={rkllama.config.get("model", "default_temperature")}

ENABLE_THINKING={rkllama.config.get("model", "default_enable_thinking")}

NUM_CTX={rkllama.config.get("model", "default_num_ctx")}

MAX_NEW_TOKENS={rkllama.config.get("model", "default_max_new_tokens")}

TOP_K={rkllama.config.get("model", "default_top_k")}

TOP_P={rkllama.config.get("model", "default_top_p")}

REPEAT_PENALTY={rkllama.config.get("model", "default_repeat_penalty")}

FREQUENCY_PENALTY={rkllama.config.get("model", "default_frequency_penalty")}

PRESENCE_PENALTY={rkllama.config.get("model", "default_presence_penalty")}

MIROSTAT={rkllama.config.get("model", "default_mirostat")}

MIROSTAT_TAU={rkllama.config.get("model", "default_mirostat_tau")}

MIROSTAT_ETA={rkllama.config.get("model", "default_mirostat_eta")}


"""

    # Use config for models path
    path = os.path.join(rkllama.config.get_path("models"), model_name)

    # Create the directory if it doesn't exist
    if not os.path.exists(path):
        os.makedirs(path)

    # Create the Modelfile and write the content
    with open(os.path.join(path, "Modelfile"), "w") as f:
        f.write(struct_modelfile)


def load_model(model_name, huggingface_path=None, system="", From=None, request_options=None, loaded_by=None):

    # Auto-detect caller from request headers if not explicitly provided
    if loaded_by is None:
        try:
            from flask import request as flask_request
            loaded_by = flask_request.headers.get("X-Loaded-By") or flask_request.headers.get("User-Agent", "unknown")
        except RuntimeError:
            loaded_by = "internal"

    # Use config for models path
    model_dir = os.path.join(rkllama.config.get_path("models"), model_name)
    
    if not os.path.exists(model_dir):
        return None, f"Model directory '{model_name}' not found."
    
    # Check if model is RKLLM to download tokenizer (if not locally exists already)
    model_path = None
    if is_rkllm_model(model_name):
        if not os.path.exists(os.path.join(model_dir, "Modelfile")) and (huggingface_path is None and From is None):
            return None, f"Modelfile not found in '{model_name}' directory."
        elif huggingface_path is not None and From is not None:
            create_modelfile(huggingface_path=huggingface_path, From=From, system=system, model_name=model_name)
            time.sleep(0.1)
        
        # Load modelfile
        load_dotenv(os.path.join(model_dir, "Modelfile"), override=True)
        
        from_value = os.getenv("FROM")
        huggingface_path = os.getenv("HUGGINGFACE_PATH")
        
        # View config Vars
        print_color(f"FROM: {from_value}\nHuggingFace Path: {huggingface_path}", "green")
        
        if not from_value or not huggingface_path:
            return None, "FROM or HUGGINGFACE_PATH not defined in Modelfile."

        # Construct the rkllm model path
        model_path = os.path.join(model_dir, from_value)

    elif is_gguf_model(model_name):
        # Construct the GGUF  model path
        model_path = get_gguf_model_path(model_name)

    # Get model parameters if not provided
    if not request_options:
        request_options = get_model_full_options(model_name, rkllama.config.get_path("models"), request_options)

    # Model loaded into memory
    model_loaded = variables.worker_manager_rkllm.add_worker(model_name, model_path, model_dir, options=request_options, loaded_by=loaded_by)

    if not model_loaded:
        return None, f"Unexpected Error loading the model {model_name} into memory. Check the file .rkllm is not corrupted, properties in Modelfile (like Context Length allowed by the model) and resources available in the server"
    else:
        return None, None

# WorkerManager.load_and_begin_request (busy marking per request) loads a model that is not loaded through this
variables.worker_manager_rkllm.set_model_loader(lambda model_name, options: load_model(model_name, request_options=options)[1])

def unload_model(model_name):
    # Relese the model from memory, after its running requests finish (or when they exceed
    # max_seconds_waiting_worker_response: then they are aborted). Callers must not hold a
    # busy mark of their own on this model.
    variables.worker_manager_rkllm.unload_when_idle(model_name, reason="api")


app = Flask(__name__)
# Enable CORS for all routes
CORS(app)


def handle_api_error(e):
    """The answer to an ApiError a handler raised (issue #69): its status, its headers, and
    the error body in the shape of the request's protocol (Ollama for /api/*, OpenAI for /v1/*)."""
    response = jsonify(error_body(protocol_of(request.path), e))
    for name, value in (e.headers or {}).items():
        response.headers[name] = value
    return response, e.status


app.register_error_handler(ApiError, handle_api_error)

# Original RKLLAMA Routes:
# GET    /models
# POST   /load_model
# POST   /unload_model
# POST   /pull
# DELETE /rm

# Route to view models
@app.route('/models', methods=['GET'])
def list_models():
    # Return the list of available models using config path
    models_dir = rkllama.config.get_path("models")
    
    if not os.path.exists(models_dir):
        return jsonify({"error": f"The models directory {models_dir} is not found."}), 500

    direct_models = [f for f in os.listdir(models_dir) if f.endswith(".rkllm") or f.endswith(".gguf")]

    for model in direct_models:
        model_name = os.path.splitext(model)[0]
        model_dir = os.path.join(models_dir, model_name)
        
        os.makedirs(model_dir, exist_ok=True)
        
        shutil.move(os.path.join(models_dir, model), os.path.join(model_dir, model))
    
    model_dirs = []
    for subdir in os.listdir(models_dir):
        subdir_path = os.path.join(models_dir, subdir)
        if os.path.isdir(subdir_path):
            for file in os.listdir(subdir_path):
                if file.endswith(".rkllm") or file.endswith(".gguf"):
                    model_dirs.append(subdir)
                    break

    return jsonify({"models": model_dirs}), 200

# Delete a model
@app.route('/rm', methods=['DELETE'])
def rm_model():
    data = request.get_json(force=True)
    if "model" not in data:
        return jsonify({"error": "Please specify a model."}), 400

    model_name = data['model']

    model_path = _model_dir(model_name)
    if not os.path.exists(model_path):
        return jsonify({"error": f"Model directory for '{model_name}' not found"}), 404

    # Check if model is currently loaded
    if variables.worker_manager_rkllm.exists_model_loaded(model_name):   
        if DEBUG_MODE:
            logger.debug(f"Unloading model '{model_name}' before deletion")
        unload_model(model_name)
    
    try:
        if DEBUG_MODE:
            logger.debug(f"Deleting model directory: {model_path}")
        shutil.rmtree(model_path)
        
        return jsonify({"message": f"The model has been successfully deleted!"}), 200
    except Exception as e:
        logger.error(f"Failed to delete model '{model_name}': {str(e)}")
        return jsonify({"error": f"Failed to delete model: {str(e)}"}), 500

    # os.remove(model_path)

# route to pull a model
@app.route('/pull', methods=['POST'])
def pull_model():
    @stream_with_context
    def generate_progress():
        data = request.get_json(force=True)
        if "model" not in data:
            yield "Error: Model not specified.\n"
            return

        splitted = data["model"].split('/')
        if len(splitted) < 3:
            yield f"Error: Invalid path '{data['model']}'\n"
            return

        # Check if custom name provided:
        model_name = splitted[len(splitted)-1] if "model_name" not in data else data["model_name"]
        try:
            _model_dir(model_name)
        except ApiError as e:
            yield f"Error: {e.message}\n"
            return
        file = splitted[2]
        repo = f"{splitted[0]}/{splitted[1]}"

        try:
            # Use Hugging Face HfFileSystem to get the file metadata
            fs = HfFileSystem()
            file_info = fs.info(repo + "/" + file)

            total_size = file_info["size"]  # File size in bytes
            if total_size == 0:
                yield "Error: Unable to retrieve file size.\n"
                return

            # Use config to get models path
            model_dir = os.path.join(rkllama.config.get_path("models"), model_name)
            os.makedirs(model_dir, exist_ok=True)

            # Define a file to download
            local_filename = os.path.join(model_dir, file)

            # Create fonfiguration file for model
            create_modelfile(huggingface_path=repo, From=file, model_name=model_name)

            yield f"Downloading {file} ({total_size / (1024**2):.2f} MB)...\n"

            try:
                # Download the file with progress
                url = hf_hub_url(repo_id=repo, filename=file)
                with requests.get(url, stream=True) as r, open(local_filename, "wb") as f:
                    downloaded_size = 0
                    chunk_size = 8192  # 8KB

                    for chunk in r.iter_content(chunk_size=chunk_size):
                        if chunk:
                            f.write(chunk)
                            downloaded_size += len(chunk)
                            progress = int((downloaded_size / total_size) * 100)
                            yield f"{progress}%\n"

            except Exception as download_error:
                # Remove the file if an error occurs during download
                if os.path.exists(local_filename):
                    os.remove(local_filename)
                yield f"Error during download: {str(download_error)}\n"
                return

        except Exception as e:
            yield f"Error: {str(e)}\n"

    # Use the appropriate content type for streaming responses
    is_ollama_request = request.path.startswith('/api/')
    content_type = 'application/x-ndjson' if is_ollama_request else 'text/plain'
    return Response(generate_progress(), content_type=content_type)

# Route for loading a model into the NPU
@app.route('/load_model', methods=['POST'])
def load_model_route():
    
    data = request.get_json(force=True)
    model_name = data.get('model_name', None)
    if model_name is None:
        return jsonify({"error": "Please enter the name of the model to be loaded."}), 400
    _model_dir(model_name)
    
    # "from" and "huggingface_path" create the Modelfile together: both or neither (issue #152)
    if ("from" in data) != ("huggingface_path" in data):
        missing = "huggingface_path" if "from" in data else "from"
        return jsonify({"error": f"Missing '{missing}': send both 'from' and 'huggingface_path', or neither."}), 400

    # Check if a model is currently loaded
    if variables.worker_manager_rkllm.exists_model_loaded(model_name):    
        return jsonify({"error": "A model is already loaded. Nothing to do."}), 200

    # Check if other params like "from" or "huggingface_path" for create modelfile
    if "from" in data or "huggingface_path" in data:
        _, error = load_model(model_name, From=data["from"], huggingface_path=data["huggingface_path"])
    else:
        _, error = load_model(model_name)

    if error:
        return jsonify({"error": error}), 400

    return jsonify({"message": f"Model {model_name} loaded successfully."}), 200

# Route to unload a model from the NPU
@app.route('/unload_model', methods=['POST'])
def unload_model_route():
    
    data = request.get_json(force=True)
    model_name = data.get('model_name', (data.get('model', None)))
    if model_name is None:
        return jsonify({"error": "Please enter the name of the model to be unloaded."}), 400
    
    if not variables.worker_manager_rkllm.exists_model_loaded(model_name):   
        return jsonify({"error": f"No model {model_name} are currently loaded."}), 400

    unload_model(model_name)
    return jsonify({"message": f"Model {model_name} successfully unloaded!"}), 200


# Route to unload a model from the NPU
@app.route('/unload_models', methods=['POST'])
def unload_models_route():
    variables.worker_manager_rkllm.stop_all(reason="api")
    return jsonify({"message": "Models successfully unloaded!"}), 200

# Route to retrieve the current models
@app.route('/current_models', methods=['GET'])
@app.route('/api/ps', methods=['GET'])
def get_current_models():
    
    # Get the models info from Modelfile and HF
    models_dir = rkllama.config.get_path("models")
    models_info = {}
    for subdir in os.listdir(models_dir):
        subdir_path = os.path.join(models_dir, subdir)
        if os.path.isdir(subdir_path):
            for file in os.listdir(subdir_path):
                if file.endswith(".rkllm") or file.endswith(".gguf"):
                    size = os.path.getsize(os.path.join(subdir_path, file))
                    
                    # Extract parameter size and quantization details if available
                    model_details = extract_model_details(file)
                    
                    models_info[subdir] = {
                        "name": subdir,        # Use simplified name like qwen:3b
                        "model": subdir,       # Match Ollama's format
                        "modified_at": datetime.datetime.fromtimestamp(
                            os.path.getmtime(os.path.join(subdir_path, file))
                        ).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
                        "size": size,
                        "digest": "",               # Ollama field (not used but included for compatibility)
                        "details": {
                            "format": "rkllm" if file.endswith(".rkllm") else "gguf",
                            "family": "llama",      # Default family
                            "parameter_size": model_details.get("parameter_size", "Unknown"),
                            "quantization_level": model_details.get("quantization_level", "Unknown")
                        }
                    }
                    break

    # Loop over the models currently running
    models_running = []
    for model in variables.worker_manager_rkllm.workers.keys():
        worker_model_info = variables.worker_manager_rkllm.workers[model].worker_model_info
        model_info = {
                    "name": model,
                    "model": model,
                    "size": worker_model_info.size,
                    "digest": models_info[model]["digest"] if model in models_info.keys() else None,
                    "details": {
                        "parent_model": "",
                        "format": models_info[model]["details"]["format"] if model in models_info.keys() else "rknn",
                        "family": models_info[model]["details"]["family"] if model in models_info.keys() else "rockchip",
                        "families": [
                            models_info[model]["details"]["family"] if model in models_info.keys() else "rockchip"
                        ],
                        "parameter_size": models_info[model]["details"]["parameter_size"] if model in models_info.keys() else None,
                        "quantization_level": models_info[model]["details"]["quantization_level"] if model in models_info.keys() else None
                    },
                    "expires_at": worker_model_info.expires_at.strftime('%Y-%m-%d %H:%M:%S.%f'),
                    "context_length": worker_model_info.num_ctx,
                    "loaded_at": worker_model_info.loaded_at.strftime('%Y-%m-%d %H:%M:%S.%f'),
                    "base_domain_id": worker_model_info.base_domain_id,
                    "last_call": worker_model_info.last_call.strftime('%Y-%m-%d %H:%M:%S.%f'),
                    "loaded_by": getattr(worker_model_info, 'loaded_by', 'unknown')
                    }
        if model_info["context_length"] is None:
            # Only an RKLLM load knows its context; GGUF and RKNN leave the field out
            # instead of null (Ollama types it as an integer, not required; issue #59)
            del model_info["context_length"]
        models_running.append(model_info)

    return jsonify({ "models" : models_running}), 200
    
    

# OpenAI API compatibility routes

def _openai_models():
    # Models in OpenAI API format, one entry per folder of the models directory that holds a model file
    models_dir = rkllama.config.get_path("models")
    
    # Check if models exists
    if not os.path.exists(models_dir):
        return []

    # Loop over the available models 
    models = []
    for subdir in os.listdir(models_dir):
        subdir_path = os.path.join(models_dir, subdir)
        if os.path.isdir(subdir_path):
            for file in os.listdir(subdir_path):
                if file.endswith(".rkllm") or file.endswith(".rknn") or file.endswith(".gguf") or file in ("unet","whisper.ini","mms_tts.json","omniasr.txt", "piper.json") : # Include Stable Diffusion models and other rknn models
                    models.append({
                        "id": subdir,      
                        "object": "model",      
                        "created": int(datetime.datetime.fromtimestamp(
                            os.path.getmtime(os.path.join(subdir_path, file))
                        ).timestamp()),
                        "owned_by": "rkllama"
                    })
                    break

    return models


@app.route('/v1/models', methods=['GET'])
def list_openai_models():
    # Return models in OpenAI API format
    return jsonify({"object": "list", "data": _openai_models()}), 200


# Default route
@app.route('/v1/models/<model_name>', methods=['GET'])
def list_openai_model(model_name):
    # Return the listed model whose id is the requested name (issue #107: same lookup as /v1/models)
    for model in _openai_models():
        if model["id"] == model_name:
            return jsonify(model), 200

    raise ApiError(404, f"Model '{model_name}' not found", type="invalid_request_error")


# Ollama API compatibility routes

@app.route('/api/tags', methods=['GET'])
def list_ollama_models():
    # Return models in Ollama API format
    models_dir = rkllama.config.get_path("models")
    
    if not os.path.exists(models_dir):
        return jsonify({"models": []}), 200

    models = []
    for subdir in os.listdir(models_dir):
        subdir_path = os.path.join(models_dir, subdir)
        if os.path.isdir(subdir_path):
            for file in os.listdir(subdir_path):
                if file.endswith(".rkllm") or file.endswith(".gguf"):
                    size = os.path.getsize(os.path.join(subdir_path, file))
                    
                    # Extract parameter size and quantization details if available
                    model_details = extract_model_details(file)
                    
                    models.append({
                        "name": subdir,        # Use simplified name like qwen:3b
                        "model": subdir,       # Match Ollama's format
                        "modified_at": datetime.datetime.fromtimestamp(
                            os.path.getmtime(os.path.join(subdir_path, file))
                        ).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
                        "size": size,
                        "digest": "",               # Ollama field (not used but included for compatibility)
                        "details": {
                            "format": "rkllm" if file.endswith(".rkllm") else "gguf" ,
                            "family": "llama",      # Default family
                            "parameter_size": model_details.get("parameter_size", "Unknown"),
                            "quantization_level": model_details.get("quantization_level", "Unknown")
                        }
                    })
                    break

    return jsonify({"models": models}), 200

@app.route('/api/show', methods=['POST'])
def show_model_info():

    data = _json_object_body()
    model_name = _model_or_name(data)

    if DEBUG_MODE:
        logger.debug(f"API show request data: {data}")

    # Remove possible namespace in model name. Ollama API allows namespace/model
    model_name = _request_model_name(model_name)
    
    model_dir = os.path.join(rkllama.config.get_path("models"), model_name)

    # Before any listing of the dir: a missing model, or a plain file of that name, would raise (issue #120)
    if not os.path.isdir(model_dir):
        return jsonify({"error": f"Model '{model_name}' not found"}), 404

    model_rkllm = find_rkllm_model_name(model_dir)

    # Read modelfile content if available
    modelfile_path = os.path.join(model_dir, "Modelfile")
    modelfile_content = ""
    system_prompt = ""
    template = "{{ .Prompt }}"
    license_text = ""
    huggingface_path = None
    
    if os.path.exists(modelfile_path):
        with open(modelfile_path, "r") as f:
            modelfile_content = f.read()
            
            # Extract system prompt if available
            system_prompt = _modelfile_system(modelfile_content)
            
            # Check for template pattern
            template_match = re.search(r'TEMPLATE="(.*?)"', modelfile_content, re.DOTALL)
            if template_match:
                template = template_match.group(1).strip()
            
            # Check for LICENSE pattern (some modelfiles have this)
            license_match = re.search(r'LICENSE="(.*?)"', modelfile_content, re.DOTALL)
            if license_match:
                license_text = license_match.group(1).strip()
            
            # Extract HuggingFace path for API access
            hf_path_match = re.search(r'HUGGINGFACE_PATH="(.*?)"', modelfile_content, re.DOTALL)
            if hf_path_match:
                huggingface_path = hf_path_match.group(1).strip()
            
            # Extract temperature if available
            temp_match = re.search(r'TEMPERATURE=(\d+\.?\d*)', modelfile_content)
            if temp_match:
                try:
                    temperature = float(temp_match.group(1))
                except ValueError:
                    pass
    
    # Find the .rkllm file
    model_file = None
    for file in os.listdir(model_dir):
        if file.endswith(".rkllm") or file.endswith(".gguf"):
            model_file = file
            break
    
    if not model_file:
        return jsonify({"error": f"Model file not found in '{model_name}' directory"}), 404
    
    file_path = os.path.join(model_dir, model_file)
    size = os.path.getsize(file_path)
    
    # Extract model details
    model_details = extract_model_details(model_rkllm)
    parameter_size = model_details.get("parameter_size", "Unknown")
    quantization_level = model_details.get("quantization_level", "Unknown")
    
    # Determine model family based on name patterns
    family = "llama"  # default family
    families = ["llama"]
    
    # Try to get enhanced information from Hugging Face API
    hf_metadata = get_huggingface_model_info(huggingface_path) if huggingface_path else None
    
    # Use HF metadata to improve model info if available
    if hf_metadata:
        # Extract tags from HF metadata
        tags = hf_metadata.get('tags', [])
        
        # Better determine model family based on HF tags or architecture field
        if hf_metadata.get('architecture') == 'qwen' or 'qwen' in tags or 'qwen2' in tags:
            family = "qwen2"
            families = ["qwen2"]
        elif hf_metadata.get('architecture') == 'mistral' or 'mistral' in tags:
            family = "mistral"
            families = ["mistral"]
        elif hf_metadata.get('architecture') == 'deepseek' or 'deepseek' in tags:
            family = "deepseek"
            families = ["deepseek"]
        elif hf_metadata.get('architecture') == 'phi' or 'phi' in tags:
            family = "phi"
            families = ["phi"]
        elif hf_metadata.get('architecture') == 'gemma' or 'gemma' in tags:
            family = "gemma"
            families = ["gemma"]
        elif 'tinyllama' in tags:
            family = "tinyllama"
            families = ["tinyllama", "llama"]
        elif any('llama-3' in tag for tag in tags) or any('llama3' in tag for tag in tags):
            family = "llama3"
            families = ["llama3", "llama"]
        elif any('llama-2' in tag for tag in tags) or any('llama2' in tag for tag in tags):
            family = "llama2"
            families = ["llama2", "llama"]
        
        # Extract model card metadata
        model_card = hf_metadata.get('cardData', {})
        
        # Better parameter size from HF metadata
        parameter_count = None
        if 'params' in model_card:
            try:
                params = int(model_card['params'])
                if params >= 1_000_000_000:
                    parameter_size = f"{params/1_000_000_000:.1f}B".replace('.0B', 'B')
                    # Also store the raw parameter count for model_info
                    parameter_count = params
            except (ValueError, TypeError):
                parameter_count = None
        else:
            parameter_count = None
        
        # Extract quantization info
        if 'quantization' in hf_metadata:
            quantization_level = hf_metadata['quantization']
        
        # Better license information
        if 'license' in hf_metadata and not license_text:
            license_text = hf_metadata['license']
    else:
        # Fallback to pattern matching if no HF metadata
        if re.search(r'(?i)Qwen', model_name):
            family = "qwen2"
            families = ["qwen2"]
        elif re.search(r'(?i)Mistral', model_name):
            family = "mistral"
            families = ["mistral"]
        elif re.search(r'(?i)DeepSeek', model_name):
            family = "deepseek"
            families = ["deepseek"]
        elif re.search(r'(?i)Phi', model_name):
            family = "phi"
            families = ["phi"]
        elif re.search(r'(?i)Gemma', model_name):
            family = "gemma"
            families = ["gemma"]
        elif re.search(r'(?i)TinyLlama', model_name):
            family = "tinyllama"
            families = ["tinyllama", "llama"]
        elif re.search(r'(?i)Llama[-_]?3', model_name):
            family = "llama3"
            families = ["llama3", "llama"]
        elif re.search(r'(?i)Llama[-_]?2', model_name):
            family = "llama2"
            families = ["llama2", "llama"]
        
        parameter_count = None
    
    # Convert modelfile to Ollama-compatible format
    ollama_modelfile = f"# Modelfile generated by \"ollama show\"\n"
    ollama_modelfile += f"# To build a new Modelfile based on this, replace FROM with:\n"
    ollama_modelfile += f"# FROM {model_name}\n\n"
    
    # Change this section to use a more compatible FROM format
    # Instead of absolute paths, use the model file name which is more compatible with Ollama
    # Original: model_blob_path = f"{model_dir}/{model_file}"
    
    if DEBUG_MODE:
        # In debug mode, use absolute paths to help with troubleshooting
        model_blob_path = f"{model_dir}/{model_file}"
        ollama_modelfile += f"FROM {model_blob_path}\n"
    else:
        # In normal mode, use the simplified name format that Ollama clients expect
        ollama_modelfile += f"FROM {model_name}\n"
    
    if template != "{{ .Prompt }}":
        ollama_modelfile += f'TEMPLATE """{template}"""\n'
    
    if system_prompt:
        ollama_modelfile += f'SYSTEM "{system_prompt}"\n'
    
    if license_text:
        ollama_modelfile += f'LICENSE """{license_text}"""\n'
    
    # Additional model info from HF
    model_description = ""
    repo_url = None
    if hf_metadata:
        model_description = hf_metadata.get('description', '').strip()
        
        # Add description comment to modelfile if available
        if model_description:
            desc_lines = model_description.split('\n')
            desc_comment = '\n'.join([f"# {line}" for line in desc_lines[:5]])  # First 5 lines only
            ollama_modelfile = desc_comment + "\n\n" + ollama_modelfile
        
        # Extract repo URL if available
        if huggingface_path:
            repo_url = f"https://huggingface.co/{huggingface_path}"
    
    # Parse parameter size into numeric format
    numeric_param_size = None
    if parameter_size != "Unknown":
        param_match = re.search(r'(\d+\.?\d*)B', parameter_size)
        if param_match:
            try:
                size_in_billions = float(param_match.group(1))
                numeric_param_size = int(size_in_billions * 1_000_000_000)
            except ValueError:
                pass
    
    # Use parameter_count from HF metadata if available, otherwise use parsed value
    if parameter_count is None and numeric_param_size is not None:
        parameter_count = numeric_param_size
    elif parameter_count is None:
        # Default fallback
        if "7B" in model_name or "7b" in model_name:
            parameter_count = 7000000000
        elif "3B" in model_name or "3b" in model_name:
            parameter_count = 3000000000
        elif "1.5B" in model_name or "1.5b" in model_name:
            parameter_count = 1500000000
        else:
            parameter_count = 0
    
    # Extract base model name (without fine-tuning suffixes)
    base_name = model_name.split('-')[0]
    
    # Determine finetune type if present
    finetune = None
    if "instruct" in model_name.lower():
        finetune = "Instruct"
    elif "chat" in model_name.lower():
        finetune = "Chat"
    
    # Build a more complete model_info dict with architecture details
    model_info = {
        "general.architecture": family,
        "general.base_model.0.name": f"{base_name} {parameter_size}",
        "general.base_model.0.organization": family.capitalize(),
        "general.basename": base_name,
        "general.file_type": 15,  # RKLLM file type
        "general.parameter_count": parameter_count,
        "general.quantization_version": 2,
        "general.size_label": parameter_size,
        "general.tags": ["chat", "text-generation"],
        "general.type": "model",
        "tokenizer.ggml.pre": family
    }
    
    # Add repo URL if available
    if repo_url:
        model_info["general.base_model.0.repo_url"] = repo_url
        model_info["general.base_model.count"] = 1
    
    # Add finetune info if available
    if finetune:
        model_info["general.finetune"] = finetune
    
    # Add license info if available
    if license_text:
        license_name = "other"
        license_link = ""
        
        # Try to detect common licenses
        if "apache" in license_text.lower():
            license_name = "apache-2.0"
        elif "mit" in license_text.lower():
            license_name = "mit"
        elif "qwen research" in license_text.lower():
            license_name = "qwen-research"
        
        if huggingface_path:
            license_link = f"https://huggingface.co/{huggingface_path}/blob/main/LICENSE"
        
        model_info["general.license"] = license_name
        if license_link:
            model_info["general.license.link"] = license_link
        model_info["general.license.name"] = license_name
    
    # Add language info if we can detect it
    if hf_metadata and 'languages' in hf_metadata:
        model_info["general.languages"] = hf_metadata['languages']
    else:
        # Default to English
        model_info["general.languages"] = ["en"]
    
    # Add architecture-specific parameters based on model family
    if family == "qwen2":
        model_info.update({
            "qwen2.attention.head_count": 16,
            "qwen2.attention.head_count_kv": 2,
            "qwen2.attention.layer_norm_rms_epsilon": 0.000001,
            "qwen2.block_count": 36 if "3B" in parameter_size else 24,
            "qwen2.context_length": 32768,
            "qwen2.embedding_length": 2048 if "3B" in parameter_size else 1536,
            "qwen2.feed_forward_length": 11008 if "3B" in parameter_size else 8192,
            "qwen2.rope.freq_base": 1000000
        })
    elif family == "llama" or family == "llama2" or family == "llama3":
        model_info.update({
            f"{family}.attention.head_count": 32,
            f"{family}.attention.head_count_kv": 4,
            f"{family}.attention.layer_norm_rms_epsilon": 0.000001,
            f"{family}.block_count": 32,
            f"{family}.context_length": 4096,
            f"{family}.embedding_length": 4096,
            f"{family}.feed_forward_length": 11008,
            f"{family}.rope.freq_base": 10000
        })
    elif family == "mistral":
        model_info.update({
            "mistral.attention.head_count": 32,
            "mistral.attention.head_count_kv": 8,
            "mistral.attention.layer_norm_rms_epsilon": 0.000001,
            "mistral.block_count": 32,
            "mistral.context_length": 8192,
            "mistral.embedding_length": 4096,
            "mistral.feed_forward_length": 14336
        })
    
    if model_file.endswith(".gguf"):
        # llama-server sets a GGUF model's context (config.ini, else its own default);
        # rkllama does not know it, so report none rather than a wrong number (issue #58).
        # Also drops the per-family constant set above.
        model_info.pop(f"{family}.context_length", None)
    else:
        # The context length the model loads with (Modelfile NUM_CTX, else the configured default)
        # instead of a per-family constant: clients size the chat history they send by it
        model_info[f"{family}.context_length"] = modelfile_context_length(model_name, rkllama.config.get_path("models"))

    # Calculate modified timestamp
    modified_at = datetime.datetime.fromtimestamp(
        os.path.getmtime(file_path)
    ).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    
    # Format parameters string nicely
    parameters_str = parameter_size
    if parameters_str == "Unknown" and parameter_count:
        if parameter_count >= 1_000_000_000:
            parameters_str = f"{parameter_count/1_000_000_000:.1f}B".replace('.0B', 'B')
        else:
            parameters_str = f"{parameter_count/1_000_000:.1f}M".replace('.0M', 'M')
    
    # Capabilities based on model family. ### Github Copilot requires this
    capabilities = ["completion"]
    if family in ["qwen2", "phi", "llama3", "mistral"]:
        capabilities.append("tools")
    # From the local chat template (issue #234); no "thinking" object: rkllama models have no thinking metadata
    if not model_file.endswith(".gguf") and _thinking_capability(model_name):
        capabilities.append("thinking")
	
    # Prepare response with enhanced metadata
    response = {
        "license": license_text or "Unknown",
        "modelfile": ollama_modelfile,
        "parameters": parameters_str,
        "template": template,
        "system": system_prompt,
        "name": model_name,
        "details": {
            "parent_model": huggingface_path or "",
            "format": "rkllm",
            "family": family,
            "families": families,
            "parameter_size": parameter_size,
            "quantization_level": quantization_level
        },
        "model_info": model_info,
        "size": size,
        "capabilities": capabilities,
        "modified_at": modified_at
    }
    
    # Add Hugging Face specific fields if available
    if hf_metadata:
        response["huggingface"] = {
            "repo_id": huggingface_path,
            "description": model_description[:500] if model_description else "",  # Truncate if too long
            "tags": hf_metadata.get('tags', []),
            "downloads": hf_metadata.get('downloads', 0),
            "likes": hf_metadata.get('likes', 0)
        }
    
    return jsonify(response), 200

# Fields of Ollama's CreateRequest that /api/create does not implement: every property of
# CreateRequest in docs/specs ollama docs/openapi.yaml except model and stream, in the order the
# unsupported-field 400 checks them (issue #146)
_UNSUPPORTED_CREATE_FIELDS = ("from", "files", "template", "system", "parameters", "messages",
                              "license", "quantize", "renderer", "parser", "draft_files",
                              "draft_quantize", "requires", "capabilities")


@app.route('/api/create', methods=['POST'])
def create_model():
    data = _json_object_body()
    model_name = _model_or_name(data)
    modelfile = data.get('modelfile', '')
    # A non-string modelfile counts as missing, so it gets the invalid-Modelfile 400 below (issue #134)
    if not isinstance(modelfile, str):
        modelfile = ''
    
    # Remove possible namespace in model name. Ollama API allows namespace/model
    model_name = _request_model_name(model_name)

    if DEBUG_MODE:
        logger.debug(f"API create request data: {data}")

    model_dir = _model_dir(model_name)

    # Without a modelfile, a field of Ollama's CreateRequest that rkllama does not implement
    # answers 400 instead of the invalid-Modelfile one; the first in this order is named. Any
    # non-null value counts, also "" or []. Ollama's `from` is an existing model to create from,
    # not FROM= (issue #146). With a modelfile they are ignored. Nothing is written yet.
    if not modelfile.strip():
        for field in _UNSUPPORTED_CREATE_FIELDS:
            if data.get(field) is not None:
                return jsonify({"error": f"Unsupported field: {field}"}), 400

    # Check the modelfile before anything is written: a rejected create must not leave a
    # directory behind or replace an existing model's Modelfile (issue #129)
    modelfile_lines = modelfile.strip().split('\n')
    from_value = _modelfile_value(modelfile_lines, 'FROM')
    huggingface_path = _modelfile_value(modelfile_lines, 'HUGGINGFACE_PATH')

    if not from_value or not huggingface_path:
        return jsonify({"error": "Invalid Modelfile: missing FROM or HUGGINGFACE_PATH"}), 400

    os.makedirs(model_dir, exist_ok=True)

    with open(os.path.join(model_dir, "Modelfile"), "w") as f:
        f.write(modelfile)

    # For compatibility with existing implementation
    return jsonify({"status": "success", "model": model_name}), 200

@app.route('/api/pull', methods=['POST'])
def pull_model_ollama():
    # TODO: Implement the pull model
    data = _json_object_body()
    model = data.get('name',data.get('model'))
    
    if DEBUG_MODE:
        logger.debug(f"API pull request data: {data}")

    if not model:
        return jsonify({"error": "Missing model name"}), 400

    # Ollama API uses application/x-ndjson for streaming
    response_stream = pull_model()  # Call the existing function directly
    response_stream.content_type = 'application/x-ndjson'
    return response_stream

@app.route('/api/delete', methods=['DELETE'])
def delete_model_ollama():
    data = _json_object_body()
    model_name = _model_or_name(data)

    # Remove possible namespace in model name. Ollama API allows namespace/model
    model_name = _request_model_name(model_name)

    if DEBUG_MODE:
        logger.debug(f"API delete request data: {data}")

    model_path = _model_dir(model_name)
    if not os.path.exists(model_path):
        return jsonify({"error": f"Model directory for '{model_name}' not found"}), 404

    # Check if model is currently loaded
    if variables.worker_manager_rkllm.exists_model_loaded(model_name):   
        if DEBUG_MODE:
            logger.debug(f"Unloading model '{model_name}' before deletion")
        unload_model(model_name)
    
    try:
        if DEBUG_MODE:
            logger.debug(f"Deleting model directory: {model_path}")
        shutil.rmtree(model_path)
        
        return jsonify({"message": f"The model has been successfully deleted!"}), 200
    except Exception as e:
        logger.error(f"Failed to delete model '{model_name}': {str(e)}")
        return jsonify({"error": f"Failed to delete model: {str(e)}"}), 500


def _require_model_name(data):
    """A missing, null, empty or non-string model answers 400 before any model lookup (issue #91).
    Ollama and OpenAI both require a string model; checked before the .gguf lookup, which
    would crash on None and walk the whole models dir on ""."""
    model = data.get('model')
    if not isinstance(model, str) or not model:
        raise ApiError(400, "Missing model name", type="invalid_request_error", param="model")


# Ollama v0.40.21 for a model without thinking metadata: true/false, or one of these levels
# (api/types.go ValidateLegacyThinking; "no metadata": docs/capabilities/thinking.mdx,
# "Discover a model's thinking controls")
THINK_LEVELS = ("low", "medium", "high", "max")


def _quote(value):
    """A value as JSON, for an error message. For a printable string this is what Go's %q
    prints (double quotes, unicode kept); non-printable characters and non-strings differ."""
    return json.dumps(value, ensure_ascii=False)


def _request_think(data):
    """The think value of an Ollama request, for the chat template (issue #233).

    None (absent or null) keeps the Modelfile default; true/false pass. A level means
    thinking on: the template gets Think as a boolean, as Ollama's does (server/prompt.go,
    Think: think.Bool()), because a Jinja template such as Qwen3.5's tests
    `enable_thinking is true` and renders a closed think block for a string. Ollama also
    passes ThinkLevel, which rkllama does not. Another string answers 400 with Ollama's
    message (api/types.go ValidateLegacyThinking). Ollama rejects a number, object or array
    earlier, at JSON decoding (server/routes.go, thinkingInputError, whose text is not
    pinned): rkllama answers its invalid think value message for them too.
    rkllama's own enable_thinking key wins when it is present, as before."""
    value = data.get('enable_thinking', data.get('think'))
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str) and value in THINK_LEVELS:
        return True
    raise ApiError(400, f'invalid think value: {_quote(value)} (must be "high", "medium", "low", "max", true, or false)',
                   type="invalid_request_error")


def _think_from_reasoning(data):
    """The think value of a /v1/chat/completions request, as Ollama maps it (issue #233;
    openai/openai.go ThinkingFromReasoningEffort and its caller): a reasoning object wins,
    even with an empty effort, over reasoning_effort. "" or absent keeps the model default,
    "none" is false, "minimal" is low, "xhigh" and "ultra" are max; any other value
    answers 400. think and enable_thinking stay ignored on /v1, as in Ollama. A reasoning
    that is not an object, or an effort that is not a string, is invalid too: Ollama's JSON
    decoding rejects them (openai/openai.go: Reasoning.Effort and ReasoningEffort are strings)."""
    reasoning = data.get('reasoning')
    reasoning_effort = data.get('reasoning_effort')
    if reasoning_effort is not None and not isinstance(reasoning_effort, str):
        raise _invalid_reasoning(reasoning_effort)        # rejected even when a reasoning object wins
    if reasoning is not None:
        if not isinstance(reasoning, dict):
            raise _invalid_reasoning(reasoning)
        effort = reasoning.get('effort')
    else:
        effort = reasoning_effort
    if effort is None or effort == "":
        return None
    if not isinstance(effort, str):
        raise _invalid_reasoning(effort)
    if effort == "none":
        return False
    level = {"minimal": "low", "xhigh": "max", "ultra": "max"}.get(effort, effort)
    if level in THINK_LEVELS:
        return level
    raise _invalid_reasoning(effort)


THINKING_TEMPLATE_MARKER = "enable_thinking"


def _thinking_capability(model_name):
    """Whether a model can think, from its local chat template (issue #234): True when the
    template reads enable_thinking, the only switch rkllama passes it (server_utils.py,
    apply_chat_template), False when a template exists without it, None when there is no local
    template (a tokenizer not downloaded yet, or a .gguf model) or the template is empty. Of a list
    of named templates only "default" counts: transformers renders it for a request without tools,
    and save_pretrained writes it as chat_template.jinja. Reads files only: no tokenizer load and
    no network. Ollama gets the capability from Model.Capabilities() (server/images.go, not in the
    pinned spec), separate from the thinking metadata, which rkllama models lack."""
    tokenizer_dir = os.path.join(rkllama.config.get_path("models"), model_name, "tokenizer")
    try:
        with open(os.path.join(tokenizer_dir, "chat_template.jinja"), encoding="utf-8") as f:
            template = f.read()
        return (THINKING_TEMPLATE_MARKER in template) if template else None
    except FileNotFoundError:
        pass
    except (OSError, UnicodeDecodeError) as e:
        logger.warning(f"Cannot read the chat template of model {model_name}: {e}")
        return None
    try:
        with open(os.path.join(tokenizer_dir, "tokenizer_config.json"), encoding="utf-8") as f:
            template = json.load(f).get("chat_template")
    except FileNotFoundError:
        return None
    except (OSError, UnicodeDecodeError, ValueError, AttributeError) as e:
        logger.warning(f"Cannot read the chat template of model {model_name}: {e}")
        return None
    if isinstance(template, list):          # named templates: [{"name": ..., "template": ...}]
        template = next((t.get("template") for t in template
                         if isinstance(t, dict) and t.get("name") == "default"), None)
    if not isinstance(template, str) or not template:
        return None
    return THINKING_TEMPLATE_MARKER in template


def _thinking_setting(data, model_name, enable_thinking):
    """The enable_thinking value for the handler, as Ollama v0.40.21 sets Think for a model
    without thinking metadata (server/routes.go GenerateHandler and ChatHandler, after
    ValidateLegacyThinking): a truthy value on a model that cannot think answers 400; no value
    means thinking on for a model that can (issue #234). rkllama's Modelfile ENABLE_THINKING
    still sets the default when present. A model whose capability is unknown keeps the old
    behaviour: no 400, Modelfile else off."""
    capable = _thinking_capability(model_name)
    if enable_thinking and capable is False:
        raise ApiError(400, f'{_quote(data.get("model"))} does not support thinking', type="invalid_request_error")
    if enable_thinking is not None:
        return enable_thinking
    model_thinking_enabled = get_property_modelfile(model_name, 'ENABLE_THINKING', rkllama.config.get_path("models"))
    if model_thinking_enabled:
        return strtobool(model_thinking_enabled)
    return capable is True


def _invalid_reasoning(value):
    return ApiError(400, f'invalid reasoning value: {_quote(value)} (must be "minimal", "low", "medium", '
                         f'"high", "xhigh", "ultra", "max", or "none")', type="invalid_request_error")


# One number and unit of a duration string of Go's time.ParseDuration, and the units in nanoseconds
_DURATION_PART = r"([0-9]+(?:\.[0-9]*)?|\.[0-9]+)(ns|us|\u00b5s|\u03bcs|ms|s|m|h)"
_DURATION_UNITS = {"ns": 1, "us": 1e3, "\u00b5s": 1e3, "\u03bcs": 1e3, "ms": 1e6, "s": 1e9, "m": 60e9, "h": 3600e9}


def _keep_alive_is_zero(data):
    """Whether the keep_alive of an /api/generate or /api/chat request is zero, which unloads the
    model when the request has no prompt or messages (issue #84). As Ollama's Duration.UnmarshalJSON
    (api/types.go): a number of seconds or a Go duration string, in whole nanoseconds. A negative
    value keeps the model loaded, so it is not zero. null is an absent field. Any other value
    answers 400. rkllama does not use a value that is not zero."""
    value = data.get('keep_alive')
    if value is None:
        return False
    if type(value) in (int, float):     # isinstance would accept a bool
        return 0 <= value < 1e-9
    if isinstance(value, str) and re.fullmatch(rf"[+-]?(?:0|(?:{_DURATION_PART})+)", value):
        parts = [float(number) * _DURATION_UNITS[unit] for number, unit in re.findall(_DURATION_PART, value)]
        if sum(parts) < 2 ** 63:        # Go rejects a longer duration
            return all(part < 1 for part in parts)
    raise ApiError(400, f'invalid keep_alive value: {_quote(value)} (must be a number of seconds, or a duration '
                        'such as "5m", "1h30m" or "0")', type="invalid_request_error", param="keep_alive")


def _include_usage(data):
    """The stream_options.include_usage of a /v1 chat or completion request (issue #102). As Ollama's
    StreamOptions (openai/openai.go): an object with a boolean, checked also without stream; null is
    an absent field. Any other type answers 400."""
    options = data.get('stream_options')
    if options is None:
        return False
    if not isinstance(options, dict):
        raise ApiError(400, "stream_options must be an object", type="invalid_request_error", param="stream_options")
    include_usage = options.get('include_usage')
    if include_usage is not None and not isinstance(include_usage, bool):
        raise ApiError(400, "include_usage must be a boolean", type="invalid_request_error", param="stream_options")
    return bool(include_usage)


def _has_no_prompt(data):
    return data.get('prompt') in (None, "")


def _has_no_messages(data):
    return data.get('messages') in (None, [])


def _unload_answer(model_name, is_chat=False):
    """Unload the model and answer as Ollama does for a request without prompt or messages and with
    keep_alive 0 (server/routes.go, GenerateHandler and ChatHandler). Waits for the running requests
    of the model, so the caller must not have marked it busy."""
    variables.worker_manager_rkllm.unload_when_idle(model_name, reason="api")
    return jsonify(ollama_empty_answer(model_name, "unload", is_chat)), 200


def _json_object_body():
    """The request body as a dict; invalid JSON, an empty body or JSON that is not an object
    answers 400 before any model lookup (issue #118). Ollama docs/api/errors.mdx: 400 for
    invalid JSON; both specs define the request body as an object. silent=True, because the
    route catch-alls would turn Werkzeug's BadRequest into a 500."""
    data = request.get_json(force=True, silent=True)
    if not isinstance(data, dict):
        raise ApiError(400, "Request body must be a JSON object", type="invalid_request_error")
    return data


@app.route('/api/generate', methods=['POST'])
@app.route('/v1/completions', methods=['POST'])
def generate_ollama():
    
    is_openai_request = request.path.startswith('/v1/completions')

    try:
        data = _json_object_body()

        _require_model_name(data)
        _request_model_name(data.get('model'))

        # Also for .gguf, and before any load or unload (issue #84). /v1/completions has no keep_alive
        # field in Ollama (openai/openai.go, CompletionRequest), so it never unloads
        zero_keep_alive = False
        if not is_openai_request:
            _prompt_text(data)
            zero_keep_alive = _keep_alive_is_zero(data)

        # Check if the model is GGFU to forward the request to the corresponding llama.cpp worker       
        if is_gguf_model(data.get('model')):
            return forward_request_to_llama_cpp_worker(request)

        if is_openai_request:
           if DEBUG_MODE:
              logger.debug(f"API OpenAI completions request data: {data}")
           # As Ollama's CompletionRequest: one text, no list of texts and no token ids (issue #83)
           _prompt_text(data)
           include_usage = _include_usage(data)
           data = openai_to_ollama_generate_request(data)

        raw = _is_raw(data)

        model_name = data.get('model')
        prompt = data.get('prompt')
        system = data.get('system', '')
        stream = data.get('stream', True)
        images = data.get('images', None)  # For multimodal inputs
        
        # Support format options for structured JSON output
        format_spec = data.get('format')
        options = data.get('options', {})
        
        # Remove possible namespace in model name. Ollama API allows namespace/model
        model_name = _request_model_name(model_name)

        if DEBUG_MODE:
            logger.debug(f"API generate request data: {data}")

        # An unknown model is no unload: the load below answers its error
        if zero_keep_alive and _has_no_prompt(data) and os.path.isdir(_model_dir(model_name)):
            return _unload_answer(model_name)

        if raw and (system or data.get('template') or data.get('context')):
            raise ApiError(400, "raw mode does not support template, system, or context", type="invalid_request_error",
                           param="raw")

        # After the unload and before the load, as Ollama's ValidateLegacyThinking (server/routes.go)
        enable_thinking = _thinking_setting(data, model_name, _request_think(data))

        # Get all model options
        options = get_model_full_options(model_name, rkllama.config.get_path("models"), options) 

        # The handler loads the model if needed: WorkerManager.load_and_begin_request loads it and marks it busy in
        # one step, so a waiting load of another model cannot unload it before this request starts

        if not system and not raw:
            system = _default_system(model_name) or system

        # DIRECTLY use the GenerateEndpointHandler instead of the process_ollama_generate_request wrapper
        from rkllama.api.server_utils import GenerateEndpointHandler
        # The handler answers in Ollama's format: on /v1 it converts to OpenAI's with this before its request log ends
        convert = (lambda answer: openai_answer(answer, stream, is_chat=False, include_usage=include_usage)) if is_openai_request else None
        return GenerateEndpointHandler.handle_request(
            model_name=model_name,
            prompt=prompt,
            system=system,
            stream=stream,
            format_spec=format_spec,
            options=options,
            enable_thinking=enable_thinking,
            images=images,
            raw=raw,
            api=OPENAI if is_openai_request else OLLAMA,
            convert=convert
        )
    except ApiError:
        raise   # answered by handle_api_error
    except Exception as e:
        if DEBUG_MODE:
            logger.exception(f"Error in generate_ollama: {str(e)}")
        raise ApiError(500, str(e)) from e


# Also update the chat endpoint for consistency
@app.route('/api/chat', methods=['POST'])
@app.route('/v1/chat/completions', methods=['POST'])
def chat_ollama():
    
    is_openai_request = request.path.startswith('/v1/chat/completions')
        
    try:
        data = _json_object_body()
        
        _require_model_name(data)
        _request_model_name(data.get('model'))

        # Also for .gguf, and before any load or unload (issue #84). Unlike Ollama, /v1/chat/completions ignores
        # the field (openai/openai.go, ChatCompletionRequest.KeepAlive): it cannot unload, because it needs messages
        zero_keep_alive = not is_openai_request and _keep_alive_is_zero(data)

        # Check if the model is GGFU to forward the request to the corresponding llama.cpp worker     
        if is_gguf_model(data.get('model')):
            return forward_request_to_llama_cpp_worker(request)
            
        if is_openai_request:
           if DEBUG_MODE:
              logger.debug(f"API OpenAI chat request data: {data}")
           # OpenAI requires messages: an array with at least one item (issue #114).
           # Checked before the conversion, which turns a missing list into []
           messages = data.get('messages')
           if not isinstance(messages, list) or not messages:
              raise ApiError(400, "Missing messages", type="invalid_request_error", param="messages")
           # As Ollama's Message (openai/openai.go): the reasoning of a message is a string or null,
           # whatever its role (issue #241)
           for message in messages:
              if isinstance(message, dict) and not isinstance(message.get('reasoning'), (str, type(None))):
                 raise ApiError(400, "reasoning must be a string", type="invalid_request_error", param="messages")
           think = _think_from_reasoning(data)
           include_usage = _include_usage(data)
           data = openai_to_ollama_chat_request(data)
           if think is not None:
              data['think'] = think
        
        model_name = data.get('model')
        messages = data.get('messages', [])
        system = data.get('system', '')
        stream = data.get('stream', True)
        tools = data.get('tools', None)
        
        # Remove possible namespace in model name. Ollama API allows namespace/model
        model_name = _request_model_name(model_name)

        # Extract format parameters - can be object or string
        format_spec = data.get('format')
        options = data.get('options', {})

        if DEBUG_MODE:
            logger.debug(f"API Ollama chat request data: {data}")
        
        # An unknown model is no unload: the load below answers its error
        if zero_keep_alive and _has_no_messages(data) and os.path.isdir(_model_dir(model_name)):
            return _unload_answer(model_name, is_chat=True)

        # After the unload and before the load, as Ollama's ValidateLegacyThinking (server/routes.go)
        enable_thinking = _thinking_setting(data, model_name, _request_think(data))

        # Get all model options
        options = get_model_full_options(model_name, rkllama.config.get_path("models"), options) 

        from rkllama.api.server_utils import ChatEndpointHandler
        # As Ollama: a request without messages only loads the model. Only /api: /v1 answered 400 above
        if _has_no_messages(data):
            return ChatEndpointHandler.handle_request(model_name=model_name, messages=None, options=options)

        # A system message replaces the default only at the start, but there also an empty one, as in Ollama
        # (server/routes.go, chatMessagesForRequest). The system field is an extension of rkllama
        default_system = ""
        if not system and messages[0].get('role') != 'system':
            default_system = _default_system(model_name)
            system = default_system or system

        system_contents = []
        filtered_messages = []
        
        for message in messages:
            if message.get('role') == 'system':
                # Don't add system message to filtered messages
                system_contents.append(message.get('content', ''))
            else:
                filtered_messages.append(message)
                # CHeck for images in user messages for multimodal
                if message.get('role') == 'user' and 'images' in message:
                    if 'images' not in data:
                        data['images'] = []
                    data['images'].extend(message['images'])
        
        # Review the images in messages
        images = data.get('images', None)

        if system_contents:
            system = _join_system(([default_system] if default_system else []) + system_contents)

        # Only use the extracted system message or explicit system parameter if provided
        if system_contents or system:
            messages = filtered_messages
            if DEBUG_MODE:
                logger.debug(f"Using system message: {system}")
        
        # The handler loads the model if needed: WorkerManager.load_and_begin_request loads it and marks it busy in
        # one step, so a waiting load of another model cannot unload it before this request starts

        # Process the request
        # The handler answers in Ollama's format: on /v1 it converts to OpenAI's with this before its request log ends
        convert = (lambda answer: openai_answer(answer, stream, is_chat=True, include_usage=include_usage)) if is_openai_request else None
        return ChatEndpointHandler.handle_request(
              model_name=model_name,
              messages=messages,
              system=system,
              stream=stream,
              format_spec=format_spec,
              options=options,
              tools=tools,
              enable_thinking=enable_thinking,
              images=images,
              api=OPENAI if is_openai_request else OLLAMA,
              convert=convert)

    except ApiError:
        raise   # answered by handle_api_error
    except Exception as e:
        logger.exception("Error in chat_ollama")
        raise ApiError(500, str(e)) from e


# Only include debug endpoint if in debug mode
if DEBUG_MODE:
    @app.route('/api/debug', methods=['POST'])
    def debug_streaming():
        """Endpoint to diagnose streaming issues"""
        data = request.get_json(force=True)
        stream_data = data.get('stream_data', '')
        
        issues = check_response_format(stream_data)
        
        if issues:
            return jsonify({
                "status": "error",
                "issues": issues,
                "recommendation": "Check server_utils.py implementation of streaming"
            }), 200
        else:
            return jsonify({
                "status": "ok",
                "message": "No issues found in the response format"
            }), 200

@app.route('/api/embeddings', methods=['POST'])
@app.route('/api/embed', methods=['POST'])
@app.route('/v1/embeddings', methods=['POST'])
def embeddings_ollama():
    
    is_openai_request = request.path.startswith('/v1/embeddings')
    is_legacy_request = request.path == '/api/embeddings'

    try:
        data = _json_object_body()

        _require_model_name(data)
        _request_model_name(data.get('model'))

        # Check if the model is GGFU to forward the request to the corresponding llama.cpp worker       
        if is_gguf_model(data.get('model')):
            return forward_request_to_llama_cpp_worker(request)
        
        if is_openai_request:
           if DEBUG_MODE:
              logger.debug(f"API OpenAI embedding request data: {data}")
        
        model_name = data.get('model')
        truncate = data.get('truncate', True)
        keep_alive = data.get('keep_alive', False)
        options = data.get('options', {})
        
        # Remove possible namespace in model name. Ollama API allows namespace/model
        model_name = _request_model_name(model_name)

        if DEBUG_MODE:
            logger.debug(f"API embedding request data: {data}")

        # Before the checks of the text, as in Ollama (issue #113). The legacy route reads neither field
        dimensions = 0 if is_legacy_request else _embed_dimensions(data)
        encoding_format = _embed_encoding_format(data) if is_openai_request else None

        # On /api a request without text only loads the model, as in Ollama (issue #89)
        input_text = _prompt_text(data) if is_legacy_request else _embed_text(data)
        if is_openai_request:
            # As Ollama's EmbeddingsMiddleware: "" is one empty text, no input at all is an error
            if input_text == "":
                input_text = [""]
            if not input_text:
                raise ApiError(400, "invalid input", type="invalid_request_error", param="input")

        # Get all model options
        options = get_model_full_options(model_name, rkllama.config.get_path("models"), options) 

        # The handler loads the model if needed: WorkerManager.load_and_begin_request loads it and marks it busy in
        # one step, so a waiting load of another model cannot unload it before this request starts

        # DIRECTLY use the EmbedEndpointHandler instead of the process_ollama_generate_request wrapper
        from rkllama.api.server_utils import EmbedEndpointHandler

        def to_openai(answer):
            # The handler answers in Ollama's format: on /v1 it converts a 200 to OpenAI's with this before its
            # request log ends
            response, code = answer
            return (handle_ollama_embedding_response(response, encoding_format) if code == 200 else response), code

        def to_legacy(answer):
            # As Ollama's EmbeddingsHandler: the legacy route answers only the one vector
            response, code = answer
            if code == 200:
                embeddings = json.loads(response.get_data())["embeddings"]
                response = jsonify({"embedding": embeddings[0] if embeddings else []})
            return response, code

        return EmbedEndpointHandler.handle_request(
            model_name=model_name,
            input_text=input_text,
            truncate=truncate,
            dimensions=dimensions,
            keep_alive=keep_alive,
            options=options,
            api=OPENAI if is_openai_request else OLLAMA,
            convert=to_openai if is_openai_request else to_legacy if is_legacy_request else None
        )
    except ApiError:
        raise   # answered by handle_api_error
    except Exception as e:
        if DEBUG_MODE:
            logger.exception(f"Error in embeddings_ollama: {str(e)}")
        raise ApiError(500, str(e)) from e


# Version endpoint for Ollama API compatibility
@app.route('/api/version', methods=['GET'])
def ollama_version():
    """Return a dummy version to be compatible with Ollama clients"""
    return jsonify({
        "version": "0.0.77"
    }), 200


@app.route('/v1/images/generations', methods=['POST'])
def generate_image_openai():
    
    try:
        data = request.get_json(force=True)
        
        # Supported OpenAI parameters by RKNN
        prompt = data.get('prompt')
        model_name = data.get('model', None)
        size = data.get('size', "512x512")        
        stream = data.get('stream', False)
        output_format = data.get('output_format', 'png')
        num_images = data.get('n', 1)
        response_format = data.get('response_format', 'b64_json')

        # Non supported OpenAI parameters by RKNN
        background = data.get('background', None)
        moderation = data.get('moderation', None)
        output_compression = data.get('output_compression', None)
        partial_images = data.get('partial_images', None)
        quality = data.get('quality', None)
        style = data.get('style', None)
        user = data.get('user', None)

        # Not OpenAI parameters, but used by rkllama
        seed = data.get('seed', random.randint(1, 99))
        num_inference_steps = data.get('num_inference_steps', 4)
        guidance_scale = data.get('guidance_scale', 7.5)
        
        
        # Remove possible namespace in model name. Ollama API allows namespace/model
        model_name = _request_model_name(model_name)

        
        if DEBUG_MODE:
            logger.debug(f"API OpenAI Generate Image request data: {data}")

        
        # All the model doesnt fit in RKNN memory. GO with regular process flow
        # Load model if needed
        #if not variables.worker_manager_rkllm.exists_model_loaded(model_name):    
        #    _, error = load_model(model_name, request_options=None)
        #    if error:
        #        return jsonify({"error": f"Failed to load model '{model_name}': {error}"}), 500
            
        # Process the request
        from rkllama.api.server_utils import GenerateImageEndpointHandler
        return GenerateImageEndpointHandler.handle_request(
              model_name=model_name,
              prompt=prompt,
              stream=stream,
              size=size,
              response_format=response_format,
              output_format=output_format,
              num_images=num_images,
              seed=seed,
              num_inference_steps=num_inference_steps,
              guidance_scale=guidance_scale)

    except ApiError:
        raise
    except Exception as e:
        logger.exception("Error in generate_image_openai")
        return jsonify({"error": str(e)}), 500


# Default route
@app.route('/files/<model_name>/images/<file_name>', methods=['GET'])
def get_generated_image(model_name, file_name):
    
    # Get the model directory
    model_dir = _model_dir(model_name)

    # Get the file path
    file_path = os.path.join(model_dir, "images", file_name)

    # Not a regular file in the images dir (missing, a directory, "." / "..", a NUL byte or a
    # too-long name): send_file would raise, a 500 (issue #135). isfile never raises for these.
    if not os.path.isfile(file_path):
        raise ApiError(404, "Image not found", type="invalid_request_error")

    # Return File as attachment
    return send_file(file_path, as_attachment=True)


@app.route('/v1/audio/speech', methods=['POST'])
def generate_speech_openai():
    
    try:
        data = request.get_json(force=True)
        
        # Supported OpenAI parameters by RKNN
        input = data.get('input')
        model_name = data.get('model', None)
        voice = data.get('voice', None)        
        response_format = data.get('response_format', 'mp3')
        stream_format = data.get('stream_format', 'audio')
        speed = data.get('speed', None)
        
        # Non supported OpenAI parameters
        instructions = data.get('instructions', None)

        # Remove possible namespace in model name. Ollama API allows namespace/model
        model_name = _request_model_name(model_name)

        if DEBUG_MODE:
            logger.debug(f"API OpenAI Generate Speech request data: {data}")


        # Load the model, or load it again when its worker died (issue #25). The busy mark
        # keeps it loaded until the answer is ready
        from rkllama.api.server_utils import load_and_begin_request_or_error
        load_and_begin_request_or_error(model_name)
        try:
            # Process the request
            from rkllama.api.server_utils import GenerateSpeechEndpointHandler
            return GenerateSpeechEndpointHandler.handle_request(
                  model_name=model_name,
                  input=input,
                  voice=voice,
                  response_format=response_format,
                  stream_format=stream_format,
                  speed=speed)
        finally:
            variables.worker_manager_rkllm.end_request(model_name)

    except ApiError:
        raise
    except Exception as e:
        logger.exception("Error in generate_speech_openai")
        return jsonify({"error": str(e)}), 500


@app.route('/v1/audio/transcriptions', methods=['POST'])
def generate_transcriptions_openai():
    
    try:
        form = request.form

        # CHeck the file uploaded file
        if "file" not in request.files:
            return jsonify({"error": "file field missing"}), 400
        
        # Supported OpenAI parameters by RKNN
        file = request.files["file"]
        model_name = form.get('model', None)
        language = form.get('language', None)        
        response_format = form.get('response_format', 'text')
        stream = form.get('stream', False)
        
        # Non supported OpenAI parameters 
        chunking_strategy = form.get('chunking_strategy', None)
        known_speaker_names = form.get('known_speaker_names', None)
        known_speaker_references = form.get('known_speaker_references', None)
        prompt = form.get('prompt', None)
        temperature = form.get('temperature', None)
        timestamp_granularities = form.get('timestamp_granularities', None)

        # Remove possible namespace in model name. Ollama API allows namespace/model
        model_name = _request_model_name(model_name)

        # Format bool values
        stream = strtobool(stream) if bool(stream) else False # Disabled by default

        # Change the type of the input file to bytes
        file = file.read()

        if DEBUG_MODE:
            logger.debug(f"API OpenAI Generate Transcription request data: {form}")

        # Load the model, or load it again when its worker died (issue #25). The busy mark
        # keeps it loaded until the answer is ready
        from rkllama.api.server_utils import load_and_begin_request_or_error
        load_and_begin_request_or_error(model_name)
        try:
            # Process the request
            from rkllama.api.server_utils import GenerateTranscriptionsEndpointHandler
            return GenerateTranscriptionsEndpointHandler.handle_request(
                  model_name=model_name,
                  file=file,
                  language=language,
                  response_format=response_format,
                  stream=stream)
        finally:
            variables.worker_manager_rkllm.end_request(model_name)

    except ApiError:
        raise
    except Exception as e:
        logger.exception("Error in generate_transcriptions_openai")
        return jsonify({"error": str(e)}), 500


@app.route('/v1/audio/translations', methods=['POST'])
def generate_translations_openai():
    
    try:
        form = request.form

        # CHeck the file uploaded file
        if "file" not in request.files:
            return jsonify({"error": "file field missing"}), 400
        
        # Supported OpenAI parameters by RKNN
        file = request.files["file"]
        model_name = form.get('model', None)
        language = form.get('language', None)        
        response_format = form.get('response_format', 'text')
        
        # Non supported OpenAI parameters 
        prompt = form.get('prompt', None)
        temperature = form.get('temperature', None)
        
        # Remove possible namespace in model name. Ollama API allows namespace/model
        model_name = _request_model_name(model_name)

        if DEBUG_MODE:
            logger.debug(f"API OpenAI Generate Transcription request data: {form}")

        # Load the model, or load it again when its worker died (issue #25). The busy mark
        # keeps it loaded until the answer is ready
        from rkllama.api.server_utils import load_and_begin_request_or_error
        load_and_begin_request_or_error(model_name)
        try:
            # Process the request
            from rkllama.api.server_utils import GenerateTranslationsEndpointHandler
            return GenerateTranslationsEndpointHandler.handle_request(
                  model_name=model_name,
                  file=file,
                  language=language,
                  response_format=response_format)
        finally:
            variables.worker_manager_rkllm.end_request(model_name)

    except ApiError:
        raise
    except Exception as e:
        logger.exception("Error in generate_translations_openai")
        return jsonify({"error": str(e)}), 500



def _generate_to_openai_chat(data):
    # The converter does not read prompt, so the prompt becomes one user message (issue #72)
    message = {"role": "user", "content": data.get("prompt")}
    if data.get("images"):
        message["images"] = data["images"]
    return ollama_to_openai_chat(dict(data, messages=[message], tools=None))


def _embed_text(data):
    # As Ollama: /api/embed and /v1/embeddings read only "input", a text or a list of texts, no token
    # ids (issue #83).
    # Unlike Ollama, no objects with text, image or audio
    text = data.get("input")
    texts = text if isinstance(text, list) else [text]
    if text is not None and not all(isinstance(item, str) for item in texts):
        raise ApiError(400, "invalid input type", type="invalid_request_error", param="input")
    return text


def _is_raw(data):
    # As Ollama (api/types.go, GenerateRequest.Raw is a bool): missing and null are false
    raw = data.get("raw")
    if raw is not None and not isinstance(raw, bool):
        raise ApiError(400, "raw must be a boolean", type="invalid_request_error", param="raw")
    return bool(raw)


def _prompt_text(data):
    # As Ollama: the prompt of /api/generate, /v1/completions and the legacy /api/embeddings is one text
    text = data.get("prompt")
    if text is not None and not isinstance(text, str):
        raise ApiError(400, "prompt must be a string", type="invalid_request_error", param="prompt")
    return text


def _embed_dimensions(data):
    # As Ollama (api/types.go, EmbedRequest.Dimensions is an int): missing and null are 0, the full vector
    dimensions = data.get("dimensions")
    if dimensions is None:
        return 0
    if type(dimensions) is not int:     # isinstance would accept a bool
        raise ApiError(400, "dimensions must be an integer", type="invalid_request_error", param="dimensions")
    return dimensions


def _embed_encoding_format(data):
    # As Ollama (middleware/openai.go, EmbeddingsMiddleware): any letter case, and "" is the default
    encoding_format = data.get("encoding_format")
    if encoding_format is None:
        return "float"
    if not isinstance(encoding_format, str):
        raise ApiError(400, "encoding_format must be a string", type="invalid_request_error", param="encoding_format")
    if encoding_format.lower() not in ("", "float", "base64"):
        raise ApiError(400, f"Invalid value for 'encoding_format' = {encoding_format}. "
                            "Supported values: ['float', 'base64'].",
                       type="invalid_request_error", param="encoding_format")
    return encoding_format.lower() or "float"


def _embed_to_openai(data):
    return {"model": data.get("model"), "input": _embed_text(data)}


def _legacy_embed_to_openai(data):
    return {"model": data.get("model"), "input": _prompt_text(data)}


def _openai_to_ollama_stream(lines, reshape=lambda chunk: chunk):
    # The converter keeps the state of one stream (tool calls, done line): one per call
    converter = OpenAIToOllamaStreamConverter()
    for line in lines:
        for chunk in converter.process_line(line):
            yield json.dumps(reshape(chunk))


@dataclass(frozen=True)
class GgufAdapter:
    """How one route talks to the OpenAI endpoints of llama-server. The defaults pass
    every body and line through, as /v1 needs it. Errors of llama-server never reach an adapter:
    the proxy answers them."""
    upstream_path: str
    # Client body -> llama-server body. Runs before the model loads, so it can raise a 400
    request: Callable = lambda data: data
    # (llama-server JSON, model name) -> client JSON
    answer: Callable = lambda content, model_name: content
    # llama-server lines -> client lines, both without the newline. Called once per stream.
    # None: the route ignores "stream", and request must drop it from the body
    stream: Optional[Callable] = lambda lines: lines
    # Client body -> whether the request has no text and only loads the model. Runs before the model
    # loads, so it can raise a 400. request does not run for such a body
    is_empty: Callable = lambda data: False
    # (model name, client body) -> client answer for such a request
    empty: Optional[Callable] = None


def _completions_is_empty(data):
    if not _has_no_prompt(data):
        return False
    # Answers 400 before the load. llama-server checks the field of a request that it gets
    _include_usage(data)
    return True


def _completions_load_answer(model_name, data):
    stream = data.get("stream", False)
    answer = openai_answer((jsonify(ollama_empty_answer(model_name, "load")), 200), stream, is_chat=False,
                           include_usage=_include_usage(data))
    return answer if stream else answer[0]


# The key is the path of the client request. The converters stand inside a def or a lambda, so their
# names are looked up per call: the tests replace them in this module after the import
GGUF_ADAPTERS = {
    "/api/chat": GgufAdapter(
        "/v1/chat/completions",
        request=lambda data: ollama_to_openai_chat(data),
        answer=lambda content, model_name: openai_to_ollama_response(content),
        stream=_openai_to_ollama_stream,
        is_empty=_has_no_messages,
        empty=lambda model_name, data: ollama_empty_answer(model_name, "load", is_chat=True),
    ),
    "/api/generate": GgufAdapter(
        "/v1/chat/completions",
        request=_generate_to_openai_chat,
        answer=lambda content, model_name: ollama_chat_to_generate(openai_to_ollama_response(content)),
        stream=lambda lines: _openai_to_ollama_stream(lines, ollama_chat_to_generate),
        is_empty=_has_no_prompt,
        empty=lambda model_name, data: ollama_empty_answer(model_name, "load"),
    ),
    "/api/embed": GgufAdapter(
        "/v1/embeddings",
        request=_embed_to_openai,
        answer=lambda content, model_name: openai_embeddings_to_ollama(content, model_name, legacy=False),
        stream=None,  # Ollama does not stream embeddings
        is_empty=lambda data: not _embed_text(data),
        empty=lambda model_name, data: {"model": model_name, "embeddings": []},
    ),
    "/api/embeddings": GgufAdapter(
        "/v1/embeddings",
        request=_legacy_embed_to_openai,
        answer=lambda content, model_name: openai_embeddings_to_ollama(content, model_name, legacy=True),
        stream=None,
        is_empty=lambda data: not _prompt_text(data),
        empty=lambda model_name, data: {"embedding": []},
    ),
    "/v1/chat/completions": GgufAdapter("/v1/chat/completions"),
    "/v1/completions": GgufAdapter(
        "/v1/completions",
        is_empty=_completions_is_empty,
        empty=_completions_load_answer,
    ),
    "/v1/embeddings": GgufAdapter("/v1/embeddings"),
}


def _llama_server_error_message(text):
    """The message of a llama-server error, ``{"error": {"message": ...}}`` or ``{"error": "..."}``.
    An error without a message: the text itself. None: the text is not such an error."""
    try:
        body = json.loads(text)
    except ValueError:
        return None
    error = body.get("error") if isinstance(body, dict) else None
    if not error:
        return None
    message = error.get("message") if isinstance(error, dict) else error
    return message if message and isinstance(message, str) else text


def _llama_server_api_error(response, model_name):
    """The ApiError for an HTTP error answer of llama-server, with its status. The type is that of
    Ollama for the status (docs/specs/ollama-v0.40.21/openai/openai.go, NewError). The client gets
    only the message, so the log keeps the whole body."""
    status = response.status_code
    body = response.content.decode("utf-8", errors="replace")
    logger.error(f"llama-server answered HTTP {status} for model '{model_name}': {body}")
    message = _llama_server_error_message(body) or body.strip() or f"llama-server answered HTTP {status} without a message"
    error_type = {400: "invalid_request_error", 404: "not_found_error"}.get(status, "api_error")
    return ApiError(status, message, type=error_type)


class LlamaServerStreamError(Exception):
    """llama-server ended a running stream with an error, whose message this is."""


# Route GGUF models for llama.cpp worker
def forward_request_to_llama_cpp_worker(request):
    """
    Route to llama.cpp worker for inference for GGUF models

    Args:
        request (flask.Request): Client request; its path selects the adapter in GGUF_ADAPTERS
    """

    # Check if llama.cpp directory exists defined
    if not rkllama.config.get_path("llamacpp"):
        logger.exception("llama-server bin directory not exists defined")
        raise ApiError(404, "Missing llama-server. Must set with the flag --llamacpp when start the rkllama_server",
                       type="server_error")  # type and status: issue #104
    
    # Get the data of the request
    data = request.get_json(force=True)
    model_name = data.get('model')
    adapter = GGUF_ADAPTERS[request.path]
    stream = data.get("stream", False) if adapter.stream else False

    empty = adapter.is_empty(data)
    if empty and request.path in ("/api/generate", "/api/chat") and _keep_alive_is_zero(data):
        return _unload_answer(model_name, is_chat=request.path == "/api/chat")
 
    # Llama.cpp require OpenAI format. The adapter can answer 400 here, before the load
    if DEBUG_MODE:
        logger.debug(f"API {request.path} received with request data: {data}")
    if not empty:
        data = adapter.request(data)

    # Set the real gguf model name for llama.cpp
    gguf_full_path = Path(get_gguf_model_path(model_name))
    data['model'] =  gguf_full_path.name

    # Load the model if needed and keep it busy until the proxied response is done, in one
    # step, so a load of another model cannot unload it before or during the answer. A failed
    # load raises ApiError (answered by handle_api_error) and marks nothing busy, so it stays
    # outside the try below
    from rkllama.api.server_utils import load_and_begin_request_or_error, UNEXPECTED_STREAM_ERROR_MESSAGE
    from rkllama.api.format_utils import ollama_stream_error_to_openai, OPENAI_STREAM_DONE
    load_and_begin_request_or_error(model_name)
    released_by_stream = False

    # Everything after the busy mark sits inside the try, so the finally releases it
    # on every path (issue #57)
    try:
        # The model can be unloaded right after the busy mark (shutdown, the dead-worker reap and
        # an API unload that waited max_seconds_waiting_worker_response ignore the busy count)
        worker = variables.worker_manager_rkllm.workers.get(model_name)
        if worker is None:
            raise ApiError(500, f"Model '{model_name}' is not loaded (it may have been unloaded meanwhile). Try again.")

        # As Ollama: a request without text only loads the model
        if empty:
            return adapter.empty(model_name, data), 200

        # Make the request for llama.cpp
        proxy_route_url = f"http://localhost:{worker.worker_model_info.llama_cpp_port}{adapter.upstream_path}"
        logger.debug(f"Routing request to llama.cpp whith this URL: {proxy_route_url} with this data:\n{data}")

        # Updating last call info for the model to prevent expiration
        variables.worker_manager_rkllm.update_last_call_for_model(model_name)

        # Set the header for the llama-server call
        headers = {
            "Authorization": f"Bearer NOT_IN_USE",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }
     
        # Make the call to llama-server. Also for a stream it runs before the Response exists, so
        # an error up to here answers its HTTP status and not an empty 200 stream (issue #73)
        response = requests.post(
            proxy_route_url,
            json=data,
            headers=headers,
            timeout=120,
            stream=stream
        )

        # An error answer (issue #105) and a complete answer end here; a started stream ends below
        if response.status_code >= 400 or not stream:
            with response:
                if response.status_code >= 400:
                    raise _llama_server_api_error(response, model_name)

                content = response.content
                content = content.decode("utf-8")
                content = json.loads(content)
                logger.debug(f"Llama.cpp original response: {content}")
                content = adapter.answer(content, model_name)
                logger.debug("Llama.cpp answer to the client: %s", content)

                # Return the complete response 
                return content, response.status_code

        openai = protocol_of(request.path) == OPENAI

        # The lines returned by llama.cpp
        def upstream_lines():
            for line in response.iter_lines():
                # Updating expiration date for the model during token generation to prevent expiration
                variables.worker_manager_rkllm.update_expiration_date_for_model(model_name)
                line = line.decode("utf-8")
                # llama-server ends a failed stream with the event data: {"error": {...}}. The text
                # test skips the JSON parsing of nearly all other lines
                if line.startswith("data:") and '"error"' in line:
                    message = _llama_server_error_message(line[len("data:"):].strip())
                    if message is not None:
                        logger.error(f"llama-server ended the stream of model '{model_name}' with an error: {line}")
                        raise LlamaServerStreamError(message)
                yield line

        def error_frame(message):
            # As Ollama: an error line on /api, an error event and [DONE] on /v1 (writeMidStreamError)
            error = {"error": message}
            if openai:
                return f"data: {json.dumps(ollama_stream_error_to_openai(error))}\n\n{OPENAI_STREAM_DONE}"
            return f"{json.dumps(error)}\n"

        def generate_and_release():
            try:
                with response:
                    # Return the lines to the client of the request
                    for line in adapter.stream(upstream_lines()):
                        logger.debug(f"Llama.cpp stream line to the client: {line}")
                        yield f"{line}\n"
            except LlamaServerStreamError as e:
                yield error_frame(str(e))
            except Exception:
                logger.exception(f"The llama-server stream of model '{model_name}' failed")
                # Fixed text: the exception text can hold server details (issue #160)
                yield error_frame(UNEXPECTED_STREAM_ERROR_MESSAGE)
            finally:
                variables.worker_manager_rkllm.end_request(model_name)

        released_by_stream = True
        return Response(stream_with_context(generate_and_release()),
                        mimetype="text/event-stream" if openai else "application/x-ndjson")

    except ApiError:
        raise   # answered by handle_api_error
    except Exception as e:
        logger.exception(f"Error routing to llama-server for model '{model_name}': {e}")
        raise ApiError(500, str(e)) from e
    finally:
        if not released_by_stream:
            variables.worker_manager_rkllm.end_request(model_name)


# Default route
@app.route('/', methods=['GET'])
def default_route():
    # Ollama answers GET / with this text and HEAD / with status 200 and no body
    # (server/routes.go); Flask adds HEAD to this GET route
    return Response("Ollama is running", status=200, mimetype="text/plain")

# Launch function
def main():
    # Define the arguments for the launch function
    parser = argparse.ArgumentParser(description="RKLLM server initialization with configurable options.")
    parser.add_argument('--processor', type=str, help="Processor: rk3588/rk3576.")
    parser.add_argument('--port', type=str, help="Port for the server")
    parser.add_argument('--debug', action='store_true', help="Enable debug mode")
    parser.add_argument('--models', type=str, help="Path where models will be loaded from")
    parser.add_argument('--llamacpp', type=str, help="Path where llama-server executable exists")
    args = parser.parse_args()

    # Load arguments into the config
    rkllama.config.load_args(args)

    # Validate directories for running
    rkllama.config.validate()
    
    # Set debug mode if specified in config - using the improved method
    global DEBUG_MODE
    DEBUG_MODE = rkllama.config.is_debug_mode()
    if DEBUG_MODE:
        logger.setLevel(logging.DEBUG)
        print_color("Debug mode enabled", "yellow")
        rkllama.config.display()
        os.environ["RKLLAMA_DEBUG"] = "1"  # Explicitly set for subprocess consistency
  
    # Get port from config
    port = rkllama.config.get("server", "port", "8080")

    # Check the processor
    processor = rkllama.config.get("platform", "processor", None)
    if not processor:
        print_color("Error: processor not configured", "red")
        sys.exit(1)
    else:
        if processor not in ["rk3588", "rk3576"]:
            print_color("Error: Invalid processor. Please enter rk3588 or rk3576.", "red")
            sys.exit(1)
        if os.getuid() == 0:
            print_color(f"Setting the frequency for the {processor} platform...", "cyan")
            library_path = importlib.resources.files("rkllama.lib") / f"fix_freq_{processor}.sh"
            #library_path = os.path.join(rkllama.config.get_path("lib"), f"fix_freq_{processor}.sh")

            # Pass debug flag as parameter to the shell script
            debug_param = "1" if DEBUG_MODE else "0"
            command = f"bash {library_path} {debug_param}"
            subprocess.run(command, shell=True)

    # Set the resource limits
    if os.getuid() == 0:
        resource.setrlimit(resource.RLIMIT_NOFILE, (102400, 102400))

    # Start the API server with the chosen port
    print_color(f"Start the API at http://localhost:{port}", "blue")

    # rkllama's debug flag only raises log verbosity. Flask's own debug mode stays off: it adds the
    # Werkzeug interactive debugger (runs code for anyone holding the PIN printed in the log) and
    # the auto-reloader (a second server process with its own WorkerManager) to an API without auth.
    app.run(host=rkllama.config.get("server", "host", "0.0.0.0"), port=int(port), threaded=True, debug=False)

if __name__ == "__main__":
    main()
