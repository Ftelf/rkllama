import contextlib
import contextvars
import errno
import sys, os, subprocess, resource, argparse, shutil, time, requests, json, datetime, logging
import functools
import math
import re
import socket
import threading
from huggingface_hub import hf_hub_url, HfApi, HfFileSystem
from huggingface_hub.utils import build_hf_headers
from flask import Flask, request, jsonify, Response, stream_with_context, send_file
from flask_cors import CORS
from urllib3.exceptions import ProtocolError, ReadTimeoutError
from pathlib import Path
from dataclasses import dataclass
from typing import Callable, Optional
import random

from rkllama.api.classes import *
from rkllama.api.rkllm import *
import rkllama.api.variables as variables
from rkllama.api.format_utils import strtobool, _strict_json_loads, openai_to_ollama_chat_request, openai_to_ollama_generate_request, ollama_to_openai_chat, openai_to_ollama_response, OpenAIToOllamaStreamConverter, ToolCallArgumentsError, openai_answer, handle_ollama_embedding_response, ollama_chat_to_generate, ollama_empty_answer, openai_embeddings_to_ollama
from rkllama.api.json_schema import check_schema
from rkllama.api.model_utils import (
    extract_model_details, 
    read_modelfile, get_property_modelfile, check_options, get_model_full_options, NUMBER_OPTIONS, modelfile_context_length, modelfile_value_error, find_model_file, is_rkllm_model, is_gguf_model, get_gguf_model_path, get_encoder_model_path, leaves_model_dir, rkllm_file,
    unparsed_modelfile_lines, get_rknn_onnx_files_from_model, model_digest, file_sha256, image_model_size
)
from rkllama.api.parsers import derived_parser_name
from rkllama.api.worker import ModelSlotsBusy, WorkerManager
from rkllama.api.errors import ApiError, WorkerDeadError, protocol_of, error_body, OLLAMA, OPENAI, INTERNAL_ERROR_MESSAGE
from rkllama.api.request_log import RequestTrace, traced_stream, FINISHED, CLIENT_GONE, TIMED_OUT, WORKER_DEAD, ERROR

import rkllama.config

DEBUG_MODE = rkllama.config.is_debug_mode()

logs_dir = rkllama.config.get_path("logs")
os.makedirs(logs_dir, exist_ok=True)

logging_level = logging.DEBUG if DEBUG_MODE else logging.INFO
logging.basicConfig(
    level=logging_level,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(logs_dir, "rkllama_server.log"))
    ]
)
# At DEBUG, urllib3 logs the query of each request, and the query of a signed download address is a credential
logging.getLogger("urllib3").setLevel(logging.INFO)
logger = logging.getLogger("rkllama.server")

def print_color(message, color):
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


variables.worker_manager_rkllm = WorkerManager()


def _model_dir(model_name):
    """The directory of a model in the models directory. Raises ApiError 400, before any filesystem
    access, if the name is not one directory name, so a model name cannot lead out of the models
    directory. A namespace is refused too: remove it first (_request_model_name). The check reads
    only the name, so the model directory can be a symlink to another place.

    A NUL byte, more than 255 bytes (NAME_MAX on Linux) and text that os.fsencode cannot encode are
    refused, because some filesystem calls raise an exception on them. The other control characters are
    refused, because a log line has the name unescaped."""
    if (not isinstance(model_name, str) or model_name in ("", ".", "..") or "/" in model_name
            or re.search(r"[\x00-\x1f\x7f-\x9f]", model_name)):
        raise ApiError(400, "Invalid model name", type="invalid_request_error", param="model")
    try:
        name_bytes = len(os.fsencode(model_name))
    except UnicodeEncodeError as e:
        raise ApiError(400, "Invalid model name", type="invalid_request_error", param="model") from e
    if name_bytes > 255:
        raise ApiError(400, "Invalid model name", type="invalid_request_error", param="model")
    return os.path.join(rkllama.config.get_path("models"), model_name)


_requested_name = contextvars.ContextVar("requested_name", default=None)


def _model_not_found(model_name):
    """The error has the name as the client sent it (Ollama server/routes.go, DeleteHandler)."""
    return ApiError(404, f"model '{_requested_name.get() or model_name}' not found", type="not_found_error")


def _model_file_not_found(model_name):
    return ApiError(404, f"Model file not found in '{model_name}' directory", type="not_found_error")


def _model_or_name(data):
    """The model name of a request body: `model`, or `name` (deprecated in Ollama api/types.go,
    CreateRequest, ShowRequest, PullRequest and DeleteRequest) if `model` is missing, null or empty. Raises
    ApiError 400 if the result is not a string or is empty."""
    model = data.get('model')
    if model in (None, ""):
        model = data.get('name')
    if not isinstance(model, str) or not model:
        raise ApiError(400, "Missing model name", type="invalid_request_error", param="model")
    return model


def _request_model_name(name, write=False):
    """The model name of a request without the default namespace "library/", in any letter case (Ollama
    types/model/name.go, DefaultName and EqualFold). Raises ApiError 400 if _model_dir refuses the model
    or the namespace. With another namespace it is a model that rkllama cannot have: ApiError 404, or
    400 if the request writes the model (``write``)."""
    _requested_name.set(name)
    namespace, sep, model = name.rpartition("/") if isinstance(name, str) else ("", "", name)
    _model_dir(model)
    if sep:
        _model_dir(namespace)
        if namespace.lower() != "library":
            raise (ApiError(400, "Invalid model name", type="invalid_request_error", param="model") if write
                   else _model_not_found(name))
    return model


def _modelfile_system(modelfile_content):
    return read_modelfile(modelfile_content).get("SYSTEM", "")


def _default_system(model_name):
    modelfile_path = os.path.join(_model_dir(model_name), "Modelfile")
    if not os.path.isfile(modelfile_path):
        return ""
    with open(modelfile_path, "r") as f:
        return _modelfile_system(f.read())


def _join_system(contents):
    """Join the system prompts of a chat to one, because a chat template can refuse a system message
    that is not the first message (Qwen3.5 does). Each one is a text or a list of texts. Empty ones are left
    out."""
    texts = [text for content in contents for text in (content if isinstance(content, list) else [content])]
    return "\n\n".join(text for text in texts if text)


def _fits_modelfile(value):
    """Whether _default_modelfile can hold the value: it puts it between double quotes on one line."""
    return (isinstance(value, str) and bool(value.strip()) and value.isprintable()
            and '"' not in value and "\\" not in value)


def _default_modelfile(huggingface_path, From):
    return f"""
FROM="{From}"

HUGGINGFACE_PATH="{huggingface_path}"

SYSTEM=""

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


def _write_modelfile_part(model_dir, text):
    """Write the text of a Modelfile to a temporary file in the model folder and return its path. If the
    write fails, the temporary file is removed."""
    # A unique name, because two requests can write the Modelfile of the same model at the same time
    part = os.path.join(model_dir, f"{os.urandom(8).hex()}.Modelfile.part")
    try:
        with open(part, "w") as f:
            f.write(text)
    except Exception:
        Path(part).unlink(missing_ok=True)
        raise
    return part


def _write_modelfile(model_dir, text):
    """Replace the Modelfile, or leave it unchanged if this fails."""
    part = _write_modelfile_part(model_dir, text)
    try:
        os.replace(part, os.path.join(model_dir, "Modelfile"))
    except Exception:
        Path(part).unlink(missing_ok=True)
        raise


def create_modelfile(huggingface_path, From, model_name):
    model_dir = os.path.join(rkllama.config.get_path("models"), model_name)
    os.makedirs(model_dir, exist_ok=True)
    _write_modelfile(model_dir, _default_modelfile(huggingface_path, From))


def _warn_unparsed_lines(model_name, modelfile):
    lines = unparsed_modelfile_lines(modelfile)
    if lines:
        # Only the numbers, because the text of a line can be private
        logger.warning(f"Modelfile of model {model_name!r}: skipped the lines that do not parse: "
                       f"{', '.join(map(str, lines))}")


def load_model(model_name, huggingface_path=None, From=None, request_options=None, loaded_by=None):

    if loaded_by is None:
        try:
            from flask import request as flask_request
            loaded_by = flask_request.headers.get("X-Loaded-By") or flask_request.headers.get("User-Agent", "unknown")
        except RuntimeError:
            loaded_by = "internal"

    model_dir = os.path.join(rkllama.config.get_path("models"), model_name)
    
    if not os.path.isdir(model_dir):
        raise _model_not_found(model_name)
    
    model_path = None
    if is_rkllm_model(model_name):
        if not os.path.exists(os.path.join(model_dir, "Modelfile")) and (huggingface_path is None and From is None):
            return None, f"Modelfile not found in '{model_name}' directory."
        elif huggingface_path is not None and From is not None:
            if not rkllm_file(model_dir, From):
                return None, f"No .rkllm file '{From}' in '{model_name}' directory."
            create_modelfile(huggingface_path=huggingface_path, From=From, model_name=model_name)
            time.sleep(0.1)

        modelfile_path = os.path.join(model_dir, "Modelfile")
        if os.path.isfile(modelfile_path):
            with open(modelfile_path, "r") as f:
                _warn_unparsed_lines(model_name, f.read())

        from_value = get_property_modelfile(model_name, "FROM", rkllama.config.get_path("models"))
        huggingface_path = get_property_modelfile(model_name, "HUGGINGFACE_PATH", rkllama.config.get_path("models"))
        
        print_color(f"FROM: {from_value}\nHuggingFace Path: {huggingface_path}", "green")
        
        if not from_value or not huggingface_path:
            return None, "FROM or HUGGINGFACE_PATH not defined in Modelfile."

        model_path = rkllm_file(model_dir, from_value)
        if not model_path:
            return None, f"No .rkllm file '{from_value}' in '{model_name}' directory."

    elif is_gguf_model(model_name):
        model_path = get_gguf_model_path(model_name)

    elif not get_rknn_onnx_files_from_model(model_dir):
        raise _model_file_not_found(model_name)

    # Only the .rkllm worker reads the options
    if not request_options and is_rkllm_model(model_name):
        request_options = get_model_full_options(model_name, rkllama.config.get_path("models"), request_options)

    model_loaded = variables.worker_manager_rkllm.add_worker(model_name, model_path, model_dir, options=request_options, loaded_by=loaded_by)

    if not model_loaded:
        return None, f"Unexpected Error loading the model {model_name} into memory. Check the file .rkllm is not corrupted, properties in Modelfile (like Context Length allowed by the model) and resources available in the server"
    else:
        return None, None

variables.worker_manager_rkllm.set_model_loader(lambda model_name, options: load_model(model_name, request_options=options)[1])

def unload_model(model_name):
    """Unload a model after its running loads and requests end, or after a time limit
    (WorkerManager.unload_when_idle). Caller must hold no busy mark on this model, because the wait
    includes it."""
    variables.worker_manager_rkllm.unload_when_idle(model_name, reason="api")


def _delete_model(model_name):
    model_path = _model_dir(model_name)
    if not os.path.lexists(model_path):
        raise _model_not_found(model_name)

    if DEBUG_MODE:
        logger.debug(f"Unloading model '{model_name}' before deletion, if it is loaded or loading")
    unload_model(model_name)

    if DEBUG_MODE:
        logger.debug(f"Deleting model directory: {model_path}")
    try:
        if os.path.islink(model_path):
            os.unlink(model_path)
        else:
            shutil.rmtree(model_path)
    except Exception as e:
        logger.exception(f"Failed to delete model '{model_name}'")
        raise ApiError(500, "Failed to delete model; details are in the rkllama server log") from e
    return jsonify({"message": "The model has been successfully deleted!"}), 200


def _allowed_origins(configured):
    """A pattern for the default origins of Ollama (envconfig/config.go, AllowedOrigins) and the ones of the
    key, a text with commas. `*` stands for any text. As in gin-contrib/cors, only an entry without `*` is
    lowercased (config.go, newCors)."""
    origins = [f"{scheme}://{host}{port}" for scheme in ("http", "https")
               for host in ("localhost", "127.0.0.1", "0.0.0.0") for port in ("", ":*")]
    origins += ["app://*", "file://*", "tauri://*", "vscode-webview://*", "vscode-file://*"]
    origins += [origin if "*" in origin else origin.lower() for origin in map(str.strip, configured.split(","))]
    return re.compile("(?:" + "|".join(re.escape(origin).replace(r"\*", ".*") for origin in origins) + r")\Z")


ALLOWED_ORIGINS = _allowed_origins(rkllama.config.get("server", "origins"))

app = Flask(__name__)
# A compiled pattern, because flask-cors sends each origin that is a plain string to a client without an Origin
CORS(app, origins=ALLOWED_ORIGINS)


@app.before_request
def refuse_foreign_origin():
    """The rules of gin-contrib/cors (config.go, applyCors), which Ollama uses for each route."""
    origin = request.headers.get("Origin")
    # Not request.host: it is empty for a host name with an underscore
    host = request.headers.get("Host")
    if origin and origin not in (f"http://{host}", f"https://{host}") and not ALLOWED_ORIGINS.match(origin):
        logger.warning(f"Refused {request.method} {request.path!r}: the key origins in [server] does not allow "
                       f"the origin {origin!r}")
        raise ApiError(403, "This origin is not allowed. To allow it, add it to the key origins in [server]")


def handle_api_error(e):
    response = jsonify(error_body(protocol_of(request.path), e))
    for name, value in (e.headers or {}).items():
        response.headers[name] = value
    return response, e.status


app.register_error_handler(ApiError, handle_api_error)


def _error_type(status):
    """The type of an OpenAI error for a status (Ollama openai/openai.go, NewError)."""
    return {400: "invalid_request_error", 404: "not_found_error"}.get(status, "api_error")


def _unexpected_error_is_500(route):
    """Answer 500 with a fixed text for an exception that is not an ApiError, and log its traceback. A 4xx
    HTTPException of Werkzeug keeps its status and its text, for example 413 for a form field that is too
    large (werkzeug/exceptions.py, RequestEntityTooLarge)."""
    @functools.wraps(route)
    def wrapper(*args, **kwargs):
        try:
            return route(*args, **kwargs)
        except ApiError:
            raise
        except Exception as e:
            status, description = getattr(e, "code", None), getattr(e, "description", None)
            if isinstance(status, int) and 400 <= status < 500 and isinstance(description, str):
                raise ApiError(status, description, type=_error_type(status)) from e
            logger.exception(f"Error in {route.__name__}")
            raise ApiError(500, INTERNAL_ERROR_MESSAGE) from e
    return wrapper


@app.route('/models', methods=['GET'])
def list_models():
    models_dir = rkllama.config.get_path("models")
    
    if not os.path.exists(models_dir):
        logger.error(f"The models directory {models_dir} is not found.")
        raise ApiError(500, "The models directory is not found.")

    model_dirs = []
    for subdir in os.listdir(models_dir):
        subdir_path = os.path.join(models_dir, subdir)
        if os.path.isdir(subdir_path):
            for file in os.listdir(subdir_path):
                if file.endswith(".rkllm") or file.endswith(".gguf"):
                    model_dirs.append(subdir)
                    break

    return jsonify({"models": model_dirs}), 200

@app.route('/rm', methods=['DELETE'])
def rm_model():
    data = request.get_json(force=True)
    if "model" not in data:
        raise ApiError(400, "Please specify a model.", type="invalid_request_error")

    return _delete_model(_request_model_name(data['model']))


MODEL_FILE_ENDINGS = (".rkllm", ".gguf", ".rknn")


def _split_pull_path(path):
    """The repository, the file in it and the local model name of a path
    <owner>/<repo>/[<folder>/...]<file>[/<custom name>]. The first part with a model ending is the file."""
    parts = path.split("/")
    if len(parts) < 3:
        raise ApiError(400, f"Invalid path '{path}'")
    end = next((i for i, part in enumerate(parts[2:], 3) if part.endswith(MODEL_FILE_ENDINGS)), None)
    if end is None:
        raise ApiError(400, "Invalid path: the file must end with .rkllm, .gguf or .rknn")
    if not all(_fits_modelfile(part) and part not in (".", "..") for part in parts[:end]):
        raise ApiError(400, "Invalid path: owner, repo, folder and file must each be a text on one line without a "
                            "double quote or a backslash, and not '.' or '..'")
    return "/".join(parts[:2]), "/".join(parts[2:end]), "/".join(parts[end:] or parts[end - 1:end])


TOKENIZER_FILES = {"tokenizer.json", "tokenizer_config.json", "tokenizer.model", "vocab.json"}


def _tokenizer_repository(repo):
    """The Hugging Face repository with the tokenizer for an .rkllm file of `repo`: `repo` itself if it has
    tokenizer files or if the lookup fails, else the base model of its model card. None if the card does
    not name exactly one valid repository."""
    try:
        info = HfApi().model_info(repo, timeout=10)
        if TOKENIZER_FILES.intersection(file.rfilename for file in info.siblings):
            return repo
        base = info.card_data.get("base_model") if info.card_data else None
    except Exception as e:
        # No exception text, because it can hold a signed URL
        logger.warning(f"The lookup of the tokenizer files of '{repo}' failed: {type(e).__name__}")
        return repo
    if isinstance(base, list) and len(base) == 1:
        base = base[0]
    if not _fits_modelfile(base):
        return None
    try:
        hf_hub_url(repo_id=base, filename="tokenizer.json")
    except ValueError:
        return None
    return base


def _save_pulled_tokenizer(model_name):
    """Download the tokenizer of a pulled model. Returns whether its tokenizer/ folder exists then."""
    from rkllama.api.server_utils import EndpointHandler
    try:
        EndpointHandler.load_tokenizer(model_name)
    except Exception as e:
        # No exception text and no traceback, because they can hold a signed URL
        logger.warning(f"The tokenizer of the pulled model '{model_name}' did not load: "
                       f"{type(e.__cause__ or e).__name__}")
    return os.path.isdir(os.path.join(_model_dir(model_name), "tokenizer"))


def _set_tokenizer_aside(model_dir):
    """Rename the tokenizer/ of the previous model, because a user can have made it by hand. Returns the
    new path, or None without a tokenizer/."""
    folder = os.path.join(model_dir, "tokenizer")
    if not os.path.lexists(folder):
        return None
    number = 1
    while os.path.lexists(f"{folder}.old-{number}"):
        number += 1
    os.rename(folder, f"{folder}.old-{number}")
    return f"{folder}.old-{number}"


VERIFYING = {"status": "verifying sha256 digest"}
# Ollama server/download.go, maxRetries
MAX_DOWNLOAD_TRIES = 6

# How often a pull that waits for the download of another pull looks again and sends a line
WAIT_SECONDS = 1


class _Download:
    """A file that one or more pulls need. The pull that holds `receiver` downloads it."""

    def __init__(self, part, part_stays):
        self.part = part
        self.part_stays = part_stays
        self.pulls = 0
        self.receiver = threading.Lock()
        self.event = None  # the newest one of _receive_and_check()
        self.complete = False
        self.error = None


_downloads = {}  # part -> _Download
_downloads_lock = threading.Lock()  # for _downloads, and for `pulls` and `part_stays` of each _Download
_install_locks = {}  # model folder -> lock for the end of the pulls into it


def _join_download(part, part_stays):
    with _downloads_lock:
        download = _downloads.get(part)
        if download is None or download.error:
            download = _downloads[part] = _Download(part, part_stays)
        download.pulls += 1
        return download


def _leave_download(download):
    with _downloads_lock:
        download.pulls -= 1
        if not download.pulls and _downloads.get(download.part) is download:
            if not download.part_stays:
                _remove_file(download.part)
            del _downloads[download.part]


def _remove_file(path):
    try:
        Path(path).unlink(missing_ok=True)
    except OSError:
        # An exception here would hide the ApiError of the pull
        logger.exception("A file of a failed pull could not be removed")


def _share_events(download, events):
    """The `events` of _receive_and_check() for one of the pulls that need `download`. One pull runs its generator. If
    its client leaves, another pull goes on with its own. A pull that waits yields the newest event in each second,
    because only a new line shows that its client left."""
    started = receives = False
    try:
        while not receives:
            receives = download.receiver.acquire(timeout=WAIT_SECONDS)
            event = download.event
            if event is not None and not started:
                started = True
                yield 0
            if event:
                yield event
            if download.error:
                raise download.error
        if not download.complete:
            try:
                for event in events:
                    download.event = event
                    yield event
            finally:
                # Closes the file before another pull opens it
                events.close()
            download.complete = True
    except Exception as e:
        download.error = e
        raise
    finally:
        if receives:
            download.receiver.release()


def _receive(url, part, total, started):
    """Download the bytes that are missing in `part`. Yields 0 when the download can start, and then the size of
    `part`: the size at the start if it is not 0, the size at each change of the whole percent, and the size in each
    second of a wait, because only a new line shows that the client left. A network error or a wrong answer after the
    first good answer is tried again. New bytes start the count of the tries again, because there is only one
    connection for the file. With `started`, another pull had the first good answer, and neither 0 nor the size at
    the start comes."""
    size = os.path.getsize(part) if os.path.exists(part) else 0
    if size == total:
        if not started:
            yield 0
            yield size
        return
    if size > total:
        size = 0
    failed, furthest, percent = 0, 0, None
    while True:
        error = None
        try:
            headers = {**build_hf_headers(), **({"Range": f"bytes={size}-"} if size else {})}
            with requests.get(url, headers=headers, stream=True, timeout=(10, 60)) as r:
                continues = (size and r.status_code == 206
                             and r.headers.get("Content-Range") == f"bytes {size}-{total - 1}/{total}")
                if size and not started and not continues and r.status_code in (206, 416):
                    size = 0
                    continue
                if r.status_code != 200 and not continues:
                    raise requests.HTTPError(response=r)
                if r.status_code == 200:
                    size = 0
                with open(part, "ab" if size else "wb") as f:
                    if not started:
                        started = True
                        yield 0
                        if size:
                            percent = size * 100 // total
                            yield size
                    for chunk in r.iter_content(chunk_size=8192):
                        f.write(chunk)
                        size += len(chunk)
                        if size > furthest:
                            failed, furthest = 0, size
                        if size * 100 // total != percent:
                            percent = size * 100 // total
                            yield size
        except requests.RequestException as e:
            if not started:
                raise
            error = e
        if size >= total:
            return
        failed += 1
        if failed == MAX_DOWNLOAD_TRIES:
            if error:
                raise error
            return
        # No exception text, because it can hold a signed URL
        logger.warning(f"A download stopped at {size} of {total} bytes ({type(error).__name__ if error else 'no error'}"
                       f"), try {failed + 1} of {MAX_DOWNLOAD_TRIES} follows")
        for _ in range(2 ** (failed - 1)):
            time.sleep(1)
            # Open WebUI shows 100 % for 0 bytes
            if size:
                yield size


def _request_error(e, file, repo, started):
    """The ApiError for a failed request to Hugging Face. `started` tells whether the download had a good answer."""
    # No exception text, because it can hold a signed URL. `is None`, because a Response with an error status is false
    if e.response is None:
        return ApiError(500, f"Download of '{file}' from '{repo}' failed: {type(e).__name__}")
    status = e.response.status_code
    return ApiError(404 if status in (401, 403, 404) and not started else 500,
                    f"Hugging Face answered HTTP {status} for '{file}' of '{repo}'")


def _receive_and_check(download, url, total, sha256, file, repo):
    """The events of _receive(), and VERIFYING before the check of the SHA-256. Removes a file with wrong bytes. The
    error of a request or of an incomplete download names `repo`, also for a pull from another repository that waits
    for this download."""
    part = download.part
    try:
        yield from _receive(url, part, total, started=download.event is not None)
    except requests.RequestException as e:
        raise _request_error(e, file, repo, started=download.event is not None) from None
    received = os.path.getsize(part)
    if received != total:
        if received > total:
            _remove_file(part)
        raise ApiError(500, f"Download of '{file}' from '{repo}' is incomplete: {received} of {total} bytes")
    if sha256:
        yield VERIFYING
        received_sha256 = file_sha256(part)
        if received_sha256 != sha256:
            _remove_file(part)
            # Ollama server/images.go, verifyBlob
            raise ApiError(500, f"digest mismatch, file must be downloaded again: want sha256:{sha256}, "
                                f"got sha256:{received_sha256}")


def _place_file(download, target):
    """Move the complete file to `target`. It gets a hard link or a copy if another pull still needs the file, or if
    the folder of `target` is a link to another disk."""
    with _downloads_lock:
        if download.pulls == 1:
            try:
                os.replace(download.part, target)
            except OSError as e:
                if e.errno != errno.EXDEV:
                    raise
            else:
                # os.replace() does nothing if both names are hard links to one file
                _remove_file(download.part)
                del _downloads[download.part]
                return
    copy = os.path.join(os.path.dirname(target), f"{os.urandom(8).hex()}.part")
    try:
        try:
            os.link(download.part, copy)
        except OSError:
            shutil.copyfile(download.part, copy)
        os.replace(copy, target)
    finally:
        Path(copy).unlink(missing_ok=True)
    with _downloads_lock:
        download.part_stays = False


def _pull_events(path, data):
    """Download the model file that `path` names (_split_pull_path) from Hugging Face into the directory
    of a model. `model_name` in the request body `data` wins over the name in the path.

    Yields the progress lines of Ollama (api/types.go, ProgressResponse): once with 0 completed bytes when
    the download can start, then as _receive(). If Hugging Face publishes the SHA-256 of the file, these lines
    have it as `digest`, and VERIFYING comes before the check of the complete file. Pulls of a file with the same
    SHA-256 at the same time share its download.
    After the files are replaced, an .rkllm file has lines with only a status about the tokenizer. The model
    is ready when the generator ends. Raises only ApiError.
    If the generator raises or is closed before the files are replaced, an existing model is unchanged. An
    unfinished file with a published SHA-256 stays for the next pull, if its bytes can be right.
    A tokenizer that does not download is no error."""
    repo, file, model_name = _split_pull_path(path)
    model_name = _request_model_name(data.get("model_name", model_name), write=True)
    model_dir = _model_dir(model_name)
    local_file = file.rpartition("/")[2]
    is_rkllm = local_file.endswith(".rkllm")
    try:
        url = hf_hub_url(repo_id=repo, filename=file)
    except ValueError:
        raise ApiError(400, f"Invalid path: '{repo}' is not a valid name of a Hugging Face repository") from None
    not_found = ApiError(404, f"File '{file}' of '{repo}' does not exist at Hugging Face or is not accessible")

    download = modelfile_part = None
    created = False
    try:
        try:
            # With refresh=True alone, a shared instance still answers from its cache that a file is missing
            file_info = HfFileSystem(skip_instance_cache=True).info(f"{repo}/{file}", refresh=True, expand_info=True)
        except FileNotFoundError:
            raise not_found
        if file_info["type"] == "directory":
            raise not_found
        total = file_info["size"]
        if not total:
            raise ApiError(500, "Unable to retrieve file size.")
        # Hugging Face publishes a SHA-256 only for a file in Git LFS
        sha256 = file_info["lfs"].sha256 if file_info["lfs"] else None

        # Before the download, because the model file is moved only after it
        if os.path.lexists(model_dir) and not os.path.isdir(model_dir):
            raise ApiError(500, f"'{model_name}' in the models directory is a file or a link without a target, "
                                "so rkllama cannot make the folder of the model")
        target = os.path.join(model_dir, local_file)
        if os.path.isdir(target) and not os.path.islink(target):
            raise ApiError(500, f"'{local_file}' of the model '{model_name}' is a folder, so rkllama cannot save "
                                "the model file")

        # Without a published SHA-256, no other pull can know what is in the file
        part = Path(rkllama.config.get_path("models"), f"{sha256 or os.urandom(32).hex()}.part")
        download = _join_download(part, part_stays=bool(sha256))

        progress = {"status": f"pulling {file}"}
        if sha256:
            progress["digest"] = f"sha256:{sha256}"
        progress["total"] = total
        for event in _share_events(download, _receive_and_check(download, url, total, sha256, file, repo)):
            yield VERIFYING if event is VERIFYING else {**progress, "completed": event}

        tokenizer_repo = _tokenizer_repository(repo) if is_rkllm else None
        with _install_locks.setdefault(model_dir, threading.Lock()):
            created = not os.path.isdir(model_dir)
            os.makedirs(model_dir, exist_ok=True)
            modelfile = os.path.join(model_dir, "Modelfile")
            has_modelfile = os.path.isfile(modelfile)
            old_file = None
            if has_modelfile and is_rkllm:
                old_file = read_modelfile(Path(modelfile).read_text(errors="replace")).get("FROM")
            # A vision encoder belongs to the model that the Modelfile names
            if not (has_modelfile and local_file.endswith(".rknn")):
                modelfile_part = _write_modelfile_part(model_dir,
                                                       _default_modelfile(tokenizer_repo or repo, local_file))
            try:
                _place_file(download, target)
                # Before the Modelfile, because only the old Modelfile tells the next pull that tokenizer/ is old
                backup = None
                if old_file and os.path.basename(old_file) != local_file:
                    backup = _set_tokenizer_aside(model_dir)
                if modelfile_part:
                    try:
                        os.replace(modelfile_part, modelfile)
                    except OSError:
                        if backup:
                            os.rename(backup, os.path.join(model_dir, "tokenizer"))
                        raise
            finally:
                # With the lock, because the folder of a new model goes only if it is empty
                if modelfile_part:
                    _remove_file(modelfile_part)
        _leave_download(download)
        download = None
        if backup:
            logger.info(f"Renamed the tokenizer of the previous model to '{backup}'")

        if is_rkllm and os.path.isdir(os.path.join(model_dir, "tokenizer")):
            status = f"the existing tokenizer/ of '{model_name}' stays"
            logger.info(status)
            yield {"status": status}
        elif tokenizer_repo:
            logger.info(f"The tokenizer repository of '{model_name}' is '{tokenizer_repo}'")
            yield {"status": f"tokenizer repository: {tokenizer_repo}"}
            if not _save_pulled_tokenizer(model_name):
                status = (f"the tokenizer of {tokenizer_repo} could not be downloaded or saved. The first request "
                          f"tries again. If that fails too, set HUGGINGFACE_PATH in the Modelfile of '{model_name}'")
                logger.warning(status)
                yield {"status": status}
        elif is_rkllm:
            status = (f"'{repo}' has no tokenizer files, and its model card does not name exactly one base model. "
                      f"Set HUGGINGFACE_PATH in the Modelfile of '{model_name}'")
            logger.warning(status)
            yield {"status": status}
    except ApiError as e:
        logger.error(e.message)
        raise
    except requests.RequestException as e:
        error = _request_error(e, file, repo, started=False)
        # No traceback, because it can hold a signed URL
        logger.error(error.message)
        raise error from None
    except Exception as e:
        logger.exception(f"Pull of '{file}' from '{repo}' failed")
        raise ApiError(500, INTERNAL_ERROR_MESSAGE) from e
    finally:
        if download:
            _leave_download(download)
        if created:
            with _install_locks[model_dir]:
                try:
                    os.rmdir(model_dir)
                except OSError:
                    pass  # not empty: it has the model, or the files of another pull


@app.route('/pull', methods=['POST'])
def pull_model():
    @stream_with_context
    def generate_progress():
        data = request.get_json(force=True)
        if "model" not in data:
            yield "Error: Model not specified.\n"
            return

        path = data["model"]
        events = _pull_events(path, data)
        # rkllama_client reads a line that starts with "Error" as a failure
        prefix = "Error"
        try:
            total = next(events)["total"]
            prefix = "Error during download"
            yield f"Downloading {_split_pull_path(path)[1]} ({total / (1024**2):.2f} MB)...\n"
            for event in events:
                if event is not VERIFYING:
                    yield f"{event['completed'] * 100 // total}%\n" if "completed" in event else f"{event['status']}\n"
        except ApiError as e:
            yield f"{prefix}: {e.message}\n"
        finally:
            events.close()

    return Response(generate_progress(), content_type='text/plain')

@app.route('/load_model', methods=['POST'])
@_unexpected_error_is_500
def load_model_route():
    
    data = _json_object_body()
    model_name = data.get('model_name', None)
    if model_name is None:
        raise ApiError(400, "Please enter the name of the model to be loaded.", type="invalid_request_error")
    model_name = _request_model_name(model_name)
    
    if ("from" in data) != ("huggingface_path" in data):
        missing = "huggingface_path" if "from" in data else "from"
        raise ApiError(400, f"Missing '{missing}': send both 'from' and 'huggingface_path', or neither.",
                       type="invalid_request_error")

    # Both null counts as neither
    if data.get("from") is not None or data.get("huggingface_path") is not None:
        for key in ("from", "huggingface_path"):
            if not _fits_modelfile(data[key]):
                raise ApiError(400, f"Invalid '{key}': send a text on one line without a double quote or a backslash.",
                               type="invalid_request_error")

    if variables.worker_manager_rkllm.exists_model_loaded(model_name):    
        return jsonify({"error": "A model is already loaded. Nothing to do."}), 200

    try:
        if "from" in data or "huggingface_path" in data:
            _, error = load_model(model_name, From=data["from"], huggingface_path=data["huggingface_path"])
        else:
            _, error = load_model(model_name)
    except ModelSlotsBusy as e:
        raise ApiError(503, str(e)) from e

    if error:
        raise ApiError(400, error, type="invalid_request_error")

    return jsonify({"message": f"Model {model_name} loaded successfully."}), 200

@app.route('/unload_model', methods=['POST'])
def unload_model_route():
    
    data = request.get_json(force=True)
    model_name = data.get('model_name', (data.get('model', None)))
    if model_name is None:
        raise ApiError(400, "Please enter the name of the model to be unloaded.", type="invalid_request_error")
    model_name = _request_model_name(model_name)
    
    if not variables.worker_manager_rkllm.exists_model_loaded(model_name):   
        raise ApiError(400, f"No model {model_name} are currently loaded.", type="invalid_request_error")

    unload_model(model_name)
    return jsonify({"message": f"Model {model_name} successfully unloaded!"}), 200


@app.route('/unload_models', methods=['POST'])
def unload_models_route():
    variables.worker_manager_rkllm.stop_all(reason="api")
    return jsonify({"message": "Models successfully unloaded!"}), 200

def _rfc3339(local_time):
    """A naive local time as text with its offset from UTC. Milliseconds, because `rkllama_client ps`
    has 30 characters for the value."""
    return local_time.astimezone().isoformat(timespec="milliseconds")


def _model_format(file_path):
    return "rkllm" if file_path.endswith(".rkllm") else "gguf"


@app.route('/current_models', methods=['GET'])
@app.route('/api/ps', methods=['GET'])
@_unexpected_error_is_500
def get_current_models():
    
    models_running = []
    for model, worker in list(variables.worker_manager_rkllm.workers.items()):
        worker_model_info = worker.worker_model_info
        file_path = find_model_file(model)
        model_details = extract_model_details(file_path)
        family = "llama" if file_path else "rockchip"
        model_info = {
                    "name": model,
                    "model": model,
                    "size": worker_model_info.size,
                    # The NPU uses the system memory, so there is no separate value
                    "size_vram": worker_model_info.size,
                    "digest": model_digest(model),
                    "details": {
                        "parent_model": "",
                        "format": _model_format(file_path) if file_path else "rknn",
                        "family": family,
                        "families": [family],
                        "parameter_size": model_details.get("parameter_size", ""),
                        "quantization_level": model_details.get("quantization_level", "")
                    },
                    "expires_at": _rfc3339(worker_model_info.expires_at),
                    "context_length": worker_model_info.num_ctx,
                    "loaded_at": _rfc3339(worker_model_info.loaded_at),
                    "base_domain_id": worker_model_info.base_domain_id,
                    "last_call": _rfc3339(worker_model_info.last_call),
                    "loaded_by": getattr(worker_model_info, 'loaded_by', 'unknown')
                    }
        if model_info["context_length"] is None:
            # Known only for .rkllm models. The other models leave the field out, because null is not
            # an integer (Ollama docs/openapi.yaml, Ps)
            del model_info["context_length"]
        models_running.append(model_info)

    return jsonify({ "models" : models_running}), 200
    
    

def _openai_models():
    models_dir = rkllama.config.get_path("models")
    
    if not os.path.exists(models_dir):
        return []

    models = []
    for subdir in os.listdir(models_dir):
        subdir_path = os.path.join(models_dir, subdir)
        if os.path.isdir(subdir_path):
            if is_rkllm_model(subdir) or is_gguf_model(subdir):
                file_path = find_model_file(subdir)
            else:
                # A Stable Diffusion model has its .rknn files in subfolders. One of them is "unet"
                file_path = next((os.path.join(subdir_path, file) for file in sorted(os.listdir(subdir_path))
                                  if file.endswith(".rknn") or file in ("unet","whisper.ini","mms_tts.json","omniasr.txt", "piper.json")), None)
            # A broken link in one folder must not fail the whole list
            if file_path and os.path.exists(file_path):
                models.append({
                    "id": subdir,
                    "object": "model",
                    "created": int(os.path.getmtime(file_path)),
                    "owned_by": "rkllama"
                })

    return models


@app.route('/v1/models', methods=['GET'])
@_unexpected_error_is_500
def list_openai_models():
    return jsonify({"object": "list", "data": _openai_models()}), 200


# `path` takes a name with a "/", but not one with a newline
@app.route('/v1/models/<path:model_name>', methods=['GET'])
@app.route('/v1/models/<model_name>', methods=['GET'])
@_unexpected_error_is_500
def list_openai_model(model_name):
    model_name = _request_model_name(model_name)
    for model in _openai_models():
        if model["id"] == model_name:
            return jsonify(model), 200

    raise _model_not_found(model_name)


@app.route('/api/tags', methods=['GET'])
@_unexpected_error_is_500
def list_ollama_models():
    models_dir = rkllama.config.get_path("models")
    
    if not os.path.exists(models_dir):
        return jsonify({"models": []}), 200

    models = []
    for subdir in os.listdir(models_dir):
        file_path = find_model_file(subdir)
        if file_path:
            model_details = extract_model_details(file_path)

            models.append({
                "name": subdir,
                "model": subdir,
                "modified_at": _rfc3339(datetime.datetime.fromtimestamp(os.path.getmtime(file_path))),
                "size": os.path.getsize(file_path),
                "digest": model_digest(subdir),
                "details": {
                    "format": _model_format(file_path),
                    "family": "llama",
                    "parameter_size": model_details.get("parameter_size", ""),
                    "quantization_level": model_details.get("quantization_level", "")
                }
            })

    return jsonify({"models": models}), 200

_FAMILIES = (("qwen", ["qwen2"]), ("mistral", ["mistral"]), ("deepseek", ["deepseek"]), ("phi", ["phi"]),
             ("gemma", ["gemma"]), ("tinyllama", ["tinyllama", "llama"]), ("llama[-_]?3", ["llama3", "llama"]),
             ("llama[-_]?2", ["llama2", "llama"]))


def _shown_parameters(modelfile_values):
    """The number options of the Modelfile in the text format of Ollama (server/routes.go, getModelInfo),
    with the values as written."""
    options = {key.lower(): value for key, value in modelfile_values.items() if value}
    if "max_new_tokens" in options:
        options.setdefault("num_predict", options.pop("max_new_tokens"))
    return "\n".join(f"{name:<30} {value}" for name, value in options.items() if name in NUMBER_OPTIONS)


@app.route('/api/show', methods=['POST'])
@_unexpected_error_is_500
def show_model_info():

    data = _json_object_body()
    model_name = _model_or_name(data)

    if DEBUG_MODE:
        logger.debug(f"API show request data: {data}")

    model_name = _request_model_name(model_name)
    
    model_dir = os.path.join(rkllama.config.get_path("models"), model_name)

    if not os.path.isdir(model_dir):
        raise _model_not_found(model_name)

    file_path = find_model_file(model_name)
    if not file_path:
        raise _model_file_not_found(model_name)

    model_format = _model_format(file_path)
    size = os.path.getsize(file_path)

    modelfile_path = os.path.join(model_dir, "Modelfile")
    modelfile_content = ""
    system_prompt = ""
    template = ""
    license_text = ""
    modelfile_values = {}
    
    if os.path.exists(modelfile_path):
        with open(modelfile_path, "r") as f:
            modelfile_content = f.read()
            
            system_prompt = _modelfile_system(modelfile_content)
            
            template_match = re.search(r'TEMPLATE="(.*?)"', modelfile_content, re.DOTALL)
            if template_match:
                template = template_match.group(1).strip()
            
            license_match = re.search(r'LICENSE="(.*?)"', modelfile_content, re.DOTALL)
            if license_match:
                license_text = license_match.group(1).strip()
            
            modelfile_values = read_modelfile(modelfile_content)
    
    model_details = extract_model_details(file_path)
    parameter_size = model_details.get("parameter_size", "")
    quantization_level = model_details.get("quantization_level", "")
    
    families = next((names for pattern, names in _FAMILIES if re.search(pattern, model_name, re.I)), ["llama"])
    family = families[0]
    
    ollama_modelfile = f"# Modelfile generated by \"ollama show\"\n"
    ollama_modelfile += f"# To build a new Modelfile based on this, replace FROM with:\n"
    ollama_modelfile += f"# FROM {model_name}\n\n"
    
    if DEBUG_MODE:
        ollama_modelfile += f"FROM {file_path}\n"
    else:
        ollama_modelfile += f"FROM {model_name}\n"
    
    if template:
        ollama_modelfile += f'TEMPLATE """{template}"""\n'
    
    if system_prompt:
        ollama_modelfile += f'SYSTEM """{system_prompt}"""\n'
    
    if license_text:
        ollama_modelfile += f'LICENSE """{license_text}"""\n'
    
    model_info = {"general.architecture": family}
    
    # llama-server sets the context length of a .gguf model, and rkllama does not know it
    if model_format == "rkllm":
        model_info[f"{family}.context_length"] = modelfile_context_length(model_name, rkllama.config.get_path("models"))

    modified_at = _rfc3339(datetime.datetime.fromtimestamp(os.path.getmtime(file_path)))
    
    capabilities = ["completion"]
    chat_template = ""
    if model_format == "rkllm":
        chat_template = _default_chat_template(model_name) or ""
        if get_encoder_model_path(model_name):
            capabilities.append("vision")
        # Ollama server/images.go, chatTemplateHasToolSupport
        if "tools" in chat_template or "tool_call" in chat_template:
            capabilities.append("tools")
        if _template_can_think(chat_template):
            capabilities.append("thinking")
    elif family in ["qwen2", "phi", "llama3", "mistral"]:
        capabilities.append("tools")
	
    response = {
        "modelfile": ollama_modelfile,
        # Ollama server/routes.go, selectedModelTemplate
        "template": template or chat_template or "{{ .Prompt }}",
        "name": model_name,
        "details": {
            "parent_model": modelfile_values.get("HUGGINGFACE_PATH", ""),
            "format": model_format,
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
    
    # Left out if empty (Ollama api/types.go, ShowResponse)
    parameters = _shown_parameters(modelfile_values)
    if parameters:
        response["parameters"] = parameters
    parser = modelfile_values.get("PARSER") or (derived_parser_name(model_name) if model_format == "rkllm" else "")
    if parser:
        response["parser"] = parser
    if license_text:
        response["license"] = license_text
    if system_prompt:
        response["system"] = system_prompt
    
    return jsonify(response), 200

# The properties of CreateRequest in Ollama docs/openapi.yaml, except model and stream. The 400 names
# the first of them that is not null in the request. `from` is the name of an existing model there, not
# a model file as in the FROM= line of a Modelfile
_UNSUPPORTED_CREATE_FIELDS = ("from", "files", "template", "system", "parameters", "messages",
                              "license", "quantize", "renderer", "parser", "draft_files",
                              "draft_quantize", "requires", "capabilities")


@app.route('/api/create', methods=['POST'])
@_unexpected_error_is_500
def create_model():
    data = _json_object_body()
    model_name = _model_or_name(data)
    modelfile = data.get('modelfile', '')
    if not isinstance(modelfile, str):
        modelfile = ''
    
    model_name = _request_model_name(model_name, write=True)

    if DEBUG_MODE:
        logger.debug(f"API create request data: {data}")

    model_dir = _model_dir(model_name)

    if not modelfile.strip():
        for field in _UNSUPPORTED_CREATE_FIELDS:
            if data.get(field) is not None:
                raise ApiError(400, f"Unsupported field: {field}", type="invalid_request_error")

    # All checks come before the first write, so a request that gets a 400 creates no directory and
    # leaves an existing Modelfile unchanged
    values = read_modelfile(modelfile)
    _warn_unparsed_lines(model_name, modelfile)
    if not values.get("FROM") or not values.get("HUGGINGFACE_PATH"):
        raise ApiError(400, "Invalid Modelfile: missing FROM or HUGGINGFACE_PATH", type="invalid_request_error")
    if leaves_model_dir(values["FROM"]):
        raise ApiError(400, "Invalid Modelfile: FROM must name a file in the model directory",
                       type="invalid_request_error")
    try:
        modelfile.encode("utf-8")
    except UnicodeEncodeError as e:
        raise ApiError(400, "Invalid Modelfile: the text cannot be encoded as UTF-8",
                       type="invalid_request_error") from e

    os.makedirs(model_dir, exist_ok=True)
    _write_modelfile(model_dir, modelfile)

    return jsonify({"status": "success", "model": model_name}), 200

@app.route('/api/pull', methods=['POST'])
@_unexpected_error_is_500
def pull_model_ollama():
    data = _json_object_body()
    path = _model_or_name(data)

    if DEBUG_MODE:
        logger.debug(f"API pull request for {path!r} with the fields {sorted(data)}")

    if path.count("/") < 2:
        raise ApiError(400, f"Cannot pull '{path}': rkllama has no access to the Ollama registry. Send a "
                            "Hugging Face path: <owner>/<repo>/[<folder>/]<file>[/<custom name>]")

    events = _pull_events(path, data)
    next(events)

    # Ollama streams also for null (server/routes.go, PullHandler)
    if data.get("stream") is False:
        from rkllama.api.server_utils import _client_socket, _peer_closed, CLIENT_GONE_STATUS
        client = _client_socket()
        for event in events:
            # A line without "completed" comes after the download
            if "completed" in event and client is not None and _peer_closed(client):
                events.close()
                logger.info(f"The client disconnected during the pull of {path!r}: pull stopped")
                raise ApiError(CLIENT_GONE_STATUS, "The client disconnected before the pull was complete.")
        return jsonify({"status": "success"}), 200

    def generate_lines():
        try:
            yield json.dumps({"status": "pulling manifest"}) + "\n"
            for event in events:
                yield json.dumps(event) + "\n"
            yield json.dumps({"status": "success"}) + "\n"
        except ApiError as e:
            yield json.dumps(error_body(OLLAMA, e)) + "\n"
        finally:
            events.close()

    return Response(generate_lines(), content_type='application/x-ndjson')

@app.route('/api/delete', methods=['DELETE'])
@_unexpected_error_is_500
def delete_model_ollama():
    data = _json_object_body()
    model_name = _model_or_name(data)

    model_name = _request_model_name(model_name)

    if DEBUG_MODE:
        logger.debug(f"API delete request data: {data}")

    return _delete_model(model_name)


def _require_model_name(data):
    model = data.get('model')
    if not isinstance(model, str) or not model:
        raise ApiError(400, "Missing model name", type="invalid_request_error", param="model")


# The levels that Ollama accepts for a model without thinking metadata (api/types.go,
# ValidateLegacyThinking). rkllama has no such metadata for its models
THINK_LEVELS = ("low", "medium", "high", "max")


def _quote(value):
    """The value as JSON, for an error text. A string of printable characters looks the same as with
    Go's %q, which Ollama uses for the think and reasoning values and for the model name."""
    return json.dumps(value, ensure_ascii=False)


def _request_think(data):
    """The `think` value of a request in Ollama's format: True, False, a level, or None for the default
    of the model (_thinking_setting). `enable_thinking` is a key of rkllama. If the request has it, also
    as null, `think` is not read.

    Raises ApiError 400 for any other value, with the text that Ollama has for a string (api/types.go,
    ValidateLegacyThinking)."""
    value = data.get('enable_thinking', data.get('think'))
    if value is None or isinstance(value, bool) or value in THINK_LEVELS:
        return value
    raise ApiError(400, f'invalid think value: {_quote(value)} (must be "high", "medium", "low", "max", true, or false)',
                   type="invalid_request_error")


def _think_from_reasoning(data):
    """The `think` value of a /v1/chat/completions request: a level, False, or None for the default of
    the model (Ollama openai/openai.go, FromChatRequest and ThinkingFromReasoningEffort). `reasoning`
    wins over `reasoning_effort`, also if it has no effort. As in Ollama, `think` has no effect on
    this route.

    Raises ApiError 400 for any other value. The type of `reasoning_effort` is checked also if
    `reasoning` wins, because Ollama decodes both fields (openai/openai.go, ChatCompletionRequest)."""
    reasoning = data.get('reasoning')
    reasoning_effort = data.get('reasoning_effort')
    if reasoning_effort is not None and not isinstance(reasoning_effort, str):
        raise _invalid_reasoning(reasoning_effort)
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


def _format_from_response_format(data):
    """The `format` of a /v1/chat/completions request: "json", a JSON schema, or None. As in Ollama, only
    `response_format` sets it, and `format` has no effect on this route (Ollama openai/openai.go,
    FromChatRequest).

    Raises ApiError 400 for a wrong type. `json_schema` is checked also if `type` does not use it,
    because Ollama decodes both fields (openai/openai.go, ResponseFormat)."""
    response_format = data.get('response_format')
    if response_format is None:
        return None
    if not isinstance(response_format, dict):
        raise ApiError(400, "response_format must be an object", type="invalid_request_error", param="response_format")
    format_type = _text_field(response_format, "type", "response_format").strip().lower()
    json_schema = response_format.get('json_schema')
    if json_schema is not None and not isinstance(json_schema, dict):
        raise ApiError(400, "json_schema must be an object", type="invalid_request_error", param="response_format")
    if format_type == "json_object":
        return "json"
    if format_type == "json_schema" and json_schema:
        return json_schema.get('schema')
    return None


def _template_can_think(template):
    """True for a chat template with `enable_thinking`, the variable that turns thinking on or off
    (EndpointHandler.prepare_prompt), and for one that Ollama counts as able to think (Ollama
    thinking/template.go, TemplateSupportsThinking)."""
    if "enable_thinking" in template or ("<think>" in template and "</think>" in template):
        return True
    splits_thinking = "content.split('</think>')" in template or 'content.split("</think>")' in template
    return splits_thinking and "reasoning_content" not in template and "<SPECIAL_12>" not in template


def _default_chat_template(model_name):
    """The text of the local chat template of a model. None if there is no template, for example because
    the tokenizer is not downloaded yet, or if it cannot be read. Reads only files: it does not load or
    download the tokenizer.

    Of a list of named templates only "default" counts. transformers 4.57.6 renders it for a request
    without tools and writes it to chat_template.jinja (tokenization_utils_base.py, get_chat_template
    and save_chat_templates)."""
    tokenizer_dir = os.path.join(rkllama.config.get_path("models"), model_name, "tokenizer")
    try:
        with open(os.path.join(tokenizer_dir, "chat_template.jinja"), encoding="utf-8") as f:
            return f.read() or None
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
    if isinstance(template, list):
        template = next((t.get("template") for t in template
                         if isinstance(t, dict) and t.get("name") == "default"), None)
    return template if isinstance(template, str) and template else None


def _thinking_capability(model_name):
    """Whether the local chat template of a model can think (_template_can_think). None if there is no
    template to check (_default_chat_template)."""
    template = _default_chat_template(model_name)
    return None if template is None else _template_can_think(template)


def _request_format(data):
    """The `format` of a request in Ollama's format: "json", a JSON schema, or None. Raises ApiError with
    the status of Ollama: 500 for a value that it refuses itself (llm/llama_server.go,
    llamaServerChatResponseFormat), and 400 for a schema with a wrong structure. Only a request that runs
    the model is checked, not one that loads or unloads it (server/routes.go, GenerateHandler and
    ChatHandler)."""
    value = data.get('format')
    if value is None or value == "":
        return None
    if value == "json":
        return value
    if not isinstance(value, dict):
        text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        raise ApiError(500, f'invalid format: {_quote(text)}; expected "json" or a valid JSON Schema object',
                       param="response_format")
    try:
        check_schema(value)
    except ValueError as e:
        raise ApiError(400, str(e), type="invalid_request_error", param="response_format") from e
    return value


def _thinking_setting(data, model_name, enable_thinking):
    """The `enable_thinking` value for the handler: the value of the request, else ENABLE_THINKING of
    the Modelfile (a setting of rkllama), else True only for a model that can think. Raises ApiError
    400 if the request turns thinking on and the model cannot think. If that is not known
    (_thinking_capability returns None), there is no 400. Raises ApiError 500 for a wrong
    ENABLE_THINKING line, if the request has no value.

    The 400 and the last default follow Ollama for a model without thinking metadata
    (server/routes.go, GenerateHandler and ChatHandler)."""
    capable = _thinking_capability(model_name)
    if enable_thinking and capable is False:
        raise ApiError(400, f'{_quote(data.get("model"))} does not support thinking', type="invalid_request_error")
    if enable_thinking is not None:
        return enable_thinking
    model_thinking_enabled = get_property_modelfile(model_name, 'ENABLE_THINKING', rkllama.config.get_path("models"))
    if model_thinking_enabled:
        try:
            return strtobool(model_thinking_enabled)
        except ValueError as e:
            raise modelfile_value_error(model_name, "ENABLE_THINKING", model_thinking_enabled, "true or false") from e
    return capable is True


def _invalid_reasoning(value):
    return ApiError(400, f'invalid reasoning value: {_quote(value)} (must be "minimal", "low", "medium", '
                         f'"high", "xhigh", "ultra", "max", or "none")', type="invalid_request_error")


def _refuse_rkllm_and_gguf_model(requested_name, model_name, task):
    """Raise ApiError 400 if an audio request names an .rkllm or a .gguf model, because their workers
    cannot run the task, and 404 if the model folder is missing. A folder without a model file passes:
    the load answers 404 for it."""
    if not os.path.isdir(_model_dir(model_name)):
        raise _model_not_found(model_name)
    if is_rkllm_model(model_name) or is_gguf_model(model_name):
        raise _unsupported_task(requested_name, task)


def _refuse_rknn_model(requested_name, model_name, task):
    """The reverse of _refuse_rkllm_and_gguf_model, for a chat, generate or embed request. The caller has
    checked that the model is not a .gguf model. An .rkllm model can also have an .rknn file, its vision
    encoder."""
    model_dir = os.path.join(rkllama.config.get_path("models"), model_name)
    if not is_rkllm_model(model_name) and get_rknn_onnx_files_from_model(model_dir):
        raise _unsupported_task(requested_name, task)


def _unsupported_task(requested_name, task):
    """``requested_name`` is the model name as the client sent it, as in the chat and generate errors of
    Ollama (server/routes.go, GenerateHandler and ChatHandler)."""
    return ApiError(400, f"{_quote(requested_name)} does not support {task}", type="invalid_request_error", param="model")


# One number and unit of a duration string of Go's time.ParseDuration, and the units in nanoseconds
_DURATION_PART = r"([0-9]+(?:\.[0-9]*)?|\.[0-9]+)(ns|us|\u00b5s|\u03bcs|ms|s|m|h)"
_DURATION_UNITS = {"ns": 1, "us": 1e3, "\u00b5s": 1e3, "\u03bcs": 1e3, "ms": 1e6, "s": 1e9, "m": 60e9, "h": 3600e9}
# The longest duration of Go, about 292 years
_MAX_NANOSECONDS = 2 ** 63 - 1


def _keep_alive_nanoseconds(value):
    """None for a value that Ollama refuses."""
    try:
        if type(value) in (int, float) and math.isfinite(value):
            # Ollama on arm64 also takes the limit for a larger number
            return _MAX_NANOSECONDS if value < 0 else int(min(value * 1e9, _MAX_NANOSECONDS))
        if isinstance(value, str) and re.fullmatch(rf"[+-]?(?:0|(?:{_DURATION_PART})+)", value):
            # int() for each part, because a float cannot hold the sum for the longest duration, which Go
            # writes as "2562047h47m16.854775807s"
            nanoseconds = sum(int(float(number) * _DURATION_UNITS[unit])
                              for number, unit in re.findall(_DURATION_PART, value))
            negative = value[0] == "-"
            if nanoseconds <= _MAX_NANOSECONDS + negative:
                return _MAX_NANOSECONDS if negative and nanoseconds else nanoseconds
    except ArithmeticError:
        # The number does not fit a float
        pass
    return None


def _keep_alive(data):
    """The `keep_alive` of a request in seconds, None if it is missing or null: a number of seconds or a
    duration string of Go, in whole nanoseconds. A negative value gives the longest duration (Ollama
    api/types.go, Duration.UnmarshalJSON). Raises ApiError 400 for any other value."""
    value = data.get('keep_alive')
    if value is None:
        return None
    nanoseconds = _keep_alive_nanoseconds(value)
    if nanoseconds is None:
        raise ApiError(400, f'invalid keep_alive value: {_quote(value)} (must be a number of seconds, or a duration '
                            'such as "5m", "1h30m" or "0")', type="invalid_request_error", param="keep_alive")
    return nanoseconds / 1e9


def _keep_alive_is_zero(data):
    return _keep_alive(data) == 0


def _include_usage(data):
    """The `stream_options.include_usage` of a /v1 chat or completion request, False if it is missing
    or null. Raises ApiError 400 for a wrong type (Ollama openai/openai.go, StreamOptions), also if the
    request does not stream."""
    options = data.get('stream_options')
    if options is None:
        return False
    if not isinstance(options, dict):
        raise ApiError(400, "stream_options must be an object", type="invalid_request_error", param="stream_options")
    include_usage = options.get('include_usage')
    if include_usage is not None and not isinstance(include_usage, bool):
        raise ApiError(400, "include_usage must be a boolean", type="invalid_request_error", param="stream_options")
    return bool(include_usage)


def _request_options(data):
    """The `options` of a request, {} if they are missing or null. Raises ApiError 400 if they are not an
    object (Ollama api/types.go: Options is a map)."""
    options = data.get('options')
    if options is None:
        return {}
    if not isinstance(options, dict):
        raise ApiError(400, "options must be an object", type="invalid_request_error", param="options")
    return options


def _model_options(model_name, options):
    """The options of the model with those of the request on top. An option of the request with a wrong
    type answers 500 on /api, as in Ollama (server/routes.go, scheduleRunner and scheduleError). On /v1
    it answers 400, because the fields there have a type (Ollama openai/openai.go,
    ChatCompletionRequest)."""
    options = check_options(options, 400 if protocol_of(request.path) == OPENAI else 500)
    return get_model_full_options(model_name, rkllama.config.get_path("models"), options)


def _request_num_ctx(data):
    """The num_ctx of the request itself, None if it has none. Call it after _model_options, which
    refuses a wrong type."""
    values = [value for option, value in _request_options(data).items()
              if option.lower().strip() == "num_ctx" and value is not None]
    return int(values[-1]) if values else None


def _check_token_limits(data, *fields):
    """Raise ApiError 400 for a token limit of a /v1 request that is not a 64-bit integer or null, also
    for 12.0 (Ollama openai/openai.go, ChatCompletionRequest: MaxTokens is an *int). The converters
    rename the field, so a later check cannot name it."""
    for field in fields:
        value = data.get(field)
        if value is not None and (type(value) is not int or not -2 ** 63 <= value < 2 ** 63):
            raise ApiError(400, f'option "{field}" must be of type integer', type="invalid_request_error", param=field)


def _go_type(value):
    """The type of a JSON value, but not of a text, as Go's %T prints it."""
    return {type(None): "<nil>", bool: "bool", list: "[]interface {}", dict: "map[string]interface {}"}.get(
        type(value), "float64")


def _check_stop_texts(data):
    """Raise ApiError 400 for a `stop` list of /v1/completions with an item that is not a text (Ollama
    openai/openai.go, FromCompleteRequest). /v1/chat/completions skips such an item."""
    stop = data.get("stop")
    for text in stop if isinstance(stop, list) else []:
        if not isinstance(text, str):
            raise ApiError(400, f"invalid type for 'stop' field: {_go_type(text)}", type="invalid_request_error", param="stop")


def _has_no_prompt(data):
    return data.get('prompt') in (None, "")


def _has_no_messages(data):
    return data.get('messages') in (None, [])


def _unload_answer(model_name, empty_answer):
    """Unload the model and answer as Ollama does for a request without a prompt or messages whose
    `keep_alive` is 0 (server/routes.go, GenerateHandler and ChatHandler). Caller must hold no busy
    mark on this model, because the unload waits for its running requests."""
    unload_model(model_name)
    return jsonify(empty_answer("unload")), 200


def _json_object_body():
    """The request body as a dict. Raises ApiError 400 if it is not a JSON object (Ollama
    docs/api/errors.mdx, "Status codes")."""
    try:
        data = request.get_json(force=True, silent=True)
    except Exception as e:
        # silent covers invalid JSON, but not a body that the client cut off (ClientDisconnected of Werkzeug)
        if getattr(e, "code", None) != 400:
            raise
        data = None
    if not isinstance(data, dict):
        raise ApiError(400, "Request body must be a JSON object", type="invalid_request_error")
    return data


@app.route('/api/generate', methods=['POST'])
@app.route('/v1/completions', methods=['POST'])
@_unexpected_error_is_500
def generate_ollama():
    data = _json_object_body()
    _require_model_name(data)
    model_name = _request_model_name(data.get('model'))
    if is_gguf_model(model_name):
        return forward_request_to_llama_cpp_worker(request)

    route = ROUTES[request.path]
    keep_alive = _keep_alive(data) if route.has_keep_alive else None
    exchange = route.rkllm(data, model_name)
    data = exchange.body

    raw = _is_raw(data)

    prompt = data.get('prompt')
    system = data.get('system', '')
    images = data.get('images', None)
    
    options = _request_options(data)

    if DEBUG_MODE:
        logger.debug(f"API generate request data: {data}")

    if exchange.unload:
        return _unload_answer(model_name, exchange.empty_answer)

    if raw and (system or data.get('template') or data.get('context')):
        raise ApiError(400, "raw mode does not support template, system, or context", type="invalid_request_error",
                       param="raw")

    # After the unload and before the load, like ValidateLegacyThinking in Ollama
    # (server/routes.go, GenerateHandler)
    enable_thinking = _thinking_setting(data, model_name, _request_think(data))
    _refuse_rknn_model(data.get("model"), model_name, "generate")
    # Also for a request that only loads the model. No .rkllm model has the capability `insert`
    # (Ollama server/images.go, CheckCapabilities)
    if data.get('suffix') and is_rkllm_model(model_name):
        raise ApiError(400, f"{model_name} does not support insert", type="invalid_request_error", param="suffix")

    options = _model_options(model_name, options)
    format_spec = _request_format(data) if prompt else None

    if not system and not raw:
        system = _default_system(model_name) or system

    from rkllama.api.server_utils import GenerateEndpointHandler
    return GenerateEndpointHandler.handle_request(
        model_name=model_name,
        prompt=prompt,
        system=system,
        stream=exchange.stream,
        format_spec=format_spec,
        options=options,
        enable_thinking=enable_thinking,
        images=images,
        raw=raw,
        keep_alive=keep_alive,
        num_ctx=_request_num_ctx(data),
        api=protocol_of(request.path),
        convert=exchange.answer
    )


@app.route('/api/chat', methods=['POST'])
@app.route('/v1/chat/completions', methods=['POST'])
@_unexpected_error_is_500
def chat_ollama():
    data = _json_object_body()
    _require_model_name(data)
    model_name = _request_model_name(data.get('model'))
    if is_gguf_model(model_name):
        return forward_request_to_llama_cpp_worker(request)

    route = ROUTES[request.path]
    keep_alive = _keep_alive(data) if route.has_keep_alive else None
    exchange = route.rkllm(data, model_name)
    data = exchange.body

    messages = data.get('messages', [])
    system = data.get('system', '')
    tools = data.get('tools', None)

    options = _request_options(data)

    if DEBUG_MODE:
        logger.debug(f"API Ollama chat request data: {data}")
    
    if exchange.unload:
        return _unload_answer(model_name, exchange.empty_answer)

    # After the unload and before the load, like ValidateLegacyThinking in Ollama
    # (server/routes.go, ChatHandler)
    enable_thinking = _thinking_setting(data, model_name, _request_think(data))
    _refuse_rknn_model(data.get("model"), model_name, "chat")

    options = _model_options(model_name, options)

    from rkllama.api.server_utils import ChatEndpointHandler
    # Only a load (Ollama server/routes.go, ChatHandler)
    if _has_no_messages(data):
        return ChatEndpointHandler.handle_request(model_name=model_name, messages=None, options=options,
                                                  keep_alive=keep_alive,
                                                  num_ctx=_request_num_ctx(data),
                                                  api=protocol_of(request.path), convert=exchange.answer)
    format_spec = _request_format(data)

    # A system message replaces the default only if it is the first message, but then also if it is
    # empty (Ollama server/routes.go, chatMessagesForRequest). The `system` field of the request is
    # an extension of rkllama. If it is not empty, it replaces the default too
    default_system = ""
    if not system and messages[0].get('role') != 'system':
        default_system = _default_system(model_name)
        system = default_system or system

    system_contents = []
    filtered_messages = []
    dropped_images = 0

    for message in messages:
        if message.get('role') == 'system':
            system_contents.append(message.get('content', ''))
            dropped_images += len(message.get('images', []))
        else:
            filtered_messages.append(message)

    if dropped_images:
        logger.warning(f"Dropped {dropped_images} images of a chat: the images of system messages are not read")

    if data.get('images'):
        last_user = next((message for message in reversed(filtered_messages) if message.get('role') == 'user'), None)
        if last_user is None:
            raise ApiError(400, "images beside the messages need a message with the role user",
                           type="invalid_request_error", param="images")
        last_user['images'] = data['images'] + last_user.get('images', [])
    # The runtime gives the images to the marks in this order
    images = [image for message in filtered_messages for image in message.get('images', [])]

    # Before the join, for a model with a renderer: ``system`` is the default or the field here
    chat = messages
    if default_system or (system and not system_contents):
        chat = [{"role": "system", "content": system}] + messages

    if system_contents:
        system = _join_system(([default_system] if default_system else []) + system_contents)

    if system_contents or system:
        messages = filtered_messages
        if DEBUG_MODE:
            logger.debug(f"Using system message: {system}")
    
    return ChatEndpointHandler.handle_request(
          model_name=model_name,
          messages=messages,
          system=system,
          stream=exchange.stream,
          format_spec=format_spec,
          options=options,
          tools=tools,
          enable_thinking=enable_thinking,
          images=images,
          chat=chat,
          keep_alive=keep_alive,
          num_ctx=_request_num_ctx(data),
          api=protocol_of(request.path),
          convert=exchange.answer)


@app.route('/api/embeddings', methods=['POST'])
@app.route('/api/embed', methods=['POST'])
@app.route('/v1/embeddings', methods=['POST'])
@_unexpected_error_is_500
def embeddings_ollama():
    data = _json_object_body()
    _require_model_name(data)
    model_name = _request_model_name(data.get('model'))
    if is_gguf_model(model_name):
        return forward_request_to_llama_cpp_worker(request)

    if DEBUG_MODE:
        logger.debug(f"API embedding request data: {data}")

    route = ROUTES[request.path]
    keep_alive = _keep_alive(data) if route.has_keep_alive else None
    exchange = route.rkllm(data, model_name)
    data = exchange.body

    _refuse_rknn_model(data.get("model"), model_name, "embeddings")
    options = _model_options(model_name, _request_options(data))

    from rkllama.api.server_utils import EmbedEndpointHandler
    return EmbedEndpointHandler.handle_request(
        model_name=model_name,
        input_text=data['input'],
        truncate=data['truncate'],
        dimensions=data['dimensions'],
        normalize=data['normalize'],
        keep_alive=keep_alive,
        options=options,
        num_ctx=_request_num_ctx(data),
        api=protocol_of(request.path),
        convert=exchange.answer
    )


@app.route('/api/version', methods=['GET'])
def ollama_version():
    """The version of rkllama, not of the Ollama release whose API it follows."""
    return jsonify({
        "version": "0.0.77"
    }), 200


def _failure_outcome(error):
    """The outcome in the request log for an exception that ends a request."""
    from rkllama.api.server_utils import CLIENT_GONE_STATUS
    if isinstance(error, ApiError) and error.code == "timeout":
        return TIMED_OUT
    if isinstance(error, ApiError) and error.status == CLIENT_GONE_STATUS:
        return CLIENT_GONE
    return WORKER_DEAD if isinstance(error.__cause__, WorkerDeadError) else ERROR


@contextlib.contextmanager
def _traced_request(endpoint, model_name, path):
    """Log the start and the end line of a request (RequestTrace, with ``endpoint`` as the label) around the
    block. If the block sets ``owned_by_stream``, traced_stream logs the end line."""
    trace = RequestTrace(endpoint, model_name, protocol_of(path))
    trace.start()
    try:
        yield trace
    except BaseException as e:
        trace.end(_failure_outcome(e))
        raise
    if not trace.owned_by_stream:
        trace.end(FINISHED)


@contextlib.contextmanager
def _loaded_audio_model(endpoint, model_name):
    """Load the model if needed, and keep it marked busy for the block. Also logs the lines of
    _traced_request, and the duration contains the load."""
    from rkllama.api.server_utils import load_and_begin_request_or_error
    with _traced_request(endpoint, model_name, request.path) as trace:
        load_and_begin_request_or_error(model_name, request_id=trace.id)
        try:
            yield
        finally:
            variables.worker_manager_rkllm.end_request(model_name)


@app.route('/v1/images/generations', methods=['POST'])
@_unexpected_error_is_500
def generate_image_openai():
    data = _json_object_body()
    
    prompt = data.get('prompt')
    model_name = data.get('model', None)
    size = data.get('size')
    stream = data.get('stream', False)
    output_format = data.get('output_format')
    num_images = data.get('n')
    response_format = data.get('response_format', 'b64_json')

    # OpenAI parameters without an effect here
    background = data.get('background', None)
    moderation = data.get('moderation', None)
    output_compression = data.get('output_compression', None)
    partial_images = data.get('partial_images', None)
    quality = data.get('quality', None)
    style = data.get('style', None)
    user = data.get('user', None)

    # Extensions of rkllama, not in the OpenAI API (openapi.yaml, CreateImageRequest)
    seed = data.get('seed')
    num_inference_steps = data.get('num_inference_steps')
    guidance_scale = data.get('guidance_scale')
    
    
    model_name = _request_model_name(model_name)

    if num_images is None:
        num_images = 1
    if isinstance(num_images, bool) or not isinstance(num_images, int) or not 1 <= num_images <= 10:
        raise ApiError(400, "n must be an integer from 1 to 10", type="invalid_request_error", param="n")
    if output_format is None:
        output_format = "png"
    if output_format not in ("png", "jpeg", "webp", "gif"):
        raise ApiError(400, "output_format must be one of png, jpeg, webp, gif", type="invalid_request_error",
                       param="output_format")
    if seed is None:
        seed = random.randrange(2**32)
    elif isinstance(seed, bool) or not isinstance(seed, int):
        raise ApiError(400, "seed must be an integer or null", type="invalid_request_error", param="seed")
    if not isinstance(prompt, str):
        raise ApiError(400, "prompt must be a string", type="invalid_request_error", param="prompt")
    if size == "auto":
        size = None
    if size is not None and not (isinstance(size, str) and re.fullmatch("[1-9][0-9]*x[1-9][0-9]*", size)):
        raise ApiError(400, "size must be <width>x<height>, auto or null", type="invalid_request_error", param="size")
    if num_inference_steps is None:
        num_inference_steps = 4
    if type(num_inference_steps) is not int or num_inference_steps < 1:
        raise ApiError(400, "num_inference_steps must be a positive integer or null", type="invalid_request_error",
                       param="num_inference_steps")
    if guidance_scale is None:
        guidance_scale = 7.5
    if type(guidance_scale) not in (int, float):
        raise ApiError(400, "guidance_scale must be a number or null", type="invalid_request_error",
                       param="guidance_scale")

    if DEBUG_MODE:
        logger.debug(f"API OpenAI Generate Image request data: {data}")

    
    if not os.path.isdir(_model_dir(model_name)):
        raise _model_not_found(model_name)

    model_size = image_model_size(_model_dir(model_name))
    if size is None:
        size = model_size or "512x512"
    elif model_size not in (None, size):
        raise ApiError(400, f"size must be {model_size} for the model '{model_name}'", type="invalid_request_error",
                       param="size")

    # No load and no busy mark here: WorkerManager.generate_image does not use a worker. It starts
    # a new process for each image
    from rkllama.api.server_utils import GenerateImageEndpointHandler
    with _traced_request("image", model_name, request.path):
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
              guidance_scale=guidance_scale,
              base_url=request.host_url)


@app.route('/files/<model_name>/images/<file_name>', methods=['GET'])
def get_generated_image(model_name, file_name):
    
    model_dir = _model_dir(model_name)

    file_path = os.path.join(model_dir, "images", file_name)

    # Also False for a directory, "." and "..", a NUL byte and a name that is too long. send_file
    # raises an exception for each of them
    if not os.path.isfile(file_path):
        raise ApiError(404, "Image not found", type="invalid_request_error")

    return send_file(file_path, as_attachment=True)


def _speech_fields(data, model_name):
    """The fields of a speech request for the handler. Null counts as missing. A missing response_format is
    mp3 for a Piper voice, as in OpenAI, and wav for MMS-TTS, as in Ollama (server/speech.go). Raises
    ApiError 400 for a value outside of the OpenAI API (openapi.yaml, CreateSpeechRequest), for an empty
    input, `sse` and a custom voice object, which rkllama does not support, and for a format that needs
    ffmpeg if the server does not have it."""
    def refuse(param, message):
        raise ApiError(400, message, type="invalid_request_error", param=param)

    text = data.get('input')
    if not isinstance(text, str) or not 1 <= len(text) <= 4096:
        refuse("input", "input must be a string of 1 to 4096 characters")
    voice = data.get('voice')
    if voice is not None and not isinstance(voice, str):
        refuse("voice", "voice must be a string")
    response_format = data.get('response_format')
    if response_format is None:
        from rkllama.api.tts import PIPER, check_tts_model_type
        try:
            response_format = "mp3" if check_tts_model_type(_model_dir(model_name)) == PIPER else "wav"
        except FileNotFoundError:
            # Not a voice. The load or the worker answers the error
            response_format = "wav"
    if response_format not in ("mp3", "opus", "aac", "flac", "wav", "pcm"):
        refuse("response_format", "response_format must be one of mp3, opus, aac, flac, wav, pcm")
    if response_format not in ("wav", "pcm") and not shutil.which("ffmpeg"):
        refuse("response_format", f"response_format {_quote(response_format)} needs the program ffmpeg, "
                                  "which the server does not have, use wav or pcm")
    speed = data.get('speed')
    if speed is not None and (type(speed) not in (int, float) or not 0.25 <= speed <= 4):
        refuse("speed", "speed must be a number from 0.25 to 4.0")
    stream_format = data.get('stream_format')
    if stream_format is None:
        stream_format = "audio"
    if stream_format == "sse":
        refuse("stream_format", "Streaming not supported yet for audio generation")
    if stream_format != "audio":
        refuse("stream_format", "stream_format must be audio")
    return dict(input=text, voice=voice, response_format=response_format, stream_format=stream_format, speed=speed)


@app.route('/v1/audio/speech', methods=['POST'])
@_unexpected_error_is_500
def generate_speech_openai():
    data = _json_object_body()
    
    model_name = data.get('model', None)
    
    # An OpenAI parameter without an effect here
    instructions = data.get('instructions', None)

    model_name = _request_model_name(model_name)

    if DEBUG_MODE:
        logger.debug(f"API OpenAI Generate Speech request data: {data}")

    _refuse_rkllm_and_gguf_model(data.get("model"), model_name, "speech")
    fields = _speech_fields(data, model_name)

    from rkllama.api.server_utils import GenerateSpeechEndpointHandler
    with _loaded_audio_model("speech", model_name):
        return GenerateSpeechEndpointHandler.handle_request(
              model_name=model_name,
              **fields)


def _audio_text_format(form):
    """The `response_format` of a transcription or translation form, "json" if it is missing or empty
    (Ollama server/transcription.go, parseAudioTextForm). Raises ApiError 400 for any other value than
    "json" and "text"."""
    response_format = form.get('response_format') or "json"
    if response_format not in ("json", "text"):
        raise ApiError(400, f"response_format {_quote(response_format)} is not supported, use json or text",
                       type="invalid_request_error", param="response_format")
    return response_format


def _audio_language(form, model_name):
    """The `language` of a transcription or translation form: the Whisper code for a Whisper model, and
    the unchanged value for any other model, which ignores it. Raises ApiError 400 for a language that
    Whisper does not know."""
    from rkllama.api.stt import WHISPER, check_stt_model_type, whisper_language
    language = form.get('language')
    if not language or check_stt_model_type(_model_dir(model_name)) != WHISPER:
        return language
    code = whisper_language(language)
    if code is None:
        raise ApiError(400, f'unsupported language {_quote(language)}, use an ISO 639-1 code such as "en"',
                       type="invalid_request_error", param="language")
    return code


def _audio_file(file):
    """The content of the uploaded file of a transcription or translation form. Raises ApiError if it is
    too large or not usable."""
    from rkllama.api.audio_input import MAX_BYTES, audio_problem
    data = file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ApiError(413, f"audio uploads are limited to {MAX_BYTES >> 20} MB", param="file")
    problem = audio_problem(data)
    if problem:
        raise ApiError(400, problem, type="invalid_request_error", param="file")
    return data


@app.route('/v1/audio/transcriptions', methods=['POST'])
@_unexpected_error_is_500
def generate_transcriptions_openai():
    form = request.form

    if "file" not in request.files:
        raise ApiError(400, "file field missing", type="invalid_request_error", param="file")
    
    file = request.files["file"]
    model_name = form.get('model', None)
    stream = form.get('stream', False)
    
    # OpenAI parameters without an effect here
    chunking_strategy = form.get('chunking_strategy', None)
    known_speaker_names = form.get('known_speaker_names', None)
    known_speaker_references = form.get('known_speaker_references', None)
    prompt = form.get('prompt', None)
    temperature = form.get('temperature', None)
    timestamp_granularities = form.get('timestamp_granularities', None)

    model_name = _request_model_name(model_name)

    try:
        stream = strtobool(stream) if bool(stream) else False
    except ValueError as e:
        raise ApiError(400, "stream must be true or false", type="invalid_request_error", param="stream") from e

    if DEBUG_MODE:
        logger.debug(f"API OpenAI Generate Transcription request data: {form}")

    _refuse_rkllm_and_gguf_model(form.get("model"), model_name, "audio input")
    if stream:
        raise ApiError(400, "Streaming not supported yet for audio transcription", type="invalid_request_error",
                       param="stream")
    response_format = _audio_text_format(form)
    language = _audio_language(form, model_name)
    if form.get('to_language'):
        raise ApiError(400, "to_language is only supported for translations", type="invalid_request_error",
                       param="to_language")
    file = _audio_file(file)

    from rkllama.api.server_utils import GenerateTranscriptionsEndpointHandler
    with _loaded_audio_model("transcription", model_name):
        return GenerateTranscriptionsEndpointHandler.handle_request(
              model_name=model_name,
              file=file,
              language=language,
              response_format=response_format)


@app.route('/v1/audio/translations', methods=['POST'])
@_unexpected_error_is_500
def generate_translations_openai():
    form = request.form

    if "file" not in request.files:
        raise ApiError(400, "file field missing", type="invalid_request_error", param="file")
    
    file = request.files["file"]
    model_name = form.get('model', None)
    
    # OpenAI parameters without an effect here
    prompt = form.get('prompt', None)
    temperature = form.get('temperature', None)
    
    model_name = _request_model_name(model_name)

    _refuse_rkllm_and_gguf_model(form.get("model"), model_name, "audio input")

    from rkllama.api.stt import WHISPER, check_stt_model_type, whisper_language
    if check_stt_model_type(_model_dir(model_name)) != WHISPER:
        raise ApiError(400, f"Model '{model_name}' cannot translate audio, only a Whisper model can",
                       type="invalid_request_error", param="model")
    response_format = _audio_text_format(form)
    language = _audio_language(form, model_name)
    to_language = form.get('to_language')
    if to_language and whisper_language(to_language) != "en":
        raise ApiError(400, f"unsupported to_language {_quote(to_language)}, a Whisper model translates only to English",
                       type="invalid_request_error", param="to_language")
    file = _audio_file(file)

    if DEBUG_MODE:
        logger.debug(f"API OpenAI Generate Transcription request data: {form}")

    from rkllama.api.server_utils import GenerateTranslationsEndpointHandler
    with _loaded_audio_model("translation", model_name):
        return GenerateTranslationsEndpointHandler.handle_request(
              model_name=model_name,
              file=file,
              language=language,
              response_format=response_format)



def _embed_text(data):
    """The `input` of an embed request: a text, a list of texts, or None if it is missing or null.
    Raises ApiError 400 for any other value, also for token ids (Ollama server/routes.go,
    EmbedHandler). Ollama also accepts objects with text, image or audio, rkllama does not."""
    text = data.get("input")
    texts = text if isinstance(text, list) else [text]
    if text is not None and not all(isinstance(item, str) for item in texts):
        raise ApiError(400, "invalid input type", type="invalid_request_error", param="input")
    return text


def _is_raw(data):
    """The `raw` of a generate request, False if it is missing or null. Raises ApiError 400 for a wrong
    type (Ollama api/types.go, GenerateRequest)."""
    raw = data.get("raw")
    if raw is not None and not isinstance(raw, bool):
        raise ApiError(400, "raw must be a boolean", type="invalid_request_error", param="raw")
    return bool(raw)


def _request_stream(data, default):
    """The `stream` of a chat or generate request, ``default`` if it is missing or null: True on /api,
    False on /v1. Raises ApiError 400 for a wrong type (Ollama api/types.go, GenerateRequest and
    ChatRequest; openai/openai.go, ChatCompletionRequest and CompletionRequest)."""
    stream = data.get("stream")
    if stream is None:
        return default
    if not isinstance(stream, bool):
        raise ApiError(400, "stream must be a boolean", type="invalid_request_error", param="stream")
    return stream


def _prompt_text(data):
    """The `prompt` of a request, None if it is missing or null. Raises ApiError 400 if it is not one
    text (Ollama api/types.go, GenerateRequest and EmbeddingRequest; openai/openai.go,
    CompletionRequest)."""
    text = data.get("prompt")
    if text is not None and not isinstance(text, str):
        raise ApiError(400, "prompt must be a string", type="invalid_request_error", param="prompt")
    return text


def _text_field(fields, name, param):
    """The text in ``fields[name]``, "" if it is missing or null. Raises ApiError 400 for any other value
    (Ollama api/types.go, GenerateRequest and Message; openai/openai.go, CompletionRequest and
    ResponseFormat)."""
    text = fields.get(name)
    if text is None:
        return ""
    if not isinstance(text, str):
        raise ApiError(400, f"{name} must be a string", type="invalid_request_error", param=param)
    return text


def _base64_text(text):
    """The base64 text without its line breaks, None if ``text`` is not valid base64. As in Ollama, line
    breaks are valid and unused bits in the last character are too (Go encoding/base64, StdEncoding)."""
    text = text.replace("\r", "").replace("\n", "")
    return text if len(text) % 4 == 0 and re.fullmatch("[A-Za-z0-9+/]*={0,2}", text) else None


def _check_images(fields, param):
    """Remove `images` from ``fields`` if they are null, else remove the line breaks in each image.
    Raises ApiError 400 if they are not a list of base64 texts (Ollama api/types.go, GenerateRequest,
    Message and ImageData)."""
    images = fields.get("images")
    if images is None:
        fields.pop("images", None)
    elif not isinstance(images, list) or not all(isinstance(image, str) for image in images):
        raise ApiError(400, "images must be a list of strings", type="invalid_request_error", param=param)
    else:
        fields["images"] = [_base64_text(image) for image in images]
        if None in fields["images"]:
            raise ApiError(400, "illegal base64 data", type="invalid_request_error", param=param)


def _image_data_url(url, param):
    """The data URL of a /v1 image without line breaks and with an image type, which llama-server needs.
    Raises ApiError 400 for any other value (Ollama openai/openai.go, FromChatRequest and
    decodeImageURL)."""
    if not isinstance(url, str):
        raise ApiError(400, "invalid message format", type="invalid_request_error", param=param)
    if url.startswith(("http://", "https://")):
        raise ApiError(400, "image URLs are not currently supported, please use base64 encoded data instead",
                       type="invalid_request_error", param=param)
    match = re.fullmatch("data:(?:image/(jpeg|jpg|png|webp))?;base64,(.*)", url, re.DOTALL)
    data = _base64_text(match[2]) if match else None
    if data is None:
        raise ApiError(400, "invalid image input", type="invalid_request_error", param=param)
    return f"data:image/{match[1] or 'jpeg'};base64,{data}"


def _check_image_parts(parts, param):
    """Check in place each `image_url` part in ``parts``, one part or a list. Any other value stays as it is."""
    for part in parts if isinstance(parts, list) else [parts]:
        if isinstance(part, dict) and part.get("type") == "image_url":
            _check_image_part(part, param)


def _check_image_part(part, param):
    """Change the image of an `image_url` part, a text or an object with `url`, to an object with a checked
    `url` (Ollama openai/openai.go, FromChatRequest)."""
    image = part.get("image_url")
    part["image_url"] = {"url": _image_data_url(image.get("url") if isinstance(image, dict) else image, param)}


def _check_media_parts(items, param):
    """Check in place the lists of parts in the `content` of ``items``, one object or a list, because
    llama-server opens a URL or a file in an image, an audio or a video. Raises ApiError 400 for each part
    that is not a text, an image or audio (Ollama openai/openai.go, FromChatRequest)."""
    for item in items if isinstance(items, list) else [items]:
        content = item.get("content") if isinstance(item, dict) else None
        for part in content if isinstance(content, list) else []:
            kind = part.get("type") if isinstance(part, dict) else None
            if kind == "image_url":
                _check_image_part(part, param)
            elif kind == "input_audio":
                audio = part.get("input_audio")
                data = audio.get("data") if isinstance(audio, dict) else None
                data = _base64_text(data) if isinstance(data, str) else None
                if data is None:
                    raise ApiError(400, "invalid input_audio base64 data", type="invalid_request_error", param=param)
                audio["data"] = data
            elif kind != "text":
                raise ApiError(400, "invalid message format", type="invalid_request_error", param=param)


def _check_messages(messages):
    """Check the list of messages of a chat request, except their content, whose rule depends on the
    route. Changes a missing or null `role` to "" and removes null `images`, both in place. Raises
    ApiError 400 for a wrong type (Ollama api/types.go, Message)."""
    for message in messages:
        if not isinstance(message, dict):
            raise ApiError(400, "each message must be an object", type="invalid_request_error", param="messages")
        message["role"] = _text_field(message, "role", "messages")
        _check_images(message, "messages")


def _embed_dimensions(data):
    """The `dimensions` of an embed request, 0 (the full vector) if it is missing or null. Raises
    ApiError 400 if it is not an integer of 64 bits (Ollama api/types.go, EmbedRequest)."""
    dimensions = data.get("dimensions")
    if dimensions is None:
        return 0
    if type(dimensions) is not int:
        raise ApiError(400, "dimensions must be an integer", type="invalid_request_error", param="dimensions")
    if not -2 ** 63 <= dimensions < 2 ** 63:
        raise ApiError(400, "dimensions must fit into 64 bits", type="invalid_request_error", param="dimensions")
    return dimensions


def _embed_truncate(data):
    """The `truncate` of an embed request, True if it is missing or null. Raises ApiError 400 if it is
    not a boolean (Ollama api/types.go, EmbedRequest)."""
    truncate = data.get("truncate")
    if truncate is None:
        return True
    if not isinstance(truncate, bool):
        raise ApiError(400, "truncate must be a boolean", type="invalid_request_error", param="truncate")
    return truncate


def _embed_encoding_format(data):
    """The `encoding_format` of a /v1/embeddings request: "float" or "base64". Missing, null and ""
    are "float", and the letter case does not matter. Raises ApiError 400 for any other value (Ollama
    middleware/openai.go, EmbeddingsMiddleware)."""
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


def _openai_to_ollama_stream(lines, model_name, reshape=lambda chunk: chunk):
    converter = OpenAIToOllamaStreamConverter(model_name)
    for line in lines:
        for chunk in converter.process_line(line):
            yield json.dumps(reshape(chunk))


@dataclass(frozen=True)
class Exchange:
    """One request in the format of its backend, and the way back for the answer. A translator makes one
    for each request, so the two functions can use the fields of the request. Errors of the backend do
    not go through them."""
    body: dict
    # Whether the client gets a stream. llama-server reads only the ``stream`` of ``body``, so for a
    # .gguf model both must be equal
    stream: bool = False
    # Answer of the backend -> answer of the route. For an endpoint handler: a (Response, status) tuple,
    # or with ``stream`` also a Response. A tuple with ``stream`` means that the request only loaded the
    # model (status 200) or that the client left before the first token (499). For llama-server: the
    # JSON, or with ``stream`` an iterable of all lines. The lines are without the newline, and the
    # proxy adds one to each line
    answer: Callable = lambda answer: answer
    # done_reason -> answer of the route, for a request that only loads the model, or unloads it with
    # ``unload``, because it has no prompt, messages or input (Ollama server/routes.go, GenerateHandler,
    # ChatHandler, EmbedHandler and EmbeddingsHandler). The backend does not get ``body``, and
    # ``stream`` and ``answer`` have no effect. None: the request goes to the backend. For an .rkllm
    # model it has an effect only with ``unload``. The endpoint handler answers a load itself, and that
    # answer goes through ``answer``
    empty_answer: Optional[Callable] = None
    # Unload the model instead of the load (GenerateHandler and ChatHandler). ``empty_answer`` must
    # then return JSON data, not a Response
    unload: bool = False


# The endpoint handlers of server_utils.py take the fields of Ollama

def _generate_to_rkllm(data, model_name):
    _prompt_text(data)
    _text_field(data, "suffix", "suffix")
    _text_field(data, "system", "system")
    _check_images(data, "images")
    stream = _request_stream(data, default=True)
    # A model that does not exist goes on to the handler, so the request gets an error
    if _keep_alive_is_zero(data) and _has_no_prompt(data) and os.path.isdir(_model_dir(model_name)):
        return Exchange(data, empty_answer=lambda done_reason: ollama_empty_answer(model_name, done_reason), unload=True)
    return Exchange(data, stream=stream)


def _chat_to_rkllm(data, model_name):
    messages = data.get("messages")
    if messages is not None:
        if not isinstance(messages, list):
            raise ApiError(400, "messages must be a list", type="invalid_request_error", param="messages")
        _check_messages(messages)
        for message in messages:
            message["content"] = _text_field(message, "content", "messages")
    # `system` and `images` beside the messages are extensions of rkllama
    _text_field(data, "system", "system")
    _check_images(data, "images")
    stream = _request_stream(data, default=True)
    # As in _generate_to_rkllm
    if _keep_alive_is_zero(data) and _has_no_messages(data) and os.path.isdir(_model_dir(model_name)):
        return Exchange(data, empty_answer=lambda done_reason: ollama_empty_answer(model_name, done_reason, is_chat=True),
                        unload=True)
    return Exchange(data, stream=stream)


def _completions_to_rkllm(data, model_name):
    if DEBUG_MODE:
        logger.debug(f"API OpenAI completions request data: {data}")
    # Only one text, as in Ollama (openai/openai.go, CompletionRequest, which has no keep_alive). OpenAI
    # also takes a list of texts and token ids (openapi.yaml, CreateCompletionRequest)
    _prompt_text(data)
    suffix = _text_field(data, "suffix", "suffix")
    stream = _request_stream(data, default=False)
    include_usage = _include_usage(data)
    _check_token_limits(data, "max_tokens")
    _check_stop_texts(data)
    _check_image_parts(data.get("images"), "images")
    data = openai_to_ollama_generate_request(data)
    data['suffix'] = suffix
    return Exchange(data, stream=stream,
                    answer=lambda answer: openai_answer(answer, stream, is_chat=False, include_usage=include_usage))


def _parse_tool_call_arguments(messages):
    """Changes the arguments of each tool call in ``messages`` in place from a string that holds JSON
    to an object, as Ollama does (openai/openai.go, FromCompletionToolCall). Unlike in Ollama,
    arguments that are already an object are valid."""
    for message in messages:
        tool_calls = message.get('tool_calls') if isinstance(message, dict) else None
        for call in tool_calls if isinstance(tool_calls, list) else []:
            function = call.get('function') if isinstance(call, dict) else None
            arguments = function.get('arguments') if isinstance(function, dict) else None
            if isinstance(arguments, str):
                try:
                    arguments = _strict_json_loads(arguments)
                except (ValueError, RecursionError):
                    arguments = None
            if not isinstance(arguments, dict):
                raise ApiError(400, "invalid tool call arguments", type="invalid_request_error", param="messages")
            function['arguments'] = arguments


def _chat_completions_to_rkllm(data, model_name):
    if DEBUG_MODE:
        logger.debug(f"API OpenAI chat request data: {data}")
    # An error, not a load as on /api/chat (Ollama middleware/openai.go, ChatMiddleware)
    messages = data.get('messages')
    if not isinstance(messages, list) or not messages:
        raise ApiError(400, "Missing messages", type="invalid_request_error", param="messages")
    _check_messages(messages)
    _check_media_parts(messages, "messages")
    for message in messages:
        # A string or null, for a message of any role (Ollama openai/openai.go, Message)
        if not isinstance(message.get('reasoning'), (str, type(None))):
            raise ApiError(400, "reasoning must be a string", type="invalid_request_error", param="messages")
        # The content is only optional if the message has tool calls, also an empty list of them
        # (Ollama openai/openai.go, FromChatRequest)
        content = message.get('content')
        if isinstance(content, list):
            for part in content:
                if part["type"] == "input_audio":
                    raise ApiError(400, "rkllama does not support audio in a chat", type="invalid_request_error", param="messages")
                if part["type"] == "text" and not isinstance(part.get("text"), str):
                    raise ApiError(400, "invalid message format", type="invalid_request_error", param="messages")
        elif not isinstance(content, str):
            if message.get('tool_calls') is None:
                raise ApiError(400, f"invalid message content type: {_go_type(content)}", type="invalid_request_error", param="messages")
            message['content'] = ""
    _parse_tool_call_arguments(messages)
    think = _think_from_reasoning(data)
    format_spec = _format_from_response_format(data)
    stream = _request_stream(data, default=False)
    include_usage = _include_usage(data)
    _check_token_limits(data, "max_tokens", "max_completion_tokens")
    data = openai_to_ollama_chat_request(data)
    if think is not None:
        data['think'] = think
    data['format'] = format_spec
    return Exchange(data, stream=stream,
                    answer=lambda answer: openai_answer(answer, stream, is_chat=True, include_usage=include_usage))


def _embed_to_rkllm(data, model_name):
    return Exchange(dict(data, dimensions=_embed_dimensions(data), truncate=_embed_truncate(data), normalize=True,
                         input=_embed_text(data)))


def _legacy_embed_to_rkllm(data, model_name):
    def answer(result):
        # One vector and no other field (Ollama api/types.go, EmbeddingResponse)
        response, code = result
        embeddings = json.loads(response.get_data())["embeddings"]
        return jsonify({"embedding": embeddings[0] if embeddings else []}), code

    # /api/embeddings has no dimensions field (Ollama api/types.go, EmbeddingRequest) and does not scale
    # the vector (server/routes.go, EmbeddingsHandler)
    return Exchange(dict(data, dimensions=0, truncate=_embed_truncate(data), normalize=False, input=_prompt_text(data)),
                    answer=answer)


def _embeddings_to_rkllm(data, model_name):
    dimensions = _embed_dimensions(data)
    encoding_format = _embed_encoding_format(data)
    truncate = _embed_truncate(data)
    text = _embed_text(data)
    # "" is one empty text. Missing, null and [] are an error (Ollama middleware/openai.go,
    # EmbeddingsMiddleware)
    if text == "":
        text = [""]
    if not text:
        raise ApiError(400, "invalid input", type="invalid_request_error", param="input")

    def answer(result):
        response, code = result
        return handle_ollama_embedding_response(response, encoding_format), code

    return Exchange(dict(data, dimensions=dimensions, truncate=truncate, normalize=True, input=text), answer=answer)


# llama-server takes the fields of OpenAI

def _openai_to_llama_server(data, model_name):
    return Exchange(data, stream=data.get("stream", False))


def _chat_completions_to_llama_server(data, model_name):
    _check_media_parts(data.get("messages"), "messages")
    return _openai_to_llama_server(data, model_name)


def _embeddings_to_llama_server(data, model_name):
    # llama-server takes both fields, and an object in them can have a content like that of a message
    # (rk-llama.cpp, tools/server/server-context.cpp, handle_embeddings_impl)
    for field in ("input", "content"):
        _check_media_parts(data.get(field), field)
    return _openai_to_llama_server(data, model_name)


def _completions_to_llama_server(data, model_name):
    if not _has_no_prompt(data):
        return _openai_to_llama_server(data, model_name)
    stream = _request_stream(data, default=False)
    include_usage = _include_usage(data)

    def empty_answer(done_reason):
        answer = openai_answer((jsonify(ollama_empty_answer(model_name, done_reason)), 200), stream, is_chat=False,
                               include_usage=include_usage)
        return answer if stream else answer[0]

    return Exchange(data, stream=stream, empty_answer=empty_answer)


def _chat_to_llama_server(data, model_name):
    stream = _request_stream(data, default=True)
    # Before the test for messages, because a wrong keep_alive is always a 400
    unload = _keep_alive_is_zero(data)
    if _has_no_messages(data):
        return Exchange(data, empty_answer=lambda done_reason: ollama_empty_answer(model_name, done_reason, is_chat=True),
                        unload=unload)
    # llama-server reads a list as parts, and a part can be a URL
    _text_field(data, "system", "system")
    for message in data["messages"]:
        _text_field(message, "content", "messages")
        _check_images(message, "messages")
    convert = _openai_to_ollama_stream if stream else openai_to_ollama_response
    return Exchange(ollama_to_openai_chat(dict(data, stream=stream)), stream=stream,
                    answer=lambda upstream: convert(upstream, model_name))


def _generate_to_llama_server(data, model_name):
    prompt = _prompt_text(data)
    # llama-server reads a list as parts, and a part can be a URL
    _text_field(data, "system", "system")
    _check_images(data, "images")
    stream = _request_stream(data, default=True)
    # Before the test for a prompt, because a wrong keep_alive is always a 400
    unload = _keep_alive_is_zero(data)
    if not prompt:
        return Exchange(data, empty_answer=lambda done_reason: ollama_empty_answer(model_name, done_reason),
                        unload=unload)
    message = {"role": "user", "content": prompt}
    if data.get("images"):
        message["images"] = data["images"]

    def answer(upstream):
        if stream:
            return _openai_to_ollama_stream(upstream, model_name, ollama_chat_to_generate)
        return ollama_chat_to_generate(openai_to_ollama_response(upstream, model_name))

    return Exchange(ollama_to_openai_chat(dict(data, messages=[message], tools=None, stream=stream)), stream=stream,
                    answer=answer)


def _embed_to_llama_server(data, model_name):
    text = _embed_text(data)
    if not text:
        return Exchange(data, empty_answer=lambda done_reason: {"model": model_name, "embeddings": []})
    return Exchange({"input": text},
                    answer=lambda upstream: openai_embeddings_to_ollama(upstream, model_name, legacy=False))


def _legacy_embed_to_llama_server(data, model_name):
    text = _prompt_text(data)
    if not text:
        return Exchange(data, empty_answer=lambda done_reason: {"embedding": []})
    return Exchange({"input": text},
                    answer=lambda upstream: openai_embeddings_to_ollama(upstream, model_name, legacy=True))


@dataclass(frozen=True)
class RouteTranslators:
    """The translators of one route, one for each backend: (client body, model name) -> Exchange. They
    run before the model loads, so they can raise an ApiError 400."""
    rkllm: Callable
    # The proxy sets the `model` of the body to the model name
    llama_server: Callable
    # Endpoint of llama-server that gets the body
    upstream_path: str
    # Label of the request log, the same as that of the endpoint handler for an .rkllm model
    endpoint: str
    # Whether the request has the field in Ollama (api/types.go, and openai/openai.go for /v1)
    has_keep_alive: bool = True


ROUTES = {
    "/api/chat": RouteTranslators(_chat_to_rkllm, _chat_to_llama_server, "/v1/chat/completions", "chat"),
    "/api/generate": RouteTranslators(_generate_to_rkllm, _generate_to_llama_server, "/v1/chat/completions", "generate"),
    "/api/embed": RouteTranslators(_embed_to_rkllm, _embed_to_llama_server, "/v1/embeddings", "embed"),
    "/api/embeddings": RouteTranslators(_legacy_embed_to_rkllm, _legacy_embed_to_llama_server, "/v1/embeddings", "embed"),
    "/v1/chat/completions": RouteTranslators(_chat_completions_to_rkllm, _chat_completions_to_llama_server, "/v1/chat/completions", "chat"),
    "/v1/completions": RouteTranslators(_completions_to_rkllm, _completions_to_llama_server, "/v1/completions", "generate",
                                        has_keep_alive=False),
    "/v1/embeddings": RouteTranslators(_embeddings_to_rkllm, _embeddings_to_llama_server, "/v1/embeddings", "embed",
                                       has_keep_alive=False),
}


def _llama_server_error_message(text):
    """The message of an error of llama-server: `error.message`, or `error` if that is a string. If
    neither gives a message, the whole text. None if the text is not a JSON object with an `error`
    that is set."""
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
    """The ApiError for an HTTP error answer of llama-server, with the same status. Logs the whole body,
    because the client gets only the message."""
    status = response.status_code
    body = response.content.decode("utf-8", errors="replace")
    logger.error(f"llama-server answered HTTP {status} for model '{model_name}': {body}")
    message = _llama_server_error_message(body) or body.strip() or f"llama-server answered HTTP {status} without a message"
    return ApiError(status, message, type=_error_type(status))


class LlamaServerStreamError(Exception):
    """An error event of llama-server in a running stream. The text is the message of the event."""


def _is_timeout(error):
    """True for each timeout of requests. While it connects or waits for the HTTP headers, that is a
    requests.Timeout. Else it is a requests.ConnectionError, and its first argument is an exception of
    urllib3: a ReadTimeoutError after the headers, or a ProtocolError with a socket.timeout while requests
    sends the body."""
    if isinstance(error, requests.Timeout):
        return True
    cause = error.args[0] if isinstance(error, requests.ConnectionError) and error.args else None
    return isinstance(cause, ReadTimeoutError) or (
        isinstance(cause, ProtocolError) and any(isinstance(arg, socket.timeout) for arg in cause.args))


def _llama_server_failure(error, model_name, worker, trace):
    """The ApiError for an exception while rkllama asks llama-server or reads its answer. A refused or
    broken connection also flags ``worker``, the Worker object that this request used, so that the next
    request waits for the exit of a crashed llama-server and loads the model again.

    Sets the outcome with a plain assignment, because a stream can fail after its last line."""
    if _is_timeout(error):
        from rkllama.api.server_utils import worker_timeout_error
        trace.outcome = TIMED_OUT
        return worker_timeout_error(model_name, int(rkllama.config.get("model", "max_seconds_waiting_worker_response")))
    trace.outcome = ERROR
    if isinstance(error, (requests.ConnectionError, requests.exceptions.ChunkedEncodingError)):
        trace.outcome = WORKER_DEAD
        worker.pipe_closed_without_result = True
    return ApiError(500, INTERNAL_ERROR_MESSAGE)


def _usage_tokens(answer, endpoint):
    """The ``tokens`` of the request log from an answer or a stream chunk of llama-server. None if it has no
    usable count."""
    usage = answer.get("usage") if isinstance(answer, dict) else None
    tokens = usage.get("prompt_tokens" if endpoint == "embed" else "completion_tokens") if isinstance(usage, dict) else None
    return tokens if type(tokens) is int else None


def _stream_line_tokens(line, endpoint):
    # The text test saves the JSON parsing of a line without usage data
    if '"usage"' not in line:
        return None
    try:
        return _usage_tokens(json.loads(line.removeprefix("data:")), endpoint)
    except (ValueError, RecursionError):
        return None


def _completes_answer(line, openai):
    """True for the line after which a client has the whole answer and can close the stream."""
    if openai:
        return line == "data: [DONE]"
    return '"done": true' in line and json.loads(line)["done"]


def forward_request_to_llama_cpp_worker(request):
    """Answer a request for a .gguf model through its llama-server, and load the model first if needed.
    The caller has checked that the body is a JSON object with a valid model name."""
    data = request.get_json(force=True)
    model_name = _request_model_name(data.get('model'))
    if DEBUG_MODE:
        logger.debug(f"API {request.path} received with request data: {data}")

    route = ROUTES[request.path]
    keep_alive = _keep_alive(data) if route.has_keep_alive else None
    exchange = route.llama_server(data, model_name)

    if not rkllama.config.get_path("llamacpp"):
        logger.error("The folder of llama-server is not set. Start rkllama_server with the flag --llamacpp <folder>")
        raise ApiError(500, "Missing llama-server. Must set with the flag --llamacpp when start the rkllama_server")

    if exchange.unload:
        return _unload_answer(model_name, exchange.empty_answer)

    if get_gguf_model_path(model_name) is None:
        raise ApiError(500, f"No model file found in '{model_name}' directory")
    data = dict(exchange.body, model=model_name)

    with _traced_request(route.endpoint, model_name, request.path) as trace:
        return _ask_llama_server(route, exchange, data, model_name, keep_alive, trace)


def _ask_llama_server(route, exchange, data, model_name, keep_alive, trace):
    """Load the model if needed, send ``data`` to its llama-server and return the answer of the route."""
    from rkllama.api.server_utils import load_and_begin_request_or_error
    from rkllama.api.format_utils import ollama_stream_error_to_openai, OPENAI_STREAM_DONE
    # Outside the try: if this call raises, there is no busy mark for the finally to release. Nothing
    # between this call and the try may raise, because the busy mark would stay
    load_and_begin_request_or_error(model_name, request_id=trace.id)
    released_by_stream = False

    try:
        # None if the model was unloaded since the busy mark. The shutdown, the removal of a dead
        # worker and an API unload past its time limit also remove a busy model
        worker = variables.worker_manager_rkllm.workers.get(model_name)
        if worker is None:
            raise ApiError(500, f"Model '{model_name}' is not loaded (it may have been unloaded meanwhile). Try again.")

        if keep_alive is not None:
            variables.worker_manager_rkllm.set_keep_alive(model_name, keep_alive)

        if exchange.empty_answer:
            trace.tokens = 0
            return exchange.empty_answer("load"), 200

        proxy_route_url = f"http://localhost:{worker.worker_model_info.llama_cpp_port}{route.upstream_path}"
        logger.debug(f"Routing request to llama.cpp whith this URL: {proxy_route_url} with this data:\n{data}")

        variables.worker_manager_rkllm.update_last_call_for_model(model_name)

        headers = {
            "Authorization": f"Bearer NOT_IN_USE",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }
     
        # Also for a stream, the call runs before the Response exists. So a failed connection or an
        # error answer of llama-server gets an HTTP error status, not a stream with status 200
        response = requests.post(
            proxy_route_url,
            json=data,
            headers=headers,
            timeout=int(rkllama.config.get("model", "max_seconds_waiting_worker_response")),
            stream=exchange.stream
        )

        if response.status_code >= 400 or not exchange.stream:
            with response:
                if response.status_code >= 400:
                    raise _llama_server_api_error(response, model_name)

                content = response.content
                content = content.decode("utf-8")
                content = json.loads(content)
                logger.debug(f"Llama.cpp original response: {content}")
                trace.tokens = _usage_tokens(content, trace.endpoint)
                content = exchange.answer(content)
                logger.debug("Llama.cpp answer to the client: %s", content)

                return content, response.status_code

        openai = trace.api == OPENAI

        def upstream_lines():
            for line in response.iter_lines():
                variables.worker_manager_rkllm.update_expiration_date_for_model(model_name)
                line = line.decode("utf-8")
                # llama-server ends a failed stream with the event data: {"error": {...}}. The text
                # test saves the JSON parsing of a line that cannot be this event
                if line.startswith("data:") and '"error"' in line:
                    message = _llama_server_error_message(line[len("data:"):].strip())
                    if message is not None:
                        logger.error(f"llama-server ended the stream of model '{model_name}' with an error: {line}")
                        raise LlamaServerStreamError(message)
                tokens = _stream_line_tokens(line, trace.endpoint)
                if tokens is not None:
                    trace.tokens = tokens
                yield line

        def error_frame(message):
            # An error line on /api (Ollama docs/api/errors.mdx, "Errors that occur while streaming"),
            # an error event and [DONE] on /v1 (Ollama middleware/openai.go, writeMidStreamError)
            error = {"error": message}
            if openai:
                return f"data: {json.dumps(ollama_stream_error_to_openai(error))}\n\n{OPENAI_STREAM_DONE}"
            return f"{json.dumps(error)}\n"

        def generate_and_release():
            try:
                with response:
                    for line in exchange.answer(upstream_lines()):
                        logger.debug(f"Llama.cpp stream line to the client: {line}")
                        # Before the yield, because the client can close the stream at this line
                        if _completes_answer(line, openai):
                            trace.set_outcome(FINISHED)
                        yield f"{line}\n"
                trace.set_outcome(FINISHED)
            except LlamaServerStreamError as e:
                trace.outcome = ERROR
                yield error_frame(str(e))
            except ToolCallArgumentsError as e:
                trace.outcome = ERROR
                logger.error(f"The answer for model '{model_name}' failed: {e}")
                yield error_frame(str(e))
            except Exception as e:
                logger.exception(f"The llama-server stream of model '{model_name}' failed")
                yield error_frame(_llama_server_failure(e, model_name, worker, trace).message)
            finally:
                variables.worker_manager_rkllm.end_request(model_name)

        released_by_stream = trace.owned_by_stream = True
        return Response(stream_with_context(traced_stream(trace, generate_and_release())),
                        mimetype="text/event-stream" if openai else "application/x-ndjson")

    except ApiError:
        raise
    except ToolCallArgumentsError as e:
        logger.error(f"The answer for model '{model_name}' failed: {e}")
        raise ApiError(500, str(e)) from e
    except Exception as e:
        logger.exception(f"Error routing to llama-server for model '{model_name}': {e}")
        raise _llama_server_failure(e, model_name, worker, trace) from e
    finally:
        if not released_by_stream:
            variables.worker_manager_rkllm.end_request(model_name)


@app.route('/', methods=['GET'])
def default_route():
    # The text of Ollama for this path (server/routes.go, GenerateRoutes)
    return Response("Ollama is running", status=200, mimetype="text/plain")

def _warn_about_files_without_model_folder():
    """Log one warning that names the .rkllm and .gguf files directly in the models directory."""
    models_dir = rkllama.config.get_path("models")
    if not models_dir or not os.path.isdir(models_dir):
        return
    try:
        names = os.listdir(models_dir)
    except OSError as e:
        logger.warning(f"The models directory cannot be listed: {e}")
        return
    files = sorted(f for f in names if f.endswith((".rkllm", ".gguf")) and os.path.isfile(os.path.join(models_dir, f)))
    if files:
        logger.warning(f"Model files directly in the models directory are not available as models: {files}. "
                       f"The right place of a model file is {models_dir}/<model name>/<file>")


PART_FILE_NAME = re.compile(r"[0-9a-f]{16}(\.Modelfile)?\.part")
DOWNLOAD_FILE_NAME = re.compile(r"[0-9a-f]{64}\.part")
# Ollama server/images.go, layerPruneGracePeriod
PART_FILE_GRACE_SECONDS = 3600


def _remove_old_part_files():
    """Remove the unfinished downloads in the models directory, and the temporary files that a stopped server left
    in the model folders. A file that changed in the last hour stays, because this server or another one with the
    same models directory can still write it."""
    models_dir = rkllama.config.get_path("models")
    if not models_dir or not os.path.isdir(models_dir):
        return
    try:
        folders = [(Path(models_dir), DOWNLOAD_FILE_NAME),
                   *((Path(models_dir, name), PART_FILE_NAME) for name in os.listdir(models_dir))]
    except OSError:
        return  # _warn_about_files_without_model_folder() has logged the error
    for folder, file_name in folders:
        if not os.path.isdir(folder):
            continue
        try:
            parts = [folder / name for name in os.listdir(folder) if file_name.fullmatch(name)]
        except OSError as e:
            logger.warning(f"The model folder {folder} cannot be searched for unfinished files: {e}")
            continue
        for part in parts:
            try:
                if time.time() - part.stat().st_mtime < PART_FILE_GRACE_SECONDS:
                    continue
                with _downloads_lock:
                    if part in _downloads:
                        continue
                    part.unlink()
                logger.info(f"Removed the unfinished file {part}")
            except OSError as e:
                logger.warning(f"The unfinished file {part} could not be removed: {e}")


def main():
    parser = argparse.ArgumentParser(description="RKLLM server initialization with configurable options.")
    parser.add_argument('--processor', type=str, help="Processor: rk3588/rk3576.")
    parser.add_argument('--port', type=str, help="Port for the server")
    parser.add_argument('--debug', action='store_true', help="Enable debug mode")
    parser.add_argument('--models', type=str, help="Path where models will be loaded from")
    parser.add_argument('--llamacpp', type=str, help="Path where llama-server executable exists")
    args = parser.parse_args()

    rkllama.config.load_args(args)

    rkllama.config.validate()
    
    global DEBUG_MODE
    DEBUG_MODE = rkllama.config.is_debug_mode()
    if DEBUG_MODE:
        logging.getLogger("rkllama").setLevel(logging.DEBUG)
        print_color("Debug mode enabled", "yellow")
        rkllama.config.display()
  
    port = rkllama.config.get("server", "port", "8080")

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

            debug_param = "1" if DEBUG_MODE else "0"
            command = f"bash {library_path} {debug_param}"
            subprocess.run(command, shell=True)

    if os.getuid() == 0:
        resource.setrlimit(resource.RLIMIT_NOFILE, (102400, 102400))

    logger.info(f"Models folder: {rkllama.config.get_path('models')}")
    _warn_about_files_without_model_folder()
    # In a thread: each access to a model folder on a network share that hangs blocks its caller
    threading.Thread(target=_remove_old_part_files, name="part-file-cleanup", daemon=True).start()

    print_color(f"Start the API at http://localhost:{port}", "blue")

    # Not debug=DEBUG_MODE: Flask's debug mode adds the interactive debugger of Werkzeug, which can run
    # code in the server process, to an API without authentication. It also adds the reloader, which
    # starts a second server process with its own WorkerManager
    app.run(host=rkllama.config.get("server", "host", "0.0.0.0"), port=int(port), threaded=True, debug=False)

if __name__ == "__main__":
    main()
