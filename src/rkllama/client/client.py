import requests
import json
import sys
import os
import configparser
import re
import subprocess

import rkllama.config

STREAM_MODE = True
VERBOSE = False
HISTORY = []
SYSTEM_PROMPT = ""

RESET = "\033[0m"
BOLD = "\033[1m"
RED = "\033[31m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
CYAN = "\033[36m"

PORT = rkllama.config.get("server", "port")
API_URL = f"http://127.0.0.1:{PORT}/"

PULL_USAGE = "username/repo_id/model_file.rkllm/custom_model_name"


def print_help():
    print(f"{CYAN}{BOLD}Available commands:{RESET}")
    print(f"{YELLOW}help{RESET}                     : Displays this help menu.")
    print(f"{YELLOW}update{RESET}                   : Checks for available updates and upgrades.")
    print(f"{YELLOW}list{RESET}                     : Lists all available models on the server.")
    print(f"{YELLOW}info <model_name>{RESET}        : Show informations for a specific model.")
    print(f"{YELLOW}pull [<owner>/<repo>/<file>/<model_name>]{RESET} : Downloads a model via a file from Hugging Face. Asks for each part if you give none.")
    print(f"{YELLOW}rm <model_name>{RESET}          : Remove the model.")
    print(f"{YELLOW}load <model_name>{RESET}        : Loads a specific model.")
    print(f"{YELLOW}unload <model_name>{RESET}      : Unloads a specific model.")
    print(f"{YELLOW}ps{RESET}                       : List running models in the server.")
    print(f"{YELLOW}run <model_name>{RESET}         : Enters conversation mode with the model.")
    print(f"{CYAN}{BOLD}Options:{RESET}")
    print(f"{YELLOW}--host=<host>{RESET}            : Host of the server (default: 127.0.0.1).")
    print(f"{YELLOW}--port=<port>{RESET}            : Port of the server (default: the port in the configuration).")
    print(f"To start the server, run {YELLOW}rkllama_server{RESET}.")

def print_help_chat():
    print(f"{CYAN}{BOLD}Available commands:{RESET}")
    print(f"{YELLOW}/help{RESET}           : Displays this help menu.")
    print(f"{YELLOW}/clear{RESET}          : Clears the current conversation history.")
    print(f"{YELLOW}/cls or /c{RESET}      : Clears the console content.")
    print(f"{YELLOW}/set stream{RESET}     : Enables stream mode.")
    print(f"{YELLOW}/unset stream{RESET}   : Disables stream mode.")
    print(f"{YELLOW}/set verbose{RESET}    : Enables verbose mode.")
    print(f"{YELLOW}/unset verbose{RESET}  : Disables verbose mode.")
    print(f"{YELLOW}/set system{RESET}     : Modifies the system message.")
    print(f"{YELLOW}exit{RESET}            : Exits the conversation.\n")


def _error_message(text):
    try:
        error = json.loads(text)["error"]
    except (ValueError, KeyError, TypeError):
        return text
    if isinstance(error, dict):
        error = error.get("message")
    return error or text


def check_status():
    try:
        response = requests.get(API_URL)
        if response.status_code == 200:
            return True
        reason = f"{response.status_code} - {_error_message(response.text)}"
    except requests.RequestException as e:
        reason = e
    print(f"{RED}Error: Server not started or not accessible at {API_URL}: {reason}\n{RESET}rkllama_server{CYAN} command to start the server.{RESET}")
    return False

def list_models():
    try:
        response = requests.get(API_URL + "models")
        if response.status_code == 200:
            models = response.json().get("models", [])
            print(f"{GREEN}{BOLD}Available models:{RESET}")
            for model in models:
                print(f"- {model}")
            return True
        else:
            print(f"{RED}Error retrieving models: {response.status_code} - {response.text}{RESET}")
    except requests.RequestException as e:
        print(f"{RED}Query error: {e}{RESET}")
    return False

def list_running_models():
    try:
        response = requests.get(API_URL + "api/ps")
        if response.status_code == 200:
            models = response.json().get("models", [])
            if not models:
                print(f"{YELLOW}No model currently loaded.{RESET}")
                return True

            _ansi_re = re.compile(r'\033\[[0-9;]*m')

            def visible_len(s):
                return len(_ansi_re.sub('', s))

            W = 55

            def row(label, value):
                prefix = f"  {label:<22} "
                pad = W - len(prefix) - visible_len(str(value))
                return f"{YELLOW}│{RESET}{prefix}{value}{' ' * max(pad, 0)}{YELLOW}│{RESET}"

            sep_top = f"{YELLOW}┌{'─' * W}┐{RESET}"
            sep_mid = f"{YELLOW}├{'─' * W}┤{RESET}"
            sep_bot = f"{YELLOW}└{'─' * W}┘{RESET}"

            print(f"\n{CYAN}{BOLD}Running models:{RESET}")

            for i, model in enumerate(models):
                details  = model.get("details", {})
                size_mb  = model.get("size", 0) / 1_073_741_824

                print(sep_top)
                print(row("Model",           f"{BOLD}{model.get('name', '?')}{RESET}"))
                print(row("Format",          f"{details.get('format', '?')}"))
                print(row("Family",          f"{details.get('family', '?')}"))
                print(row("Parameter size",  f"{details.get('parameter_size') or '?'}"))
                print(row("Quantization",    f"{details.get('quantization_level') or '?'}"))
                print(row("Size (GB)",       f"{GREEN}{size_mb:.2f} GB{RESET}"))
                print(sep_mid)
                print(row("Loaded at",       f"{CYAN}{model.get('loaded_at', '?')}{RESET}"))
                print(row("Last call",       f"{CYAN}{model.get('last_call', '?')}{RESET}"))
                print(row("Expiration",      f"{CYAN}{model.get('expires_at', '?')}{RESET}"))
                print(sep_bot)
                if i < len(models) - 1:
                    print()
            return True
        else:
            print(f"{RED}Error retrieving running models: {response.status_code} - {response.text}{RESET}")
    except requests.RequestException as e:
        print(f"{RED}Query error: {e}{RESET}")
    return False


def load_model(model_name, From=None, huggingface_path=None):

    if From != None and huggingface_path != None:
        payload = {"model_name": model_name, "huggingface_path": huggingface_path, "from": From}
    else:
        payload = {"model_name": model_name}

    try:
        response = requests.post(API_URL + "load_model", json=payload)
        if response.status_code == 200:
            print(f"{GREEN}{BOLD}Model {model_name} loaded successfully.{RESET}")
            return True
        else:
            print(f"{RED}Error loading model: {response.status_code} - {_error_message(response.text)}{RESET}")
        return False
    except requests.RequestException as e:
        print(f"{RED}Query error: {e}{RESET}")
        return False


def unload_model(model_name):
    try:
        response = requests.post(API_URL + "unload_model", json={"model_name": model_name})
        if response.status_code == 200:
            print(f"{GREEN}{BOLD}Model successfully unloaded.{RESET}")
            return True
        else:
            print(f"{RED}Error when unloading model: {response.status_code} - {_error_message(response.text)}{RESET}")
    except requests.RequestException as e:
        print(f"{RED}Query error: {e}{RESET}")
    return False


def _print_verbose(usage, model_name="?", finish_reason="?", timings=None):
    """timings is None for a non-stream answer of an .rkllm model: for such a model, the server sends
    them only in the usage chunk of a stream."""
    W = 49

    prompt_tokens     = usage.get("prompt_tokens", 0)
    completion_tokens = usage.get("completion_tokens", 0)
    total_tokens      = usage.get("total_tokens", 0)

    _ansi_re = re.compile(r'\033\[[0-9;]*m')

    def visible_len(s):
        return len(_ansi_re.sub('', s))

    def row(label, value):
        prefix = f"  {label:<26} "
        pad = W - len(prefix) - visible_len(str(value))
        return f"{YELLOW}│{RESET}{prefix}{value}{' ' * max(pad, 0)}{YELLOW}│{RESET}"

    sep_top = f"{YELLOW}┌{'─' * W}┐{RESET}"
    sep_mid = f"{YELLOW}├{'─' * W}┤{RESET}"
    sep_bot = f"{YELLOW}└{'─' * W}┘{RESET}"

    print(f"\n{sep_top}")
    print(row("Model", f"{BOLD}{model_name}{RESET}"))
    print(row("Finish reason", f"{BOLD}{finish_reason}{RESET}"))
    print(sep_mid)
    print(row("Prompt tokens",  f"{GREEN}{prompt_tokens}{RESET}"))
    print(row("Generated tokens", f"{GREEN}{completion_tokens}{RESET}  (total: {GREEN}{total_tokens}{RESET})"))
    if timings:
        print(row("Tokens/sec",   f"{GREEN}{timings.get('predicted_per_second', 0):.2f}{RESET}"))
        print(sep_mid)
        print(row("Prompt processing",   f"{CYAN}{timings.get('prompt_ms', 0) / 1000:.3f}s{RESET}"))
        print(row("Response generation",    f"{CYAN}{timings.get('predicted_ms', 0) / 1000:.3f}s{RESET}"))
    print(sep_bot)


def send_message(model, message):
    system = [{"role": "system", "content": SYSTEM_PROMPT}] if SYSTEM_PROMPT else []
    question = {"role": "user", "content": message}

    payload = {
        "model" : model,
        "messages": system + HISTORY + [question],
        "stream": STREAM_MODE
    }
    if STREAM_MODE and VERBOSE:
        # The stream of an .rkllm model has the usage and the timings only with this option
        payload["stream_options"] = {"include_usage": True}


    try:
        if STREAM_MODE:
            with requests.post(API_URL + "v1/chat/completions", json=payload, stream=True) as response:
                
                if response.status_code == 200:
                    print(f"{CYAN}{BOLD}Assistant:{RESET} ", end="")
                    assistant_message = ""
                    finish_reason     = ""
                    error             = ""
                    final_json        = {
                        "usage": {}
                    }

                    for line in response.iter_lines():
                        line = line.decode("utf-8", "replace")
                        frame = line.removeprefix("data:").strip()
                        if not line.startswith("data:") or frame == "[DONE]":
                            continue
                        try:
                            response_json = json.loads(frame)
                            choices = response_json["choices"]
                        except (ValueError, KeyError, TypeError):
                            error = _error_message(frame)
                            continue

                        final_json = response_json
                        if choices:
                            content_chunk = (choices[0].get("delta") or {}).get("content")
                            if content_chunk:
                                sys.stdout.write(content_chunk)
                                sys.stdout.flush()
                                assistant_message += content_chunk
                            finish_reason = choices[0].get("finish_reason") or finish_reason

                    if not finish_reason and not error:
                        error = "The stream ended before the answer was complete."
                    if error:
                        print(f"\n{RED}Streaming error: {error}{RESET}")
                        return

                    if VERBOSE == True:
                        usage = final_json.get("usage") or {}
                        model_name = final_json.get("model", "?")
                        _print_verbose(usage, model_name, finish_reason, final_json.get("timings"))

                    HISTORY.extend([question, {"role": "assistant", "content": assistant_message}])

                    print("\n")

                else:
                    print(f"{RED}Streaming error: {response.status_code} - {_error_message(response.text)}{RESET}")

        else:
            response = requests.post(API_URL + "v1/chat/completions", json=payload)
            if response.status_code == 200:
                
                response_json = response.json()
                assistant_message = response_json["choices"][0]["message"]["content"]
                print(f"{CYAN}{BOLD}Assistant:{RESET} {assistant_message}")

                if VERBOSE == True:
                        usage = response_json.get("usage", {})
                        model_name = response_json.get("model", "?")
                        finish_reason = ""
                        if response_json.get("choices"):
                            finish_reason = response_json["choices"][0].get("finish_reason", "?")
                        _print_verbose(usage, model_name, finish_reason, response_json.get("timings"))
                        
                HISTORY.extend([question, {"role": "assistant", "content": assistant_message}])
            else:
                print(f"{RED}Query error: {response.status_code} - {_error_message(response.text)}{RESET}")

    except requests.RequestException as e:
        print(f"\n{RED}Query error: {e}{RESET}")

def remove_model(model):
    try:
        response_rm = requests.delete(API_URL + "rm", json={"model": model})
    except requests.RequestException as e:
        print(f"{RED}Query error: {e}{RESET}")
        return False

    if response_rm.status_code == 200:
        print(f"{GREEN}The model has been successfully deleted!{RESET}")
        return True
    print(f"{RED}Error removing model: {response_rm.status_code} - {_error_message(response_rm.text)}{RESET}")
    return False


def pull_model(model):

    if model is None or model == "":
        repo = input(f"{CYAN}Repo ID{RESET} ( example: punchnox/Tinnyllama-1.1B-rk3588-rkllm-1.1.4 ): ")
        filename = input(f"{CYAN}File{RESET} ( example: TinyLlama-1.1B-Chat-v1.0-rk3588-w8a8-opt-0-hybrid-ratio-0.5.rkllm ): ")
        model_name = input(f"{CYAN}Custom Model Name{RESET} ( example: tinyllama-chat:1.1b ): ")
        model = repo.strip() + "/" + filename.strip()
    else:
        model, model_name = model.rsplit("/", 1)

    try:
        response = requests.post(API_URL + "pull", json={"model": model, "model_name": model_name}, stream=True)

        if response.status_code != 200:
            print(f"{RED}Error: Received status code {response.status_code}.{RESET}")
            print(response.text)
            return False

        def update_progress(progress):
            bar_length = 50
            block = int(round(bar_length * progress / 100))
            text = f"\r{GREEN}Progress:{RESET} [{CYAN}{'#' * block}{RESET}{'-' * (bar_length - block)}] {progress:.2f}%"
            sys.stdout.write(text)
            sys.stdout.flush()

        # /pull reports a failure inside a 200 stream, as a line that starts with "Error"
        failed = False
        for line in response.iter_lines(decode_unicode=True):
            if line:
                line = line.strip()
                if line.startswith("Error"):
                    failed = True
                    print(f"\n{RED}{line}{RESET}")
                elif line.endswith('%'):
                    try:
                        progress = int(line.strip('%'))
                        update_progress(progress)
                    except ValueError:
                        print(f"\n{line}")
                else:
                    print(f"\n{line}")

        if not failed:
            print(f"\n{GREEN}Download complete.{RESET}")
        return not failed
    except requests.RequestException as e:
        print(f"Error connecting to server: {e}")
        return False


def chat(model):
    global VERBOSE, STREAM_MODE, HISTORY, SYSTEM_PROMPT
    os.system("clear")
    print_help_chat()
    
    while True:
        user_input = input(f"{CYAN}You:{RESET} ")

        if user_input == "/help":
            print_help_chat()
        elif user_input == "/clear":
            HISTORY = []
            print(f"{GREEN}Conversation history successfully reset{RESET}")
        elif user_input == "/cls" or user_input == "/c":
            os.system("clear")
        elif user_input.lower() == "exit":
            print(f"{RED}End of conversation.{RESET}")
            return True
        elif user_input == "/set stream":
            STREAM_MODE = True
            print(f"{GREEN}Stream mode successfully activated!{RESET}")
        elif user_input == "/unset stream":
            STREAM_MODE = False
            print(f"{RED}Stream mode successfully deactivated!{RESET}")
        elif user_input == "/set verbose":
            VERBOSE = True
            print(f"{GREEN}Verbose mode successfully activated!{RESET}")
        elif user_input == "/unset verbose":
            VERBOSE = False
            print(f"{RED}Verbose mode successfully deactivated!{RESET}")
        elif user_input == "/set system":
            SYSTEM_PROMPT = input(f"{CYAN}System prompt: {RESET}")
            print(f"{GREEN}System message successfully modified!{RESET}")
        else:
            send_message(model, user_input)

def update():
    README_URL   = "https://raw.githubusercontent.com/NotPunchnox/rkllama/refs/heads/main/README.md"
    INSTALL_URL  = "git+https://github.com/NotPunchnox/rkllama.git"

    try:
        import importlib.metadata
        current_version = importlib.metadata.version("rkllama")
    except Exception:
        current_version = "unknown"

    try:
        readme_response = requests.get(README_URL, timeout=10)
        readme_response.raise_for_status()
    except requests.RequestException as e:
        print(f"{RED}Unable to reach GitHub: {e}{RESET}")
        return

    match = re.search(r'###\s*\[Version:\s*([\d.]+)\]', readme_response.text)
    if not match:
        print(f"{RED}Could not find version in remote README.{RESET}")
        return

    remote_version = match.group(1)

    def parse_version(v):
        try:
            return tuple(int(x) for x in str(v).split("."))
        except Exception:
            return (0,)

    status_text = ""
    if parse_version(remote_version) <= parse_version(current_version):
        status_text = f"{GREEN}Up to date{RESET}"
    else:
        status_text = f"{YELLOW}Update available{RESET}"

    _ansi_re = re.compile(r'\033\[[0-9;]*m')

    def visible_len(s):
        return len(_ansi_re.sub('', str(s)))

    W = 76

    def row(label, value):
        prefix = f"  {label:<18} "
        pad = W - len(prefix) - visible_len(value)
        return f"{YELLOW}│{RESET}{prefix}{value}{' ' * max(pad,0)}{YELLOW}│{RESET}"

    sep_top = f"{YELLOW}┌{'─' * W}┐{RESET}"
    sep_bot = f"{YELLOW}└{'─' * W}┘{RESET}"

    print(f"\n{CYAN}{BOLD}Update check:{RESET}")
    print(sep_top)
    print(row("Installed version", f"{BOLD}{current_version}{RESET}"))
    print(row("Latest version",    f"{BOLD}{remote_version}{RESET}"))
    print(row("Status",            f"{status_text}"))
    print(sep_bot)

    if parse_version(remote_version) <= parse_version(current_version):
        print(f"\n{GREEN}Already up to date.{RESET}")
        return

    print(f"\n{GREEN}A new version is available: {BOLD}{remote_version}{RESET}{GREEN} (current: {current_version}){RESET}")

    confirm = input(f"{CYAN}Update now? [y/N]:{RESET} ").strip().lower()
    if confirm not in ("y", "yes"):
        print(f"{RED}Update cancelled.{RESET}")
        return

    print(f"\n{YELLOW}Installing latest version...{RESET}")
    install = subprocess.run([sys.executable, "-m", "pip", "install", INSTALL_URL])
    if install.returncode == 0:
        print(f"\n{GREEN}{BOLD}Update successful!{RESET} Restart rkllama_client to use version {remote_version}.")
    else:
        print(f"\n{RED}Installation failed. Check the output above.{RESET}")


def show_model_info(model_name):
    try:
        data = {"name": model_name}
        
        response = requests.post(API_URL + "api/show", json=data)
        
        if response.status_code == 200:
            model_info = response.json()
            
            _ansi_re = re.compile(r'\033\[[0-9;]*m')

            def visible_len(s):
                return len(_ansi_re.sub('', str(s)))

            W = 80

            def row(label, value):
                prefix = f"  {label:<20} "
                pad = W - len(prefix) - visible_len(value)
                return f"{YELLOW}│{RESET}{prefix}{value}{' ' * max(pad,0)}{YELLOW}│{RESET}"

            sep_top = f"{YELLOW}┌{'─' * W}┐{RESET}"
            sep_mid = f"{YELLOW}├{'─' * W}┤{RESET}"
            sep_bot = f"{YELLOW}└{'─' * W}┘{RESET}"

            name = model_info.get("name", "?")
            details = model_info.get("details", {})
            parameters = model_info.get("parameters") or "?"
            quant = details.get("quantization_level") or "?"
            family = details.get("family", "?")
            size_bytes = model_info.get("size", 0)
            size_gb = size_bytes / (1024 ** 3) if isinstance(size_bytes, (int, float)) else "?"
            modified_at = model_info.get("modified_at", "?")
            license_ = model_info.get("license", "?")
            system_prompt = model_info.get("system") or "None"
            template = model_info.get("template", "?")
            model_meta = model_info.get("model_info", {})

            print(f"\n{CYAN}{BOLD}Model Information: {name}{RESET}")
            print(sep_top)
            print(row("Name", f"{BOLD}{name}{RESET}"))
            print(row("Family", f"{family}"))
            print(row("Parameter size", f"{parameters}"))
            print(row("Quantization", f"{quant}"))
            print(row("Size (GB)", f"{GREEN}{size_gb:.2f} GB{RESET}" if isinstance(size_gb, float) else f"{size_gb}"))
            print(sep_mid)
            print(row("Modified at", f"{CYAN}{modified_at}{RESET}"))
            print(row("License", f"{license_}"))
            print(row("System prompt", f"{system_prompt}"))
            print(row("Template", f"{template}"))
            print(sep_mid)

            hf = model_info.get("huggingface")
            if hf:
                hf_repo = hf.get("repo_id", "?")
                hf_desc = hf.get("description", "") or ""
                hf_desc_short = (hf_desc[:80] + "...") if len(hf_desc) > 80 else hf_desc
                hf_tags = ", ".join(hf.get("tags", [])[:5]) or "?"
                hf_downloads = hf.get("downloads", "?")
                hf_likes = hf.get("likes", "?")

                print(row("HF repo", f"{hf_repo}"))
                print(row("HF desc", f"{hf_desc_short}"))
                print(row("HF tags", f"{hf_tags}"))
                print(row("HF downloads", f"{hf_downloads}"))
                print(row("HF likes", f"{hf_likes}"))
                print(sep_mid)

            print(row("Advanced info", ""))
            for i, (k, v) in enumerate(model_meta.items()):
                label = f"  {k}"
                val_str = str(v) or "?"
                if len(val_str) > W - 30:
                    val_str = val_str[:W - 33] + "..."
                print(row(k, val_str))

            print(sep_bot)
            return True

        elif response.status_code == 400:
            print(f"{RED}Error: Missing model name{RESET}")
        elif response.status_code == 404:
            print(f"{RED}Error: Model '{model_name}' not found{RESET}")
        else:
            print(f"{RED}Error retrieving model info: {response.status_code} - {response.text}{RESET}")
    except requests.RequestException as e:
        print(f"{RED}Query error: {e}{RESET}")
    return False


def main():
    global PORT, API_URL

    host = "127.0.0.1"
    filtered_args = []
    
    for arg in sys.argv:
        if arg.startswith("--host="):
            host = arg.split("=")[1]
        elif arg.startswith("--port="):
            PORT = arg.split("=")[1]
        else:
            filtered_args.append(arg)
    
    sys.argv = filtered_args

    API_URL = f"http://{host}:{PORT}/"

    if len(sys.argv) < 2:
        print_help()
        return

    command = sys.argv[1]
    model = sys.argv[2] if len(sys.argv) > 2 else ""

    if command == "help":
        print_help()
        return
    if command == "update":
        update()
        return

    commands = {
        "list": list_models,
        "info": lambda: show_model_info(model),
        "pull": lambda: pull_model(model),
        "rm": lambda: remove_model(model),
        "load": lambda: load_model(model),
        "unload": lambda: unload_model(model),
        "ps": list_running_models,
        "run": lambda: load_model(model) and chat(model),
    }

    if command not in commands:
        print(f"{RED}Unknown command: {command}.{RESET}")
        print_help()
        sys.exit(1)
    if command in ("info", "rm", "load", "unload", "run") and not model:
        print(f"{RED}Error: You must specify the model name.{RESET}")
        sys.exit(1)
    if command == "run" and len(sys.argv) > 3:
        print(f"{RED}Error: run takes one model name.{RESET}")
        sys.exit(1)
    if command == "pull" and model and (model.count("/") < 3 or "" in model.split("/")):
        print(f"{RED}Error: Use pull {PULL_USAGE}{RESET}")
        sys.exit(1)

    if not check_status() or not commands[command]():
        sys.exit(1)


if __name__ == "__main__":
    main()
