# RKLLama: LLM Server and Client for Rockchip 3588/3576

### [Version: 0.0.77](#New-Version)

Video demo ( version 0.0.1 ):

[![Watch on YouTube](https://img.youtube.com/vi/Kj8U1OGqGPc/0.jpg)](https://www.youtube.com/watch?v=Kj8U1OGqGPc)

##  Branches

-  [Without Miniconda](https://github.com/NotPunchnox/rkllama/tree/Without-miniconda): This version runs without Miniconda.
-  [Rkllama Docker](https://github.com/NotPunchnox/rkllama/tree/Rkllama-Docker): A fully isolated version running in a Docker container.
-  [Support All Models](https://github.com/NotPunchnox/rkllama/tree/Support-All-models): This branch ensures all models are tested before being merged into the main branch.


## Overview
A server to run and interact with LLM models optimized for Rockchip RK3588(S) and RK3576 platforms. The difference from other software of this type like [Ollama](https://ollama.com) or [Llama.cpp](https://github.com/ggerganov/llama.cpp) is that RKLLama allows models to run on the NPU.

* Version `Lib rkllm-runtime`: V 1.3.1.
* Version `Lib rknn-runtime`: V 2.5.0.

## File Structure
- **`./models`**: contains your rkllm models (wihh their rknn models if multimodal) .
- **`./lib`**: C++ `rkllm` and `rklnn` library used for inference and `fix_freqence_platform`.
- **`./app.py`**: API Rest server.
- **`./client.py`**: Client to interact with the server.

## Supported Python Versions:
- Python 3.9 to 3.12

## Tested Hardware and Environment
- **Hardware**: Orange Pi 5 Pro: (Rockchip RK3588S, NPU 6 TOPS), 16GB RAM.
- **Hardware**: Orange Pi 5 Plus: (Rockchip RK3588S, NPU 6 TOPS), 16GB RAM.
- **Hardware**: Orange Pi 5 Max: (Rockchip RK3588S, NPU 6 TOPS), 16GB RAM.
- **Hardware**: Radxa Rock 4d: (Rockchip RK3576, NPU 6 TOPS), 16GB RAM.
- **OS**: [Ubuntu 24.04 arm64.](https://joshua-riek.github.io/ubuntu-rockchip-download/)
- **OS**: Armbian Linux 6.1.99-vendor-rk35xx (Debian stable bookworm), v25.2.2.

## Main Features
- **Running models on NPU.**
- **Ollama API compatibility** - Support for:
   * `/api/chat`
   * `/api/generate`
   * `/api/ps`
   * `/api/tags`
   * `/api/embed` (and legacy `/api/embeddings`)
   * `/api/version` 
   * `/api/pull` 
- **Partial OpenAI API compatibility** - Support for:
   * `/v1/completions`
   * `/v1/chat/completions`
   * `/v1/embeddings`
   * `/v1/images/generations`
   * `/v1/audio/speech`
   * `/v1/audio/transcriptions`
   * `/v1/audio/translations` (to English only for now like OpenAI with Whisper models)
- **Tool/Function Calling** - Complete support for tool calls with multiple LLM formats (Qwen, Llama 3.2+, others).
- **Pull models directly from Huggingface.**
- **Include a API REST with documentation.**
- **Listing available models.**
- **Multiples RKLLM and RKNN models running in memory simultaniusly (parallels executions between distintct models in stream mode, FIFO if non stream)**
- **Dynamic loading and unloading of models:**
    * Load the model after new request (if not in memory already)
    * Unload when model expires after inactivity (default 30 min, or the `keep_alive` of a request, counted from the end of its last request; a model with a running request is never unloaded for being idle or for memory)
    * An unload through the API (`/unload_model`, `/unload_models`, `/rm`, `/api/delete`, or a request with `"keep_alive": 0` to `/api/generate` without `prompt` or to `/api/chat` without `messages`) waits for the running requests of the model, up to `max_seconds_waiting_worker_response`, then stops it. If the model still loads, the unload also waits for the end of the load. Only `/unload_model` answers HTTP 400 in this case
    * The RKLLM runtime cannot stop a running prompt prefill. So when the client of a chat or completion request leaves before the first token and the prompt has at least `prefill_drop_kill_min_tokens` tokens (section `[model]`, default 1000, 0 turns it off), the model's worker is killed at once and the next request loads the model again. With `"keep_alive": 0`, the stop can take up to 30 seconds. The worker is not killed while another request runs or waits on the model, and never for a request with images
    * Unload the idle model with the shortest `keep_alive`, and of these the least recently used one, if new model is required to be loaded and there is not memory available in the server
    * At most `max_number_models_loaded_in_memory` RKLLM/GGUF models (default 9) are loaded at once. Requesting another one unloads a model that is not answering a request, in the same order; if all are busy, the load waits for one to finish (up to `max_seconds_waiting_worker_response`). Set it to 1 to run one model at a time. Each GGUF model gets one NPU domain first, and a domain holds about 2 GiB of weights. A GGUF model that does not fit gets one more free domain per try, up to the domains that are free. With a value of 1 a GGUF model larger than about 2 GiB cannot load: the load fails with an error in the server log
- **Automatically Prompt Cache file saving for each chat sessions of the same llm model:**
    * Allow fast response in large context chat sessions when swiching between them for the same model. Usefull if you are using a model in Openclaw (large context chat sessions) and other agents or tools (like OpenWebui) with the same model without affecting performance in any chat session.
    * Allow to restore previous chat sessions for fast inference even if the model was unloaded previously from memory
    * Prompt cache files are saved for 1 day by default (`max_days_prompt_cache` in the `[model]` section) and then deleted automatically if not used.
    * A cache file name comes from the system and user messages among the first two messages, plus the message count. So chats of one model that start the same way share names. A chat can then load another chat's file. The runtime reuses only the part of a loaded cache that matches the start of the new prompt. On the board, this cost speed (TinyLlama). Whether it can change an answer was not measured. For chats with images, see "Place of an image in a chat" in [ollama-compatibility.md](./documentation/api/ollama-compatibility.md).
- **Inference requests with streaming and non-streaming modes.**
- **Message history.**
- **Model naming** - The name of the model folder is the model name, for example `qwen2.5:3b`.
- **CPU Model Auto-detection** - Automatic detection of RK3588 or RK3576 platform.
- **Optional Debug Mode** - Detailed debugging with `--debug` flag.
- **Multimodal Suport** - Use Qwen2VL/Qwen2.5VL/Qwen3VL/MiniCPMV4/MiniCPMV4.5/InternVL3.5 vision models to ask questions about images (only image data as base64. rkllama does not open a file path or a URL from a request, see "Images, audio and video in a request" in `documentation/api/ollama-compatibility.md`). More than one image in the same request is allowed.
- **Image Generation** - Generate images with OpenAI Image generation endpoint using model LCM Stable Diffusion 1.5 RKNN models.
- **Text to Speech (TTS)** - Generate speech with OpenAI Audio Speech endpoint using models for Piper TTS running encoder with ONNX and decoder with RKNN and MMS-TTS with RKNN.
- **Speech to Text (STT)** - Generate transcriptions with OpenAI Audio Transcriptions endpoint using models for omniASR-CTC or whisper running the model with RKNN.
- **Support for .GGUF models** - Support for .GGUF models in NPU throught a great llama.cpp fork of user @invisiofficial (https://github.com/invisiofficial/rk-llama.cpp). **NOTE:** You can use/try others interesting forks like the impressive one of the user @Mojo24x7 (https://github.com/Mojo24x7/rk-llama.cpp) 

## Documentation

* French version: [click](./documentation/french.md)

- Client   : [Installation guide](#installation).
- API REST : [English documentation](./documentation/api/english.md)
- API REST : [French documentation](./documentation/api/french.md)
- Ollama API: [Compatibility guide](./documentation/api/ollama-compatibility.md)
- Model Naming: [Naming convention](./documentation/api/model_naming.md)
- Tool Calling: [Tool/Function calling guide](./documentation/api/tools.md)

## Installation

###  Standard Installation (recommended create a virtual environment like: conda, uv, venv)

1. **Clone the repository:**

```bash
git clone https://github.com/Ftelf/rkllama
cd rkllama
```

2.  **Install RKLLama:**

```bash
python -m pip install .
```


### Docker Installation

Clone the repository as in the standard installation. Then build the image in the folder `rkllama`. The build also compiles `llama-server`, so it can take a long time:

```bash
docker build -t rkllama .
```
run server
```bash
docker run -it --privileged -p 8080:8080 -v <local_models_dir>:/opt/rkllama/models rkllama
```

*Set up by: [ichlaffterlalu](https://github.com/ichlaffterlalu)*

#### Docker Compose

Docker Compose facilities much of the extra flags declaration such as volumes:

```bash
docker compose up --detach --remove-orphans
```

The first start builds the image from the checkout, which can also take a long time.

The server is available on the host ports 8080 and 11434. Port 11434 is the default port of Ollama, so Ollama clients find RKLLama there. If Ollama runs on the same host, the container cannot open this port. Then delete the line `- "11434:8080"` in `docker-compose.yml`.

### Update

Run the commands in the folder `rkllama` of your checkout. If `git remote -v` shows another repository than `Ftelf/rkllama`, replace the checkout in place of the update:

1. Stop the server. With Docker Compose, run `docker compose down`. This deletes the container, so first copy an `rkllama.ini` that is only in the container.
2. Rename the old folder, for example to `rkllama-old`.
3. Clone this repository and install it. If your virtual environment was in the old folder, create a new one.
4. Move your models and your `rkllama.ini` to the new installation. They can be in the old checkout, in the installed Python package, or in the folder that you gave with `--models`. Docker writes models as root, so the move can need `sudo`.
5. Compare the new models folder with your old one. Delete the old folder only when the new installation has all your models and your configuration.

Standard installation, in the same virtual environment. Restart the server after it:

```bash
git pull
python -m pip install .
```

Docker Compose:

```bash
git pull
docker compose up --build --detach --remove-orphans
```

Docker without Compose: run `git pull` and `docker build -t rkllama .`, then replace the container.

## Usage

### Run Server
*If the server starts as root, it sets the NPU frequency.*
1. Start the server
```bash
rkllama_server --models <models_dir> --llamacpp <bin_folder_of_build_llama.cpp_fork>
```
A relative path starts in the working directory.

To enable debug mode:
```bash
rkllama_server --debug --models <models_dir> --llamacpp <bin_folder_of_build_llama.cpp_fork>
```

Note: --llamacpp is a optional flag if you want to enable inference .GGUF models in NPU

**Output:**
![Image](./documentation/ressources/server.png)


### Run Client
1. Command to start the client
```bash
rkllama_client
```
or 
```bash
rkllama_client help
```

**Output:**
```
Available commands:
help                     : Displays this help menu.
list                     : Lists all available models on the server.
info <model_name>        : Show informations for a specific model.
pull [<owner>/<repo>/[<folder>/]<file>/<model_name>] : Downloads a model via a file from Hugging Face. Asks for each part if you give none.
rm <model_name>          : Remove the model.
load <model_name>        : Loads a specific model.
unload <model_name>      : Unloads a specific model.
ps                       : List running models in the server.
run <model_name>         : Enters conversation mode with the model.
Options:
--host=<host>            : Host of the server (default: 127.0.0.1).
--port=<port>            : Port of the server (default: the port in the configuration).
To start the server, run rkllama_server.
```

2. See the available models
```bash
rkllama_client list
```
**Output:**
![Image](./documentation/ressources/list.png)


3. Run a model
```bash
rkllama_client run <model_name>
```
**Output:**
![Image](./documentation/ressources/launch_chat.png)

Then start chatting *( **verbose mode**: display statistics )*
![Image](./documentation/ressources/chat.gif)

*In version `0.0.60`, the verbose command returns this information:*
![Image](./documentation/ressources/verbose-chat.png)

## Tool Calling Quick Start

RKLLama supports advanced tool/function calling for enhanced AI interactions:

```bash
# Example: Weather tool call
curl -X POST http://localhost:8080/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen2.5:3b",
    "messages": [{"role": "user", "content": "What is the weather in Paris?"}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "Get current weather",
        "parameters": {
          "type": "object",
          "properties": {
            "location": {"type": "string", "description": "City name"}
          },
          "required": ["location"]
        }
      }
    }]
  }'
```

**Features:**
- 🔧 **Multiple model support** (Qwen, Llama 3.2+, others)
- 🌊 **Streaming & non-streaming** modes
- 🔄 **Auto format normalization**
- 📋 **Multiple tools** in single request

For complete documentation: [Tool Calling Guide](./documentation/api/tools.md)

## Adding a Model (`file.rkllm`)

### **Using the `rkllama_client pull` Command**
You can download and install a model from the Hugging Face platform with the following command:

```bash
rkllama_client pull username/repo_id/model_file.rkllm/custom_model_name
```

If the file is in a folder of the repository, write the folder before the file:

```bash
rkllama_client pull username/repo_id/folder/model_file.rkllm/custom_model_name
```

Alternatively, you can run the command interactively:

```bash
rkllama_client pull
Repo ID ( example: punchnox/Tinnyllama-1.1B-rk3588-rkllm-1.1.4): <your response>
File ( example: TinyLlama-1.1B-Chat-v1.0-rk3588-w8a8-opt-0-hybrid-ratio-0.5.rkllm): <your response>
Custom Model Name ( example: tinyllama-chat:1.1b ): <your response>
```

This will automatically download the specified model file and prepare it for use with RKLLAMA.

*Example with Qwen2.5 3b from [c01zaut](https://huggingface.co/c01zaut): https://huggingface.co/c01zaut/Qwen2.5-3B-Instruct-RK3588-1.1.4*
![Image](./documentation/ressources/pull.png)

---

### **Manual Installation**
1. **Download the Model**
   - Download `.rkllm` models directly from [Hugging Face](https://huggingface.co).
   - Alternatively, convert a Hugging Face model on a PC or a Mac with the [converter](./converter/README.md). It downloads the model, converts it and writes a complete model folder with the `Modelfile`. Copy this folder into the `models` directory and skip step 2.

2. **Place the Model**
   - Create the `models` directory on your system.
   - Make a new subdirectory with model name.
   - Place the `.rkllm` files in this directory.
   - Create `Modelfile` and add this :

   ```env
    FROM="file.rkllm"
    HUGGINGFACE_PATH="huggingface_repository"
    SYSTEM="Your system prompt"
    TEMPERATURE=1.0
    ```

   Example directory structure:
   ```
   ~/RKLLAMA/models/
       └── TinyLlama-1.1B-Chat-v1.0
           |── Modelfile
           └── TinyLlama-1.1B-Chat-v1.0.rkllm
   ```

   *`SYSTEM` is the default system prompt of chat and generate requests to the model. A request overrides it with a non-empty `system` field or a `system` message at the start. Replace the placeholder above with your prompt or with `""` (no default). If you do not, the placeholder text goes into the prompt of each request that has no system prompt of its own. Details: [Compatibility guide](./documentation/api/ollama-compatibility.md), "System prompt".*

   *You must provide a link to a HuggingFace repository to retrieve the tokenizer and chattemplate. An internet connection is required for the tokenizer initialization (only once), and you can use a repository different from that of the model as long as the tokenizer is compatible and the chattemplate meets your needs. Tokenizer gets downloaded for the first time in the models directory*

   *A pull of an `.rkllm` file downloads the tokenizer and saves it in a `tokenizer/` directory inside the model directory. For a model that you copy into the models directory, or if the download in the pull failed, the first chat, generate or embedding request does this. If the download in the request fails, a chat or generate request answers an error, and an embedding request runs without a check of the input length. If rkllama cannot save the tokenizer, for example because the disk is full, the request still works, and a later load downloads the tokenizer again. When that directory exists, it is used instead of the download and no internet connection is needed for the tokenizer. If you create it yourself, it must hold the tokenizer files of the HuggingFace repository including the chat template: without a chat template the prompt cannot be built, except for a model with a renderer (see `RENDERER` below). `HUGGINGFACE_PATH` is still required in the Modelfile, the model does not load without it, even when `tokenizer/` exists. An older version of rkllama could leave an incomplete `tokenizer/` directory if the server stopped during the save: if the tokenizer of a model does not load, delete this directory, and the next request downloads the tokenizer again.*

   *rkllama never runs Python code of a tokenizer. A model whose tokenizer has its own code needs a `tokenizer.json` (see "Tokenizers with their own code" in the [Compatibility guide](./documentation/api/ollama-compatibility.md)).*

   *`PARSER` selects the parser that separates the thinking, the text and the tool calls of an answer. rkllama has the parser `qwen3.5`, also under the names `qwen4` and `ornith`. Without this line, rkllama selects it for a Qwen3.5 model from `tokenizer/config.json`. If the `tokenizer/` directory of a Qwen3.5 model has no `config.json`, add the line `PARSER=qwen3.5`. Details: [Compatibility guide](./documentation/api/ollama-compatibility.md), "Answer parsers".*

   *`RENDERER` selects the renderer that writes the prompt in place of the chat template. rkllama has the renderer `qwen3.5`. Without this line, rkllama selects it for Qwen3.5, Qwen3.6 and Qwen3-Next from `tokenizer/config.json`. `RENDERER=none` goes back to the chat template, for example if you changed it. Details: [Compatibility guide](./documentation/api/ollama-compatibility.md), "Prompt of Qwen3.5 (renderer)".*


### **For Multimodal Encoder Model (.rknn) Installation**
1. **Download the encoder model .rknn**
   - Download `.rknn` models directly from [Hugging Face](https://huggingface.co).
   - Alternatively, convert your ONNX models into `.rknn` format.
   - Place the `.rknn` model inside the `models` directory. RKLLama detected the encoder model present in the directory. If there is more than one, RKLLama uses the first `.rknn` file by name.
   - Include manually the following properties in the `Modelfile` according to the conversion properties used for the conversion of the vision encoder `.rknn`:
   ```env
    IMAGE_WIDTH=448
    IMAGE_HEIGHT=
    N_IMAGE_TOKENS=
    IMG_START=
    IMG_END=
    IMG_CONTENT=

    # For example, for Qwen2VL/Qwen2.5VL:

    IMAGE_WIDTH=392
    IMAGE_HEIGHT=392
    N_IMAGE_TOKENS=196
    IMG_START=<|vision_start|>
    IMG_END=<|vision_end|>
    IMG_CONTENT=<|image_pad|>

    # For example, for MiniCPMV4:

    IMAGE_WIDTH=448
    IMAGE_HEIGHT=448
    N_IMAGE_TOKENS=64
    IMG_START=<image>
    IMG_END=</image>
    IMG_CONTENT=<unk>
   ```
   - `N_IMAGE_TOKENS` must be the number of tokens that the encoder gives for one image. If it is not, a request with an image fails with an error that names both numbers.
   - rkllama never runs Python code of a tokenizer. If the tokenizer of a model has its own code (for example MiniCPM-V 4 and 4.5), rkllama loads its `tokenizer.json` as data and writes a warning to the server log. If there is no `tokenizer.json`, chat and generate requests fail. What you can do then is in the [Compatibility guide](./documentation/api/ollama-compatibility.md), "Tokenizers with their own code".

Example directory structure for multimodal:
   ```
   ~/RKLLAMA/models/
       └── qwen2-vision\:2b
           |── Modelfile
           └── Qwen2-VL-2B-Instruct.rkllm
           └── Qwen2-VL-2B-Instruct.rknn
   ```

### **For Image Generation Installation**
1. In a temporary folder, clone the repository https://huggingface.co/danielferr85/lcm-sd-1.5-rknn-2.3.2-rk3588 or https://huggingface.co/danielferr85/lcm-ssd-1b-rknn-2.3.2-rk3588 from Hugging Face for the desired SD model
2. Execute the ONNX to RKNN convertion of the models for your needs **WITH RKNN TOOLKIT LIBRARY VERSION 2.3.2/2.5.0**. For example:
   
   **For LCM SD 1.5**
   ```
    python convert-onnx-to-rknn.py --model-dir <directory_download_model> --resolutions 512x512 --components "text_encoder,unet,vae_decoder" --target_platform rk3588
   ```
   
   or

   **For LCM SSD1B**
   ```
    python convert-onnx-to-rknn.py --model-dir <directory_download_model> --resolutions 1024x1024 --components "text_encoder,text_encoder_2,unet,vae_decoder" --target_platform rk3588
   ```

   `--resolutions` takes the height first (`<height>x<width>`), but the `size` of a request is `<width>x<height>`. A model converted with `--resolutions 512x768` makes images of the `size` `768x512`.
3. Create a folder inside the models directory in RKLLAMA for the Stable Diffusion RKNN models, For example: **lcm-stable-diffusion** or **lcm-segmind-stable-diffusion** 
4. Copy the folders: "scheduler, text_encoder, text_encoder_2 (for SSD1B only), unet, vae_decoder"  from the cloned repo to the new directory model created in RKLLMA. Just copy the *.json and *.rknn files.
   *Optional: copy the folder `tokenizer` too, and for SSD1B also `tokenizer_2`. RKLLAMA then loads the tokenizer from the model folder and needs no internet connection for it. Each of these folders needs `merges.txt`, `vocab.json`, `tokenizer_config.json` and `special_tokens_map.json`. Do not copy `tokenizer/model.onnx`. Without a folder, RKLLAMA loads that tokenizer from Hugging Face.*
5. The structure of the model **MUST** be like this:

   For LCM SD 1.5
   ```
   ~/RKLLAMA/models/
       └── lcm-stable-diffusion
           |── scheduler
              |── scheduler_config.json
           └── text_encoder
              |── config.json
              |── model.rknn
           └── tokenizer (optional)
              |── merges.txt
              |── special_tokens_map.json
              |── tokenizer_config.json
              |── vocab.json
           └── unet
              |── config.json
              |── model.rknn
           └── vae_decoder
              |── config.json
              |── model.rknn
           
   ```

   or

   For LCM SSD1B
   ```
   ~/RKLLAMA/models/
       └── lcm-segmind-stable-diffusion
           |── scheduler
              |── scheduler_config.json
           └── text_encoder
              |── config.json
              |── model.rknn
           └── text_encoder_2
              |── config.json
              |── model.rknn
           └── tokenizer (optional)
              |── merges.txt
              |── special_tokens_map.json
              |── tokenizer_config.json
              |── vocab.json
           └── tokenizer_2 (optional)
              |── merges.txt
              |── special_tokens_map.json
              |── tokenizer_config.json
              |── vocab.json
           └── unet
              |── config.json
              |── model.rknn
           └── vae_decoder
              |── config.json
              |── model.rknn
           
   ```


6. Done! You are ready to test the OpenAI endpoint /v1/images/generations to generate images. You can add it to OpenWebUI in the Image Generation section.
7. Available converted models for RK3588/RK3576 and RKNN 2.3.2 at: https://huggingface.co/danielferr85/lcm-sd-1.5-rknn-2.3.2-rk3588 (only 512x512 resolutions) and https://huggingface.co/danielferr85/lcm-ssd-1b-rknn-2.3.2-rk3588 (only 1024x1024 resolutions)



### **For Speech Generation (TTS) Installation**

**For Piper**:

1. Choose a voice from https://huggingface.co/danielferr85/piper-voices-rknn, for example the folder `es/es_MX/ald/medium`. (You can convert new ones, see below)
2. Create a folder inside the models directory in RKLLAMA for the piper Audio model, For example: **es_MX-ald-medium** 
3. Download three files of the voice into the new folder: `encoder.onnx`, the decoder for your platform (`decoder_rk3588.rknn` or `decoder_rk3576.rknn`) and `config.json`. Rename `config.json` to `piper.json`. The voice `en/en_GB/cori/medium` has no `config.json` there, so these steps do not work for it. Do not copy `decoder.onnx` or the decoder for the other platform, because RKLLAMA loads each `.onnx` and `.rknn` file in the folder.
4. The structure of the model **MUST** be like this:

   ```
   ~/RKLLAMA/models/
       └── es_MX-ald-medium
           |── encoder.onnx
           └── decoder_rk3588.rknn
           └── piper.json
          
   ```

**For MMS-TTS**:

1. Download a voice from https://huggingface.co/danielferr85/mms-tts-rknn from Hugging Face. (You can convert new ones, see below)
2. Create a folder inside the models directory in RKLLAMA for the piper Audio model, For example: **mms_tts_spa** 
3. From the folder of the voice, copy the encoder and the decoder for your platform (`.rknn`) into the folders `encoder` and `decoder` of the new folder. Copy `mms_tts.json` into the new folder itself. Do not copy the `.onnx` files or the files for the other platform, because RKLLAMA loads each `.onnx` and `.rknn` file in the folder.
4. The structure of the model **MUST** be like this:

   ```
   ~/RKLLAMA/models/
       └── mms_tts_spa
           |── encoder/
               |── mms_tts_spa_encoder_700_rk3588.rknn
           └── decoder/
               └── mms_tts_spa_decoder_700_rk3588.rknn
           └── mms_tts.json   
          
   ```


5. Done! You are ready to test the OpenAI endpoint /v1/audio/speech to generate audio. You can add it to OpenWebUI in the Audio section for TTS.

**Formats and speed** (for Piper and MMS-TTS):
- The formats `mp3`, `opus`, `aac` and `flac` need the program `ffmpeg` on the server. The Docker image has it. On another host, install it with the package manager, for example `sudo apt install ffmpeg`. The pip package `ffmpeg` is not this program. Without the program, a request for one of these formats gets a 400. The formats `wav` and `pcm` do not need it.
- Without `response_format`, a Piper voice answers `mp3`, so it needs `ffmpeg`. An MMS-TTS voice answers `wav`.
- `speed` is a number from 0.25 to 4. A high speed can be weaker than asked, because each sound has a shortest length. In a test with the English MMS-TTS voice, speed 2 made the speech about 1.5 times faster, and speed 4 less than 2 times.

**IMPORTANT**
**For Piper**:
- You must convert only your decoder (.rknn) for your specific platform (for example rk3588).
- The encoder can have any name but must ended with extension .onnx
- The decoder can have any name but must ended with extension .rknn
- The config of the model must have the name piper.json
- You must use rknn-toolkit 2.3.2/2.5.0 for RKNN conversion because is the one used by RKLLAMA
- Always **CHECK THE LICENSE** of the voice that you are going to use.
- In OpenAI request, the argument **model** is the name of the model folder that you create and the argument **voice** is the speaker of the voice if the voice is multispeaker (For example 'F' (Female) or 'M' (Male). Check the config of the model). If the model is monospeaker, then voice can be skipped.
- You can convert any Piper TTS model (or create one, or finetuning one) creating first the encoder and decoder in ONNX format and then converting the decoder in RKNN:
   1. Clone this repo and branch **streaming**: https://github.com/mush42/piper/tree/streaming
   2. Create a virtual environemnt and install that repo
   3. Create an empty folder and download only `export_encoder_decoder.py` and `export_rknn.py` from https://huggingface.co/danielferr85/piper-voices-rknn into it. Do not clone this repository: it has about 34 GB, and the scripts convert each voice that they find in the current folder.
   4. Download the entire folder of the voice to convert from dataset: https://huggingface.co/datasets/rhasspy/piper-checkpoints and put it inside the new folder with its full path (for example es/es_MX/ald/medium/). Run the next two steps in the new folder.
   5. Execute the script export_encoder_decoder.py to export the encoder and decoder IN ONNX format.
   6. Execute the script export_rknn.py to export the decoder in RKNN format (you must uhave installed the rknn-toolkit version 2.3.2/2.5.0).

**For MMS-TTS**:
- You must convert your encoder and decoder (.rknn) for your specific platform (for example rk3588).
- The encoder can have any name but must ended with extension .rknn and must be placed inside a folder called encoder
- The decoder can have any name but must ended with extension .rknn and must be placed inside a folder called decoder
- The vocab of the model must have the name mms_tts.json
- You must use rknn-toolkit 2.3.2/2.5.0 for RKNN conversion because is the one used by RKLLAMA
- Always **CHECK THE LICENSE** of the voice that you are going to use.
- In OpenAI request, the argument **model** is the name of the model folder that you create and the argument **voice** is the speaker of the voice if the voice is multispeaker but in MMS-TTS always is monospeaker, then voice is skipped.
- You can convert more mms_tts models. Check:  https://github.com/airockchip/rknn_model_zoo/tree/v2.3.2/examples/mms_tts. Use this version, because the example of version 2.5.0 builds a decoder with one more input, which RKLLAMA does not send.



### **For Transcriptions Generation (STT) Installation**

- **For OmniASR CTC models**:

1. Download a model from https://huggingface.co/danielferr85/omniASR-ctc-rknn from Hugging Face.
2. Create a folder inside the models directory in RKLLAMA for the model, For example: **omniasr-ctc:300m** 
3. Copy the model (.rknn) and vocabulary (omniasr.txt) file from the choosed model to the new directory model created in RKLLMA.
4. The structure of the model **MUST** be like this:

   ```
   ~/RKLLAMA/models/
       └── omniasr-ctc:300m
           └── model.rknn
           └── omniasr.txt
          
   ```

**IMPORTANT**
- The model can have any name but must ended with extension .rknn
- The vocabulary of the model must be the name omniasr.txt 
- You must use rknn-toolkit 2.3.2/2.5.0 for RKNN conversion because is the one used by RKLLAMA


- **For Whisper models**:

1. Download a model from https://huggingface.co/danielferr85/whisper-with-past-models-rknn from Hugging Face.
2. Create a folder inside the models directory in RKLLAMA for the model, For example: **whisper-large-v3-turbo** 
3. From the folder of the model, copy the `tokenizer` folder and the `.rknn` file for your platform from each of the folders `encoder`, `decoder` and `decoder_with_past`. Do not copy the `.onnx` files or the files for the other platform, because RKLLAMA loads each `.onnx` and `.rknn` file in the folder. Then copy `whisper.ini`, which is in the main folder of the repository. It contains `LANGUAGE=es` (Spanish): set your language, or leave the value empty.
4. The structure of the model **MUST** be like this:

   ```
   ~/RKLLAMA/models/
       └── whisper-large-v3-turbo
           └── encoder
               └── encoder_model_fp16_rk3588.rknn
           └── decoder
               └── decoder_model_fp16_rk3588.rknn
           └── decoder_with_past
               └── decoder_with_past_model_fp16_rk3588.rknn
           └── tokenizer
              └── tokenizer_config.json
              └── tokenizer.json
           └── whisper.ini
          
   ```
**IMPORTANT**
- The models can have any name but must ended with extension .rknn and must be in the correct folder structure
- The tokenizer folder is the same as the original official Whisper model 
- The whisper.ini file can be modified to adjust the properties of the VAD if needed
- `LANGUAGE` in whisper.ini is the language of the audio if a request has no `language`. It is a code such as `es`, or empty. If it is empty, the model gets no language token (see `documentation/api/ollama-compatibility.md`, "Transcription and translation")
- You must use rknn-toolkit 2.3.2/2.5.0 for RKNN conversion because is the one used by RKLLAMA

Done! You are ready to test the OpenAI endpoint /v1/audio/transcriptions to generate transcriptions. You can add it to OpenWebUI in the Audio section for STT. The audio file must be WAV, FLAC, MP3 or OGG, with at most 512 MB and 2 hours (see `documentation/api/ollama-compatibility.md`, "Transcription and translation").



### **EXPERIMENTAL - GGUF models on NPU**


This is still a **EXPERIMENTAL FEATURE**. Many bugs can appear.

- **For local server**:

1. You must build the llama.cpp fork from : https://github.com/invisiofficial/rk-llama.cpp. Pay attention to all the steps mention by the author.
2. Pass the flag --llamacpp to the server start pointing to the bin folder of build llamacpp where the ```llama-server``` executable exists.

- **For docker deployment server**:

1. The new Dockerfile include the build and configuration of llamacpp fork. Nothing must be done.



The structure of a GGUF model is similar to rkllm models. You need a folder with the name you want to call the model, and .gguf model and an optional config.ini file. FOr example

   ```
   ~/RKLLAMA/models/
       └── qwen3.5-4b:q8_0
           └── model.gguf (can have any name without 'mmproj', but must end in .gguf)
           └── config.ini (optional)
           └── mmproj.gguf (optional - the vision projector of a multimodal model. It needs the `mmproj` entry in config.ini)
           
          
   ```

   rkllama loads the first .gguf file by name as the model. It skips a file with 'mmproj' in its name, and the files that the `mmproj`, `model-draft` and `spec-draft-model` entries in `[ARGS]` of config.ini name. For images, always set the `mmproj` entry (see the examples below), because llama-server gets the projector only through this entry.

   Only a file with the lower-case ending `.gguf` counts as a model file. If the model folder or a subfolder also has an `.rkllm` file, rkllama uses the `.rkllm` file and not the `.gguf` file. To use the `.gguf` file, move it to a model folder of its own. If the file type of the folder of a loaded model changes, the next request waits for the running requests to the model, unloads it and loads the new file.

   The contents of the config.ini are llama.cpp environment vars for RKNPU inference explained by the author of the fork: https://github.com/invisiofficial/rk-llama.cpp/tree/rknpu2/ggml/src/ggml-rknpu2 (RKNPU_DOMAINS variable is skipped because rkllama handles it) and llama.cpp arguments for the llama-server process: https://github.com/invisiofficial/rk-llama.cpp/blob/rknpu2/tools/server/README.md (Your are only allowed to use arguments that starts with '--'). A value is read as written: `%` has no special meaning, and `%%` stays `%%`.

   The `model` of each answer is the model name of the request, without `library/` in front. rkllama starts llama-server with this name as the alias, and ignores `alias` in `[ARGS]` and `LLAMA_ARG_ALIAS` in `[ENV]`. `/v1/chat/completions` and `/v1/completions` can still answer a wrong name in two cases: the name of the model folder has a comma, because llama-server splits an alias there, or llama-server finds an `alias` in its own file `/etc/llama.cpp/config.ini` or `~/.config/llama.cpp/config.ini`.

   rkllama starts llama-server with these defaults. A value in config.ini replaces them. Variables that you set on the container or on the rkllama process do not reach llama-server.

   - One slot (`LLAMA_ARG_N_PARALLEL=1`): llama-server answers one request at a time, and other requests to the model wait. A request that gets nothing from llama-server for `max_seconds_waiting_worker_response` seconds (default 300) fails with HTTP 504. A stream that has already started ends with an error line instead. With more slots, rk-llama.cpp (tested at commit `e1862168d`) can answer overlapping requests to a Qwen3.5 model with wrong text and no error, or crash. Granite 350M and Gemma 3 1B gave correct text in a short test. To allow parallel requests, set `parallel = -1` in `[ARGS]`. llama-server then chooses the number of slots itself. Send two requests at the same time, several times, and compare the answers with those of single requests. If an answer is wrong, remove the line and unload the model. With a fixed number, such as `parallel = 4`, the slots divide the context between them. To let them share the full context, also add `kv-unified =`.
   - One memory arena (`MALLOC_ARENA_MAX=1`): rk-llama.cpp can read past the end of an NPU buffer, also for a single request, and llama-server then crashes. This setting makes the crash unlikely, but it is still possible. To use another value, set `MALLOC_ARENA_MAX` in `[ENV]`.

   Some examples of config.ini files:



   **For gpt-oss-20b:q8_0**

   ```
   [ENV]
   RKNPU_HYBRID=W8A8_HADAMARD

   [ARGS]
   mmap =
   no-repack=
   no-warmup=
   cache-type-k = q8_0
   cache-type-v = q8_0
   cache-ram = 2048
   batch-size = 2048
   ubatch-size = 2048
   top-p       = 1.0
   top-k       = 0
   min-p       = 0.01
   temp        = 1.0
   chat-template-kwargs = {"reasoning_effort": "low"}
   log-file = llamacpp.log (can have any name and be an absolute path if you dont want logs in the same model folder)
   ```


   **gemma-4-26b-a4b-it:ud-iq4_xs**

   ```
   [ENV]
   RKNPU_HYBRID=W4A4_HADAMARD

   [ARGS]
   mmap =
   no-repack=
   no-warmup=
   cache-type-k = q8_0
   cache-type-v = q8_0
   cache-ram = 2048
   batch-size = 2048
   ubatch-size = 2048
   ctx-size = 65536
   predict = 2048
   top-p       = 0.95
   top-k       = 64
   temp        = 1.0
   log-file = llamacpp.log (can have any name and be an absolute path if you dont want logs in the same model folder)
   ```


   **qwen3.5-4b:q8_0**

   ```
   [ENV]
   RKNPU_HYBRID=W8A8_STANDARD

   [ARGS]
   mmap =
   no-repack=
   no-warmup=
   cache-type-k = q8_0
   cache-type-v = q8_0
   cache-ram = 2048
   batch-size = 2048
   ubatch-size = 2048
   mmproj = mmproj-F16.gguf (projector for vision capabilities for the model)
   log-file = llamacpp.log (can have any name and be an absolute path if you dont want logs in the same model folder)
   ```

   For qwen3.5 follow the recomendations:
   - Thinking mode for general tasks: 
   temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0
   - Thinking mode for precise coding tasks (e.g. WebDev):
   temperature=0.6, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0
   - Instruct (or non-thinking) mode for general tasks: 
   temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0
   - Instruct (or non-thinking) mode for reasoning tasks: 
   temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0


   **Embeddings with a .gguf model**

   `/api/embed`, `/api/embeddings` and `/v1/embeddings` need a model that runs with embeddings on. Add this line to the `[ARGS]` section of its config.ini. If the file has no `[ARGS]` section, add one. A second `[ARGS]` section makes the file invalid. The value stays empty:

   ```
   embeddings =
   ```

   rkllama then starts llama-server with `--embeddings`. Use this only for a dedicated embedding model. Without the line, these requests answer HTTP 501.


NOTE: You can try the options that you prefer to find better performance. Open an issue in that fork to get help with that. RKllama only routes to a llama-server instance for .gguf models.

Tested models (all models downloaded from [unsloth](https://huggingface.co/unsloth)): 
- Gemma 4 E2B/E4B and MoE
- Qwen3.5 0.8B ...Qwen3.9 9B and MoE
- Qwen3.6 MoE
- IBM Granite 4.0 tiny MoE
- LFM2 MoE

For any question about deployment you can ask in issue: https://github.com/Ftelf/rkllama/issues

## Configuration

RKLLAMA uses a flexible configuration system that loads settings from multiple sources in a priority order:

See the [Configuration Documentation](documentation/configuration.md) for complete details.

## Uninstall

1. Remove the pyhton package rkllama
    ```
    pip uninstall rkllama
    ```

---

# New-Version

**Ollama API Compatibility**: RKLLAMA now implements key Ollama API endpoints, with primary focus on `/api/chat` and `/api/generate`, allowing integration with many Ollama clients. Additional endpoints are in various stages of implementation.

**Model Naming**: The name of the model folder is the model name, for example `qwen2.5:3b`.

**Improved Performance and Reliability**: Enhanced streaming responses with better handling of completion signals and optimized token processing.

**CPU Auto-detection**: Automatic detection of RK3588 or RK3576 platform with fallback to interactive selection.

**Debug Mode**: Detailed logs that can be enabled with the `--debug` flag.

**Simplified Model Management**: 
- Delete models with one command
- Pull models directly from Hugging Face with automatic Modelfile creation
- Custom model configurations through Modelfiles

If you have already downloaded models and do not wish to reinstall everything, please follow this guide: [Rebuild Architecture](./documentation/Guide/en/Rebuild-arch.md)

---

## Upcoming Features
- Add RKNN for onnx models (TTS, image classification/segmentation...)

---

System Monitor:

---

## Star History

![Star History Chart](https://api.star-history.com/svg?repos=notpunchnox/rkllama)

---

##  Author

*  [**NotPunchnox**](https://github.com/notpunchnox/rkllama)

##  Contributors

*  [**ichlaffterlalu**](https://github.com/ichlaffterlalu): Contributed with a pull request for [Docker-Rkllama](https://github.com/NotPunchnox/rkllama/tree/Rkllama-Docker) and fixed multiple errors.
*  [**TomJacobsUK**](https://github.com/TomJacobsUK): Contributed with pull requests for Ollama API compatibility and model naming improvements, and fixed CPU detection errors.
*  [**Yoann Vanitou**](https://github.com/yvanitou): Contributed with Docker implementation improvements and fixed merge conflicts.
*  [**Daniel Ferreira**](https://github.com/danielferr85): Contributed with Tools Support, OpenAI API compatibility and multiload RKLLM models in memory. Also improvements and fixes. Multimodal support implementation.
