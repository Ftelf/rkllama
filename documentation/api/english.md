# **RKLLama REST API Documentation**

## **Base URL**

```
http://localhost:8080/
```

---

## **Quick Reference**
### Key Commands:
- **List available models**: `GET /models`  
- **Load a model**: `POST /load_model`  
- **Unload the current model**: `POST /unload_model`  
- **Get the currently loaded models**: `GET /current_models`  
- **Download a model from Hugging Face**: `POST /pull`  
- **Delete a model**: `DELETE /rm`  

---

## **API Endpoints**

### **1. GET /models**
#### **Description**
Returns the list of available models in the `~/RKLLAMA/models` directory.

The request changes no file. An `.rkllm` or `.gguf` file that is directly in the models directory is not in the list. Each model needs its own folder: `<models>/<model name>/<file>`. At its start, the server logs one warning that names the files without a folder.

#### **Request**
```http
GET /models
```

#### **Response**
- **200 OK**: List of available models.
  ```json
  {
    "models": [
      "qwen2.5:3b",
      "tinyllama-chat:1.1b",
      "qwen3.5-4b:q8_0"
    ]
  }
  ```

- **500 Internal Server Error**: Directory not found.
  ```json
  {
    "error": "The models directory is not found."
  }
  ```

#### **Example**
```bash
curl -X GET http://localhost:8080/models
```

---

### **2. POST /load_model**
#### **Description**
Loads a specific model into memory.

#### **Request**
```http
POST /load_model
Content-Type: application/json
```

##### **Parameters**
```json
{
  "model_name": "qwen2.5:3b"
}
```

- `model_name` (required): the model to load. It is the name of the model folder.
- `from` and `huggingface_path` (optional, both or neither): the `.rkllm` file name and the Hugging Face repo for the tokenizer. With both, the server writes a new `Modelfile` for an `.rkllm` model from these values and the default settings (it replaces an existing one), then loads the model. Sending only one of them is a 400. Two `null` values count as neither.

#### **Response**
- **200 OK**: Model loaded successfully.
  ```json
  {
    "message": "Model <model_name> loaded successfully."
  }
  ```

- **200 OK**: The model is already loaded; nothing is done.
  ```json
  {
    "error": "A model is already loaded. Nothing to do."
  }
  ```

- **400 Bad Request**: The body is invalid JSON, is empty, or is not a JSON object.
  ```json
  {
    "error": "Request body must be a JSON object"
  }
  ```

- **400 Bad Request**: `model_name` is missing or null.
  ```json
  {
    "error": "Please enter the name of the model to be loaded."
  }
  ```

- **400 Bad Request**: The name is not a text, is empty, `.` or `..`, has a control character (for example a line break or a NUL byte) or more than one `/`, is longer than 255 bytes in UTF-8, or is not encodable, such as a lone surrogate. `library/m` is the model `m` (`model_naming.md`, "Optional namespace").
  ```json
  {
    "error": "Invalid model name"
  }
  ```

- **400 Bad Request**: Only one of `from` and `huggingface_path` is sent. The error names the missing key; nothing is loaded or written.
  ```json
  {
    "error": "Missing 'huggingface_path': send both 'from' and 'huggingface_path', or neither."
  }
  ```

- **400 Bad Request**: `from` or `huggingface_path` is not a text, is empty or only spaces, or has a line break, another character that is not printable, a `"` or a `\`. The error names the key; nothing is loaded or written.
  ```json
  {
    "error": "Invalid 'from': send a text on one line without a double quote or a backslash."
  }
  ```

- **400 Bad Request**: `from`, or `FROM` of the `Modelfile`, does not name an `.rkllm` file in the model directory or a subdirectory of it. An absolute path and a path with a `..` part are refused. A symbolic link in the model directory is accepted. An existing `Modelfile` stays unchanged.
  ```json
  {
    "error": "No .rkllm file 'model.rkllm' in '<model_name>' directory."
  }
  ```

- **400 Bad Request**: The load failed. The `error` text says why: no `Modelfile` (and no `from` / `huggingface_path`), no `FROM` or `HUGGINGFACE_PATH` in the `Modelfile`, or the model could not be loaded into memory.

- **404 Not Found**: The model directory does not exist (or is a plain file), or the name has another namespace than `library`, for example `alice/m`. The error has the name as the request sent it.
  ```json
  {
    "error": "model '<model_name>' not found"
  }
  ```

- **404 Not Found**: The model directory and its subdirectories have no `.rkllm`, `.gguf`, `.rknn` or `.onnx` file.
  ```json
  {
    "error": "Model file not found in '<model_name>' directory"
  }
  ```

- **503 Service Unavailable**: Models with running requests hold all model slots, and none became free within `max_seconds_waiting_worker_response`.
  ```json
  {
    "error": "Cannot load model '<model_name>': all <n> model slots (max_number_models_loaded_in_memory) are taken by models with running requests, waited <seconds> seconds. Try again later."
  }
  ```

#### **Example**
```bash
curl -X POST http://localhost:8080/load_model \
-H "Content-Type: application/json" \
-d '{"model_name": "qwen2.5:3b"}'
```

---

### **3. POST /unload_model**
#### **Description**
Unloads the currently loaded model. If the model has running requests, the call waits for them to finish, for at most `max_seconds_waiting_worker_response` seconds (config section `[model]`), then stops the model. A request still running at that point is aborted. `POST /unload_models` (all models), `DELETE /rm` and `DELETE /api/delete` (before the files are deleted) and an `/api/generate` request without a prompt (Ollama's unload) behave the same way.

If the model still loads, these calls also wait for the end of the load and of the request that caused it. If the worker process of the model already starts when the limit is over, the model stops right after the load. A load that still waits at this moment, for another load or for a free NPU domain, is not stopped: the model can be loaded after the answer. A delete then removes the files before this load reads them. Only `POST /unload_model` does not wait for a load: it answers HTTP 400, because the model is not loaded yet.

#### **Request**
```http
POST /unload_model
Content-Type: application/json
```

##### **Parameters**
```json
{
  "model_name": "qwen2.5:3b"
}
```

- `model_name` (required): the model to unload. If it is missing, `model` is read.

#### **Response**
- **200 OK**: Success.
  ```json
  {
    "message": "Model <name> successfully unloaded!"
  }
  ```

- **400 Bad Request**: The request has no model name.
  ```json
  {
    "error": "Please enter the name of the model to be unloaded."
  }
  ```

- **400 Bad Request**: The model is not loaded. This is also the answer for a model that does not exist.
  ```json
  {
    "error": "No model <name> are currently loaded."
  }
  ```

- **400 Bad Request**: The name is invalid, as for `/load_model`.
  ```json
  {
    "error": "Invalid model name"
  }
  ```

- **404 Not Found**: The name has another namespace than `library`. `library/m` is the model `m`, and the two texts above that have `<name>` show it as `m`.
  ```json
  {
    "error": "model 'alice/m' not found"
  }
  ```

#### **Example**
```bash
curl -X POST http://localhost:8080/unload_model \
-H "Content-Type: application/json" \
-d '{"model_name": "qwen2.5:3b"}'
```

`/api/generate` without `prompt` and `/api/chat` without `messages` unload the model too, if `keep_alive` is `0`. Without `keep_alive` they load it. Details, also for the other values of `keep_alive`: `ollama-compatibility.md`, "Load or unload a model" and "How long a model stays loaded".

---

### **4. GET /current_models**
#### **Description**
Returns the models currently loaded in memory. `GET /api/ps` answers the same.

#### **Request**
```http
GET /current_models
```

#### **Response**
- **200 OK**: Success. The `models` list is empty when no model is loaded.
  ```json
  {
    "models": [
      {
        "name": "qwen2.5:3b",
        "model": "qwen2.5:3b",
        "size": 3606720000,
        "size_vram": 3606720000,
        "digest": "4c1f0e6a9b7d25838e0c5fd1a2b6937740d8e5c1f3a96b2e7d04c8515ea3f96b",
        "details": {
          "parent_model": "",
          "format": "rkllm",
          "family": "llama",
          "families": ["llama"],
          "parameter_size": "3B",
          "quantization_level": "Q8_0"
        },
        "expires_at": "2026-12-07T11:30:00.000+01:00",
        "context_length": 4096,
        "loaded_at": "2026-12-07T11:00:00.000+01:00",
        "base_domain_id": [0],
        "last_call": "2026-12-07T11:00:00.000+01:00",
        "loaded_by": "curl/8.5.0"
      }
    ]
  }
  ```

#### **Example**
```bash
curl -X GET http://localhost:8080/current_models
```

---

### **5. POST /pull**
#### **Description**
Downloads and installs a model from Hugging Face.

#### **Request**
```http
POST /pull
Content-Type: application/json
```

##### **Parameters**
```json
{
  "model": "<owner>/<repo>/[<folder>/]<file>[/<custom name>]",
  "model_name": "<custom name>"
}
```
- `model`: required. Hugging Face path `<owner>/<repo>/[<folder>/]<file>`. The repo is the first two segments. The file is the first segment after them that ends with `.rkllm`, `.gguf` or `.rknn` (lower case only), and it can be in one folder or in several. The model directory gets the file without the folder.
- `model_name`: optional. Name of the model directory. Default: the text after `<file>/` in `model`, or the file name if there is none. The name can start with `library/`, but not with another namespace (`model_naming.md`, "Optional namespace"). `model_name` wins over it.

If the server has a Hugging Face token (for example `HF_TOKEN` in its environment), the pull uses it. So each client that can reach the server can pull each file that this token can open, also from a gated or private repository. With `HF_HUB_DISABLE_IMPLICIT_TOKEN=1` in the environment of the server, a pull sends no token.

#### **Response**
- **200 OK**: Download in progress.
```txt
Downloading <file> (<size> MB)...
<progress>%
```
One line for each whole percent. `<file>` is the path in the repository, with the folder.

After the download of an `.rkllm` file, the pull also downloads the tokenizer, if the model has no `tokenizer/` directory. These lines can follow, and none of them is an error:
```txt
tokenizer repository: <repository>
'<owner>/<repo>' has no tokenizer files, and its model card does not name exactly one base model. Set HUGGINGFACE_PATH in the Modelfile of '<custom name>'
the tokenizer of <repository> could not be downloaded or saved. The first request tries again. If that fails too, set HUGGINGFACE_PATH in the Modelfile of '<custom name>'
the existing tokenizer/ of '<custom name>' stays
```

- **200 OK with an `Error` line**: Errors are streamed as plain-text lines inside the same 200 answer, never as a 400 status (a body that is not a JSON object fails with a 500 instead). Possible lines:
```txt
Error: Model not specified.
Error: Invalid path '<model>'
Error: <message>
Error: Unable to retrieve file size.
Error during download: <message>
```
If Hugging Face refuses the download, `<message>` names the file, the repository and the HTTP status. For an unexpected error it is a fixed text, and the cause is in the server log.

If the download of the model file fails, if its SHA-256 is wrong or if the client disconnects during the download, an existing model with the same name does not change. The next pull of the same file continues a stopped download. Pulls of the same file at the same time share one download. If the pull succeeds, it replaces a file with the same name and writes a new Modelfile. An `.rknn` file keeps an existing Modelfile. If an `.rkllm` file has another name than the `FROM=` of the old Modelfile, the pull renames `tokenizer/` to `tokenizer.old-<number>`. Other files of the model directory stay. Details in `ollama-compatibility.md`, "Pull a model".

#### **Example**
```bash
curl -X POST http://localhost:8080/pull \
-H "Content-Type: application/json" \
-d '{"model": "<owner>/<repo>/<file>", "model_name": "<custom name>"}'
```

`POST /api/pull` does the same download, but answers with the JSON objects and the error statuses of Ollama. Details in `ollama-compatibility.md`, "Pull a model".

---

### **6. DELETE /rm**
#### **Description**
Deletes a specific model. A loaded model is unloaded first, as by `POST /unload_model`: the call waits for its running requests. If the model still loads, the call also waits for the end of the load.

If the model directory is a symbolic link, `DELETE /rm` and `DELETE /api/delete` remove only the link, also when its target is missing. The files behind the link stay, so the delete does not free their disk space.

#### **Request**
```http
DELETE /rm
Content-Type: application/json
```

##### **Parameters**
```json
{
  "model": "qwen2.5:3b"
}
```

#### **Response**
- **200 OK**: Success.
  ```json
  {
    "message": "The model has been successfully deleted!"
  }
  ```

- **400 Bad Request**: The name is not a text, is empty, `.` or `..`, has a control character (for example a line break or a NUL byte) or more than one `/`, is longer than 255 bytes in UTF-8, or is not encodable, such as a lone surrogate. `library/m` is the model `m` (`model_naming.md`, "Optional namespace").
  ```json
  {
    "error": "Invalid model name"
  }
  ```

- **404 Not Found**: Model not found, or the name has another namespace than `library`, for example `alice/m`. The error has the name as the request sent it.
  ```json
  {
    "error": "model '{model}' not found"
  }
  ```

#### **Example**
```bash
curl -X DELETE http://localhost:8080/rm \
-H "Content-Type: application/json" \
-d '{"model": "qwen2.5:3b"}'
```

---

## **Tool/Function Calling**

RKLLama supports comprehensive tool calling functionality with full Ollama API compatibility. Tools allow models to call external functions with structured parameters.

### **Supported Endpoints**
- **`/api/chat`** - Full tool calling support  
- **`/api/generate`** - Tool detection in generated text

### **Basic Tool Call Request**

```bash
curl -X POST http://localhost:8080/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen2.5:3b",
    "stream": false,
    "messages": [
      {"role": "user", "content": "What is the weather in Paris?"}
    ],
    "tools": [
      {
        "type": "function",
        "function": {
          "name": "get_current_weather",
          "description": "Get the current weather in a given location",
          "parameters": {
            "type": "object",
            "properties": {
              "location": {
                "type": "string",
                "description": "The city and state, e.g. San Francisco, CA"
              },
              "format": {
                "type": "string",
                "enum": ["celsius", "fahrenheit"],
                "description": "Temperature unit to use"
              }
            },
            "required": ["location"]
          }
        }
      }
    ]
  }'
```

### **Tool Call Response Format**

When a model calls a tool, the response includes `tool_calls`:

```json
{
  "model": "qwen2.5:3b",
  "created_at": "2024-12-21T10:30:00.000Z",
  "message": {
    "role": "assistant",
    "content": "",
    "tool_calls": [
      {
        "id": "call_3f9a2c71",
        "function": {
          "index": 0,
          "name": "get_current_weather",
          "arguments": {
            "location": "Paris, FR",
            "format": "celsius"
          }
        }
      }
    ]
  },
  "done_reason": "stop",
  "done": true
}
```

### **Model Compatibility**

| Model Type | Format | Support Level |
|------------|--------|---------------|
| **Qwen 2.5+** | `<tool_call></tool_call>` tags | ✅ Native |
| **Qwen3.5** | `<tool_call>` with `<function=...>` XML | ✅ Native |
| **Granite 4.2** | `<tool_call>` with `<function=...>` XML | ✅ Native |
| **Llama 3.2+** | JSON object without a tag | ⚠️ No text before the call. A second call can be text |
| **Other LLMs** | JSON object without a tag | ⚠️ As Llama 3.2. Calls in tags that rkllama does not know, for example those of Gemma 4, stay text (see `ollama-compatibility.md`, "Answer parsers") |

### **Features**

- **Form of a call from the chat template** of the model, by the rules of Ollama (`tools.md`, "Models without an Answer Parser")
- **Streaming support** - tool calls work in both streaming and non-streaming modes
- **Format normalization** - automatically handles `parameters` vs `arguments`
- **Multiple tool calls** in a single response
- **Thinking-aware** - with thinking on, the thinking text is sent apart from the answer and calls are searched only in the answer. A call drafted while thinking is not a call, except for a model with the answer parser `qwen3.5`
- **Answer parser** - the line `PARSER=qwen3.5` in the Modelfile, or `tokenizer/config.json` of a Qwen3.5 model, selects the parser of Ollama for this family. The names `qwen4` and `ornith` select the same parser. `/api/show` has its name in `parser`. Details: `ollama-compatibility.md`, "Answer parsers"
- **Prompt of Qwen3.5** - rkllama writes the prompt of Qwen3.5, Qwen3.6 and Qwen3-Next as the renderer of Ollama does. So a last message from the assistant is continued. The line `RENDERER=qwen3.5` in the Modelfile selects it, and `RENDERER=none` goes back to the chat template. Details: `ollama-compatibility.md`, "Prompt of Qwen3.5 (renderer)"

### **Thinking Output**

With thinking on, `/api/chat` and `/api/generate` send the thinking text apart from the answer, as Ollama does: in `message.thinking` on `/api/chat` and in `thinking` on `/api/generate`, in a non-stream answer and in every stream chunk that carries thinking. The field is left out when there is no thinking. `content` (`response` on `/api/generate`) holds only the answer, and the `<think>` and `</think>` tags of the thinking are not sent. The thinking starts when the prompt ends with `<think>` or when the model writes `<think>` first. A model that writes no `<think>` after a prompt that does not end with it gives only an answer. With thinking off, nothing changes.

```json
{
  "model": "qwen3.5:2b",
  "message": {
    "role": "assistant",
    "content": "It is sunny in Paris.",
    "thinking": "The user asks about the weather in Paris."
  },
  "done_reason": "stop",
  "done": true
}
```

On `/v1/chat/completions` the thinking is `reasoning`, in `message` and in each streamed `delta`. `/v1/completions` leaves the thinking out of `text`. Details: `ollama-compatibility.md`, "Thinking".

For complete documentation, see the [Tool Calling Guide](./tools.md).

---

### **7. GET /**
#### **Description**
Answers `Ollama is running` as plain text, as Ollama does. A client can use it to check that the server runs. `HEAD /` answers the same status without a body.

#### **Response**
- **200 OK** (`Content-Type: text/plain; charset=utf-8`):
  ```text
  Ollama is running
  ```

#### **Example**
```bash
curl -X GET http://localhost:8080/
```

---

## **Error Handling**
- **400**: Bad Request due to incorrect parameters, e.g. a prompt longer than the model's context (also with images), an embedding input longer than the context with `"truncate": false`, or a context length that has no room for an embedding input (details in `ollama-compatibility.md`, "Embedding input longer than the context"), token ids instead of text (`ollama-compatibility.md`, "Token ids as input"), an invalid `truncate`, `dimensions` or `encoding_format` value in an embedding request, or an embedding vector with NaN or Inf (`ollama-compatibility.md`, "Fields of the embed routes"), an invalid `keep_alive` value on a route that reads the field (`ollama-compatibility.md`, "How long a model stays loaded"), a `prompt` that is not a text on `/api/generate` (`ollama-compatibility.md`, "Load or unload a model"), for an `.rkllm` model a chat message whose `content`, `role` or `images` has a wrong type, on `/v1/chat/completions` also a message without `content` and without `tool_calls`, or a part in `content` that is not a text or an image, a `system` that is not a text or null or an `images` that is not a list of texts or null on `/api/chat` or `/api/generate` (`ollama-compatibility.md`, "Fields of a chat message"), for an `.rkllm` model `images` beside the `messages` of `/api/chat` without a `user` message (`ollama-compatibility.md`, "Place of an image in a chat"), an image that is not base64 data, for example a file path or a URL, on `/v1/chat/completions` and `/v1/embeddings` for a `.gguf` model also an audio that is not base64 data and each video (`ollama-compatibility.md`, "Images, audio and video in a request"), for a `.gguf` model a `content` or a `system` that is not a text on `/api/chat` or `/api/generate`, an image for an `.rkllm` model without a vision encoder (`ollama-compatibility.md`, "Errors on /v1"), an invalid `think` or `reasoning_effort` value, a message `reasoning` that is not a string or null on `/v1/chat/completions`, a tool call whose `arguments` are neither a JSON object nor a string that holds one, in a message on `/v1/chat/completions` (`ollama-compatibility.md`, "Errors on /v1"), an invalid `stream_options` on `/v1/chat/completions` or `/v1/completions`, for an `.rkllm` model an invalid `response_format` on `/v1/chat/completions`, or a JSON schema with a wrong structure, in `format` on `/api/chat` and `/api/generate` or in `response_format` (`ollama-compatibility.md`, "Ask for JSON"), an `options` that is not an object or null, a number option that is too large, or a number field of a wrong type on `/v1` (`ollama-compatibility.md`, "Number options of a request"), an `options.stop` that is not a list of texts on `/v1/embeddings`, for an `.rkllm` model a `stop` list with an item that is not a text on `/v1/completions` (`ollama-compatibility.md`, "Stop texts"), an invalid `prompt`, `size`, `n`, `seed`, `output_format`, `num_inference_steps` or `guidance_scale` on `/v1/images/generations` (`ollama-compatibility.md`, "Image generation", which also describes the other fields), or a request to think sent to a model that cannot think (`ollama-compatibility.md`, "Thinking").
- **400 `Invalid model name`**: on every route that takes a model name (chat, generate, embed, `/api/show`, `/load_model`, `/unload_model`, `/rm`, create, delete, `/api/pull`, `/v1/models/<id>`, the audio and image routes, and `GET /files/<model>/images/<file>`), when the namespace or the model name is not a single directory name: `.`, `..`, empty, or more than one `/`, or when one of them contains a control character (for example a line break or a NUL byte, `\u0000`), is longer than 255 bytes (counted in UTF-8, so `é` counts twice) or cannot be encoded (a lone surrogate such as `\ud800`). `library/` before the name is accepted on each of these routes except `GET /files`, and `library/m` is the model `m`. With another namespace, for example `alice/m`, create and the local model name of a pull answer this 400, and the other routes answer 404 (`model_naming.md`, "Optional namespace"). The request is rejected before anything is read, loaded or written, so delete and `/rm` answer 400, not 404, for such a name. `/pull` rejects an invalid local model name the same way, but not with an HTTP 400: it answers 200 with the text stream line `Error: Invalid model name` and downloads nothing.
- **400** on `/api/create`, `/api/pull`, `/api/delete`, `/api/show`, `/api/chat`, `/api/generate`, `/api/embed`, `/api/embeddings`, `/v1/images/generations`, `/v1/audio/speech` and `/load_model`: `Request body must be a JSON object` for invalid JSON, an empty body, a body that the client cut off or JSON that is not an object (`/api/show` no longer rewrites `'` to `"`, so a body in single quotes is invalid JSON); `Missing model name` (create, pull, delete and show) when a request has no usable model name. These four routes take `model`. They take the legacy `name` only if `model` is missing, null or an empty text, as in Ollama. A `model` of another type, for example a number, answers 400 also with a `name`. `/api/create` also answers 400 `Invalid Modelfile: missing FROM or HUGGINGFACE_PATH` when `modelfile` is missing, null, not a string, or has no `FROM=` or no `HUGGINGFACE_PATH=` line with a value; it writes nothing then. It answers 400 `Invalid Modelfile: FROM must name a file in the model directory` and writes nothing when `FROM` is an absolute path or has a `..` part, but the file does not need to exist yet. It answers 400 `Invalid Modelfile: the text cannot be encoded as UTF-8` and writes nothing when the text has a lone surrogate such as `\ud800`. `/api/create` reads only `model` (or `name`) and `modelfile`: when `modelfile` is missing, null, not a string, empty or only whitespace, a non-null Ollama field it does not implement (`from`, `files`, `template`, `system`, `parameters`, `messages`, `license`, `quantize`, `renderer`, `parser`, `draft_files`, `draft_quantize`, `requires`, `capabilities`) answers 400 `Unsupported field: <name>` instead, naming the first one in that order, and writes nothing; with a `modelfile` these fields are ignored. `/api/pull` also answers 400 for a name of the Ollama registry (fewer than three parts), for a path without a file that ends with `.rkllm`, `.gguf` or `.rknn`, and for a path that cannot stand in a Modelfile or has a part `.` or `..`. For an `.rkllm` model, `/api/generate` also answers 400 `raw must be a boolean`, and `raw mode does not support template, system, or context` when a raw request has one of these fields with a value. For an `.rkllm` model, `/api/generate` and `/v1/completions` answer 400 `<model> does not support insert` when `suffix` is not empty, and `suffix must be a string` when it is not a text or null (`ollama-compatibility.md`, "Text after the answer"). `/api/chat`, `/api/generate`, `/v1/chat/completions` and `/v1/completions` answer 400 `stream must be a boolean` when `stream` is not a boolean or null. For a `.gguf` model, this does not apply to `/v1/chat/completions` and to `/v1/completions` with a `prompt`, because rkllama sends the fields of these requests to llama-server unchanged. `/v1/audio/translations` answers 400 when the model is not a Whisper model. The chat, generate and embed routes on `/api` and `/v1` answer 400 `"<model>" does not support chat` (or `generate`, `embeddings`) for an RKNN model. The audio routes answer 400 `"<model>" does not support speech` (or `audio input`) for an `.rkllm` or `.gguf` model. `/v1/audio/speech` answers 400 when `input` is not a text of 1 to 4,096 characters, `voice` is not a text, `response_format` is not `mp3`, `opus`, `aac`, `flac`, `wav` or `pcm`, `response_format` needs `ffmpeg` and the server does not have it (`ollama-compatibility.md`, "Speech"), `speed` is not a number from 0.25 to 4.0, or `stream_format` is not `audio`. Except for `input`, null counts as not sent. `/v1/audio/transcriptions` answers 400 when `stream` is turned on. No model is loaded then.
- **400** on `/v1/audio/transcriptions` and `/v1/audio/translations`: `response_format "<value>" is not supported, use json or text` for any other `response_format` than `json`, `text` or an empty value. Ollama also has `verbose_json`, rkllama does not support it yet ([#512](https://github.com/Ftelf/rkllama/issues/512)). For a Whisper model also a `language` that Whisper does not know. On `/v1/audio/transcriptions` also any `to_language`, and on `/v1/audio/translations` a `to_language` that is not English. Also a `file` that is empty, that cannot be opened (use WAV, FLAC, MP3 or OGG), that is longer than 7,200 seconds, or that has a sample rate over 384,000 Hz. No model is loaded then. Details in `ollama-compatibility.md`, "Transcription and translation".
- **400 `The final prompt has the text "<image>" <marks> time(s) for <images> image(s), but the RKLLM runtime needs it exactly once for each image. rkllama adds it to the message that has the image, but not to a raw prompt. The chat template can leave out a text with an image`**: a chat or generate request with images for an `.rkllm` model. The word `<image>` in any text that gets into the prompt counts too. With `"raw": true`, the client must write one `<image>` for each image into the prompt. The model is loaded, but does not run. Details in `ollama-compatibility.md`, "Images, audio and video in a request".
- **400 `Failed to load image`** and **400 `The image has <width>x<height> pixels, more than the limit of <limit> (max_image_pixels in the section [model])`**: a chat or generate request for an `.rkllm` model with an image that cannot be decoded, or that has too many pixels. The model is loaded, but does not run. Details in `ollama-compatibility.md`, "Images, audio and video in a request".
- **413** on `/v1/audio/transcriptions` and `/v1/audio/translations`: a text field of the form is longer than 500,000 bytes, or the `file` is larger than 512 MB. No model is loaded then.
- **403 `This origin is not allowed. To allow it, add it to the key origins in [server]`**: on every route, when the `Origin` header names a web origin that is not permitted. The route does not run. Details in `configuration.md`, "Web Pages that Use the API".
- **404**: Resource not found.  
- **404 `model '<name>' not found`**: `/api/show`, `/load_model`, the chat, generate and embed routes on `/api` and `/v1`, and the audio and image routes on `/v1`, when the model directory does not exist (or is a plain file). Also `/api/delete` and `/rm`, when the models directory has nothing with this name. Also `/v1/models/<id>`, when `/v1/models` does not list the model. Also each of these routes and `/unload_model`, when the name has another namespace than `library`, for example `alice/m`. `<name>` is the name as the request sent it, for example `library/x`.
- **404 `Model file not found in '<name>' directory`**: `/load_model`, the chat, generate and embed routes on `/api` and `/v1`, and the audio routes on `/v1` (`/v1/audio/translations` only for a Whisper model), when the model directory and its subdirectories have no `.rkllm`, `.gguf`, `.rknn` or `.onnx` file. No model is loaded. Also `/api/show`, when it finds no `.rkllm` or `.gguf` file.
- **404** on `/api/pull`: the file or the repository does not exist at Hugging Face, or is not accessible (HTTP 401, 403 or 404 of Hugging Face).
- **404 `Image not found`**: `GET /files/<model>/images/<file>` when the model has no such image file (missing, a directory, `.` or `..`, a name with a NUL byte or longer than 255 bytes), or has no directory or no `images/` folder. An invalid model name is the 400 above, not this 404. How rkllama builds this URL from the `Host` header, and that the files stay until the model is deleted, is in `ollama-compatibility.md`, "Image generation".
- **499**: the client closed its connection before the answer was complete, and the request was aborted (chat, completion and embedding requests of rkllm models: non-stream `/api/chat`, `/api/generate`, `/v1/chat/completions` and `/v1/completions`; a stream only before its first token; `/api/embed`, `/api/embeddings` and `/v1/embeddings`. `.gguf` models are not checked. `/api/pull` with `"stream": false` is checked too, and its download stops if no other pull needs the same file. `/v1/images/generations` is checked only until its first image starts). A client that closed only its sending side can still read this answer; details in `ollama-compatibility.md`, "A client that disconnects before the answer is complete".
- **500**: Internal server error. Also a number in `options` of a wrong type on the `/api` routes, for example `option "num_ctx" must be of type integer` (`ollama-compatibility.md`, "Number options of a request"), for an `.rkllm` model a `stop` in `options` that is not a list of texts or null on the `/api` routes (`ollama-compatibility.md`, "Stop texts"), for an `.rkllm` model a `format` (or a `schema` in `response_format`) that is not `"json"`, an object, `""` or null, with the message `invalid format: ...` (`ollama-compatibility.md`, "Ask for JSON"), and a wrong value in the Modelfile, also on `/load_model` (`ollama-compatibility.md`, "Wrong values in a Modelfile").
- **500 `Internal server error; details are in the rkllama server log`**: an unexpected error on an `/api` or `/v1` route, on `/load_model` or on `/current_models`, for example `/api/show` for a model whose Modelfile is not UTF-8. The answer is JSON, and the server log has the details. Ollama sends the text of the error instead (`ollama-compatibility.md`, "Errors on /v1"). `/rm`, `/unload_model`, `/unload_models` and `/models` answer an HTML page for such an error.
- **500 `Model '<name>' is not loaded (it may have been unloaded for another model). Try again.`**: a chat, generate or embed request of an `.rkllm` model, or a request on an audio route, whose model was unloaded after its load and before its task. This is rare, for example an unload over the API that reached its time limit.
- **500 `The vision encoder of model '<name>' gave <n> image tokens for <n> image(s), but N_IMAGE_TOKENS=<n> in the Modelfile needs <n>`**: a chat or generate request with an image for an `.rkllm` model whose `N_IMAGE_TOKENS` does not match its vision encoder. Correct the line in the Modelfile.
- **500 `Modelfile of model '<name>': <KEY> must be a whole number, not <value>`**: a chat or generate request with an image for an `.rkllm` model whose `IMAGE_WIDTH`, `IMAGE_HEIGHT` or `N_IMAGE_TOKENS` is missing (`null`), empty or not a whole number. Correct the line in the Modelfile.
- **500 `The worker of model '<name>' failed the vision encoder task. Check the rkllama server log.`**: a chat or generate request with an image for an `.rkllm` model whose vision encoder failed, for example because of a damaged `.rknn` file, or whose worker exited.
- **400 `<field>: <reason>`**, for example `tools.0.function.name: Input should be a valid string`: a chat request of an `.rkllm` model with a renderer (Qwen3.5), if a tool, a tool call or the `thinking` of an assistant message has a field of a wrong type. Also `tools: the nesting is too deep` and `tools: a number is NaN or too large`, or the same with `tool_calls`. Details in `ollama-compatibility.md`, "Prompt of Qwen3.5 (renderer)".
- **500 `The chat template of model '<name>' refused the request: ...`**: a chat or generate request of an `.rkllm` model whose chat template refuses the messages or the thinking level, for example a chat without a user message, if the template wants one. The end of the message is the text of the template. If the template only refuses the `system` role, there is no error (`ollama-compatibility.md`, "System prompt"). If it refuses two messages of one role in a row, rkllama joins them and asks it once more (`ollama-compatibility.md`, "Neighbour messages of one role").
- **500 `The tokenizer of model '<name>' needs its own Python code, ...`**: chat and generate requests of an rkllm model whose tokenizer has its own code and no `tokenizer.json`. Details in `ollama-compatibility.md`, "Tokenizers with their own code".
- **500** with a text such as `EOF`: a chat request with `tools` of an `.rkllm` model with the answer parser `qwen3.5`, or whose chat template has `<function=`, for example Granite 4.2, if the model wrote a closed tool call that cannot be parsed. After the first chunk of a stream, it is an error line. Without `tools`, there is no error, and the call is text in the answer. Details in `ollama-compatibility.md`, "Answer parsers".
- **500 `Failed to load the tokenizer of model '<name>'. Check its tokenizer/ folder and HUGGINGFACE_PATH in its Modelfile; details are in the rkllama server log`**: chat and generate requests of an rkllm model whose tokenizer could not be downloaded or loaded, for example without an internet connection on the first request, or with an incomplete `tokenizer/` directory. The server log has the cause. An embed request still works, but without the check of the input length.
- **501**: an embedding request for a `.gguf` model that runs without embeddings turned on; details in `ollama-compatibility.md`, "Generate and embed with .gguf models".
- **503**: models with running requests hold all model slots, and none became free in time (`/load_model`, and the chat, generate and embed routes). Or the file type of a loaded model changed, and its running requests did not end in time (the chat, generate, embed and audio routes).
- **504**: the model's worker did not answer within `max_seconds_waiting_worker_response`, or a request to `/v1/images/generations` waited longer than that for another image request (Ollama `/api/*` and OpenAI `/v1/*` endpoints; a stream gets it only before its response starts, for a model with an answer parser before its first chunk, later it ends with an error line). Sent with the header `x-should-retry: false`; details in `ollama-compatibility.md`, "Worker timeouts".
- **`.gguf` models**: an HTTP error of llama-server keeps its status, also when the request asks for a stream. The body has the error shape of the API that the client used. If the arguments of a tool call are not a JSON object, for example because the token limit cut the call, `/api/chat` without a stream answers **500** `llama-server returned invalid tool call arguments for "<name>"`. A stream keeps its status 200 and ends with an error line; details in `ollama-compatibility.md`, "Errors of llama-server (.gguf models)".
- On `/v1/*`, the error body of a chat, completion or embedding request (rkllm and `.gguf` models), of an image, speech, transcription or translation request (RKNN models) and of `/v1/models` and `/v1/models/<id>` is an OpenAI error object (`message`, `type`, `param`, `code`); details in `ollama-compatibility.md`, "Errors on /v1".

---

## **Practical Tips**
- **Parameter Validation**: Always double-check model names and file paths.  
- **Default system prompt**: the `SYSTEM="..."` line in the Modelfile of an `.rkllm` model is the system prompt of chat and generate requests that have none. Details in `ollama-compatibility.md`, section "System prompt".  
- **Raw prompt**: `/api/generate` with `"raw": true` sends the prompt to an `.rkllm` model without the chat template. Details: `ollama-compatibility.md`, "Send a prompt without the chat template".  
- **Troubleshooting**: Check server logs for more details on internal errors.