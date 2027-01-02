# RKLLAMA - Ollama API Compatibility

## Overview

RKLLAMA now implements an Ollama-compatible API, providing an interface that matches key Ollama endpoints. This enables integration with many tools and scripts designed for Ollama's API, particularly those using the chat and generate functionality.

## Supported Endpoints

| Endpoint | Method | Description | Status |
|----------|--------|-------------|--------|
| `/` | GET, HEAD | Answers `Ollama is running` (plain text) | ✅ |
| `/api/tags` | GET, HEAD | List available models | ✅ |
| `/api/version` | GET, HEAD | Get the version of rkllama, not of an Ollama release | ✅ |
| `/api/show` | POST | Show model information | ✅ |
| `/api/create` | POST | Create model from Modelfile (`model` + `modelfile` only, see "Important Differences") | ⚠️ Basic implementation |
| `/api/pull` | POST | Pull a model file from Hugging Face, not from the Ollama registry (see "Pull a model") | ⚠️ Hugging Face only |
| `/api/delete` | DELETE | Delete a model | ✅ |
| `/api/generate` | POST | Generate a completion | ✅ |
| `/api/chat` | POST | Generate a chat completion | ✅ **With Tool Calling** |
| `/api/embeddings` | POST | Generate one embedding (legacy, reads only `prompt`, see "Fields of the embed routes") | ✅ |
| `/api/embed` | POST | Generate embeddings | ✅ (`truncate` and `dimensions` applied for `.rkllm` models, see "Embedding input longer than the context" and "Fields of the embed routes") |

## Usage Examples

### Chat Completion (`/api/chat`)

This endpoint uses a chat-style format with message roles and is best for multi-turn conversations:

```bash
curl -X POST http://localhost:8080/api/chat -d '{
  "model": "qwen2.5:3b",
  "messages": [
    {"role": "user", "content": "Hello, how are you today?"}
  ]
}'
```

### Generate Completion (`/api/generate`)

This endpoint is used for single-turn completions based on a prompt:

```bash
curl -X POST http://localhost:8080/api/generate -d '{
  "model": "qwen2.5:3b",
  "prompt": "Write a poem about AI"
}'
```

### Load or unload a model (no `prompt` or `messages`)

As in Ollama (`server/routes.go`, `GenerateHandler` and `ChatHandler`), an `/api/generate` request without `prompt` and an `/api/chat` request without `messages` generate nothing. This holds for `.rkllm` and `.gguf` models. A missing field, `null` and an empty value (`""` or `[]`) do the same.

```bash
# Load the model, or keep it loaded and start its idle time again
curl -X POST http://localhost:8080/api/generate -d '{"model": "qwen2.5:3b"}'

# Unload the model
curl -X POST http://localhost:8080/api/generate -d '{"model": "qwen2.5:3b", "keep_alive": 0}'
```

The answer is one JSON object, also with `"stream": true`. `done_reason` is `load` or `unload`:

```json
{"model": "qwen2.5:3b", "created_at": "2026-12-22T10:00:00.000000Z", "response": "", "done": true, "done_reason": "load"}
```

`/api/chat` answers `"message": {"role": "assistant", "content": ""}` in place of `response`.

- With `keep_alive` zero (`0`, `"0"`, `"0s"`), such a request unloads the model. The unload waits for the running requests of the model, for at most `max_seconds_waiting_worker_response` seconds. If the model still loads, the unload also waits for the end of the load. For all other values, see "How long a model stays loaded (`keep_alive`)".
- A `prompt` on `/api/generate` that is not a text or `null` answers **HTTP 400** `prompt must be a string`, before the model loads or unloads.
- An RKNN model answers **HTTP 400** `"<model>" does not support generate` (or `chat`), with or without text, and is not loaded. With `keep_alive` `0` and no text, the request still unloads it. `/load_model` still loads it.
- `/v1/completions` without `prompt` loads the model too. The answer has an empty `text` and the `finish_reason` `load`. With `"stream": true` it is one chunk and then `[DONE]`, with a usage chunk between them only on request. This route has no `keep_alive` field, so it never unloads a model. OpenAI generates a text for `""` and `null`, but rkllama follows Ollama.
- `/v1/chat/completions` without `messages` answers **HTTP 400** for an `.rkllm` model, as in Ollama. For a `.gguf` model, llama-server decides. See "Errors on /v1".

### How long a model stays loaded (`keep_alive`)

`/api/generate`, `/api/chat`, `/api/embed`, `/api/embeddings` and `/v1/chat/completions` read `keep_alive`, for `.rkllm` and `.gguf` models, as in Ollama (`api/types.go`, `Duration`, and `server/sched.go`). `/v1/completions` and `/v1/embeddings` do not have this field, as in Ollama, and ignore it.

- The value is a number of seconds or a duration string of Go, such as `"5m"` or `"1h30m"`. Any other value, also `true`, `false` and `"300"`, answers **HTTP 400** `invalid keep_alive value: <v> (...)` before the model loads or unloads.
- The time starts when the last running request of the model ends. The model unloads at the end of the time.
- `0` unloads the model directly after the answer, or after the last answer if other requests of the model run.
- A negative value, for example `-1`, has no end, and neither has a number of seconds above about 292 years. `expires_at` in `/api/ps` then shows a date about 292 years ahead, as in Ollama.
- The value stays until the model is unloaded. A later request without `keep_alive`, or with `null`, keeps it, and a later request with `keep_alive` replaces it.
- If a new model needs the NPU domain or the memory, rkllama unloads the idle model with the shortest `keep_alive` first, as in Ollama, also one without an end. If the times are equal, it unloads the least recently used model first.
- Unlike in Ollama, the default is not 5 minutes. It is `max_minutes_loaded_in_memory` in the section `[model]` (30 minutes by default).

### Ask for JSON (`format` and `response_format`)

`/api/chat` and `/api/generate` accept `"format": "json"` or a JSON schema in `format`. Ollama forces the model to keep to `format`. The RKLLM runtime cannot do this, so for an `.rkllm` model rkllama does the following on both routes, and on `/v1/chat/completions` with `response_format`:

- It adds an instruction to the end of the last user message, also if this message ends with an image (see "Lists of parts on /v1/chat/completions"). For a schema, this is one sentence and the complete schema as compact JSON. An empty schema `{}` adds nothing. The model is not forced to keep to the instruction. The schema counts as prompt tokens, so a large schema can make the prompt longer than the context. The answer is then **HTTP 400**.
- With a stream, the client gets the text of the model without a check.
- Without a stream, rkllama searches the finished answer for JSON. It takes the first of these that is valid JSON: the whole answer, an object or a list in a closed code block, an object in the text, a list in the text. A value inside another value does not count, also if the outer value is not valid. The exception is a closed code block inside a string of the JSON: rkllama takes the JSON of this block if the whole answer is not valid JSON. rkllama takes no list from the text if the answer also has a value with `{` that is not valid JSON, or a bracket that never closes.
- The search cannot know which JSON is the answer. An empty `{}` in the text before the real object is the first object, so the client gets `{}`. In an answer without an object, the `[1]` of a footnote is a list too. A bracket that never closes, for example in `[0, 1)`, and a single `"` inside brackets hide the JSON after them, so the client gets the whole answer.
- If the JSON fits `format`, the client gets only this JSON. The text around it is removed. The JSON itself does not change.
- If there is no JSON, or if it does not fit, the client gets the text of the model without a change, also with HTTP 200. So check the answer in the client.
- Of a schema with `"type": "object"`, rkllama checks that the JSON is an object, that each `required` field is there, and the `type` of each field at the first level if it is one name other than `null`. It does not check other keywords, for example `enum` or `additionalProperties`. For `"json"` and for any other schema, each JSON value fits, also a list or a number. In Ollama, an answer to `"json"` is always an object (`docs/api.md`, "Request (JSON mode)").
- If the answer has tool calls, or if it continues a last message from the assistant (see "Prompt of Qwen3.5 (renderer)"), rkllama does not search it for JSON.

The log has a line at INFO if rkllama removed text around the JSON, and if the answer does not fit `format`. The lines do not contain text of the answer.

For an `.rkllm` model, rkllama checks `format` on the three routes before the model loads:

- `null` and `""` set no format. Any other value that is not `"json"` or an object, for example `"JSON"`, `5` or `[]`, answers **HTTP 500** `invalid format: "<value>"; expected "json" or a valid JSON Schema object`, as in Ollama (`llm/llama_server.go`, `llamaServerChatResponseFormat`).
- A JSON schema with a wrong structure answers **HTTP 400**, for example `JSON schema error at #/properties/a/type: Input should be 'object', 'array', 'string', 'integer', 'number', 'boolean', 'null', '' or None`. The path shows the place in the schema. If there are more errors, the message names one of them.
- A request that only loads or unloads the model does not read `format`.

Ollama converts a schema to a grammar, a set of rules that forces the output of the model. It refuses a schema that it cannot convert with HTTP 400. rkllama has no grammar. It checks only the structure of the schema, and refuses these values:

- A `type` that is not `object`, `array`, `string`, `integer`, `number`, `boolean`, `null`, `""`, the JSON value `null` or a list of them. The list must not be empty.
- A `properties`, `$defs` or `definitions` that is not an object.
- An `enum`, `anyOf`, `oneOf` or `allOf` that is not a list or is empty.
- In `properties`, `items`, `prefixItems`, `anyOf`, `oneOf`, `allOf`, `additionalProperties`, `$defs` and `definitions`: a schema that is not an object or `true`. `true` allows each value. `additionalProperties` can also be `false`, and `items` and `prefixItems` can also be a list of schemas.
- A `minItems`, `maxItems`, `minLength` or `maxLength` that is not a whole number, or is below 0. `5.0` is a whole number too.
- A `minimum` or `maximum` that is not a number, and a `pattern` or `format` that is not a text.
- A `$ref` that is not a text with `#/` at the start.
- A schema with more than about 250 levels. The text is then `Recursion error - cyclic reference detected`, also without a cycle.

All other keywords can have any value. A `required` that is not a list has no effect, and of a list only the texts count.

Known differences from Ollama v0.40.26:

- The text of the 400 is that of rkllama. Ollama answers with the text of llama.cpp.
- rkllama accepts these schemas, and Ollama refuses them:
  - a `$ref` that points to nothing or only to itself, or that has an escaped name such as `a~1b` or `a%20b`, which llama.cpp does not decode, and a wrong schema behind a `$ref` that is not in `$defs` or `definitions`
  - a model that contains itself through an `allOf` with a `$ref`. pydantic v1 writes this for a field with a description
  - a very large length, for example a `minLength` of 2001 or a `maxLength` of 2147483648
  - on `/api/chat`, an `integer` with a `maximum` of 9223372036854775807 and either no `minimum` or a `minimum` of -9223372036854775808. pydantic writes this for a field with these limits
  - a property name with `]`, with a backslash at the end or with more than 128 characters, beside an `additionalProperties` that is `true` or a schema
  - more than 128 levels
  - an `exclusiveMinimum` that is not a number, for an `integer` without a `minimum`. The same applies to `exclusiveMaximum` and `maximum`
  - a `pattern` between `^` and `$` that is not a valid regular expression, for example `^[a$`
- rkllama refuses a wrong value also in a keyword that Ollama does not read because of another keyword. For example, Ollama accepts a wrong `type` beside `const`, and a wrong `properties` beside `"type": "string"`. Ollama also accepts a wrong schema in `$defs` that no `$ref` uses, a `$defs` that is not an object, and a list inside the list of `type`.
- rkllama accepts a length such as `5.0` for each model. Ollama accepts it only for a model that uses the chat template of llama-server.

For a `.gguf` model, `"format": "json"` works on both routes, but rkllama ignores a JSON schema. See "Generate and embed with .gguf models".

`/v1/chat/completions` has the field `response_format` for this. For an `.rkllm` model, rkllama changes it to `format`, as Ollama does (`openai/openai.go`, `FromChatRequest`):

- `{"type": "json_object"}` is the same as `"format": "json"`.
- `{"type": "json_schema", "json_schema": {"schema": {...}}}` is the same as this schema in `format`. The model is not forced to keep to the schema, also with `"strict": true`. rkllama does not read `strict` and `name`.
- Any other `type`, for example `text`, a missing `type`, `null`, and a `json_schema` without a `schema` ask for no format. The letter case of `type` and spaces around it do not matter.
- A `response_format` or a `json_schema` that is not an object or `null`, and a `type` that is not a text or `null`, answer **HTTP 400** before the model loads. See "Errors on /v1".
- For `schema`, the rules above for the value of `format` apply, with the same two statuses.
- `format` has no effect on this route. `/v1/completions` reads neither `format` nor `response_format`.

For a `.gguf` model, rkllama sends `response_format` to llama-server without a change.

### Send a prompt without the chat template (`raw`)

With `"raw": true`, `/api/generate` gives the prompt to an `.rkllm` model as it is, as in Ollama (`docs/api.md`, "Request (Raw Mode)"). Use it for a prompt that already has the format of the model.

```bash
curl -X POST http://localhost:8080/api/generate -d '{
  "model": "tinyllama",
  "prompt": "<|user|>\nWhy is the sky blue?</s>\n<|assistant|>\n",
  "raw": true
}'
```

- The prompt gets no chat template, no default system prompt of the Modelfile and no instruction for `format`.
- A wrong `format` answers an error with and without a stream. A right one has an effect only without a stream: rkllama searches the finished answer for JSON. See "Ask for JSON".
- If the tokenizer of the model has a BOS token (the token that starts a text) and adds it by default, rkllama puts it in front. A prompt that already starts with it gets no second one. rkllama does not add it to a prompt with `images`.
- A request with `images` must have one `<image>` in the prompt for each image, because rkllama does not add it. Any other number answers **HTTP 400**, see "Images, audio and video in a request". `[img]` in the prompt is a normal text, and the order of the images does not change.
- For an `.rkllm` model, `raw` with a non-empty `system`, `template` or `context` answers **HTTP 400** `raw mode does not support template, system, or context`, before the model loads.
- For an `.rkllm` model, a `raw` that is not a boolean or `null` answers **HTTP 400** `raw must be a boolean`.
- `think` does not change the prompt. It sets whether rkllama splits the thinking from the answer, with the same default and the same errors as without `raw`. See "Thinking".
- The answer has no `context` field.
- Only `/api/generate` reads `raw`. `/v1/completions` uses the chat template for an `.rkllm` model, as in Ollama. For `.gguf` models, rkllama ignores `raw` on `/api/generate`.

### Text after the answer (`suffix`)

`suffix` asks for a text that fits between `prompt` and `suffix`. Editors use it for code completion. No `.rkllm` model supports it in rkllama, because the chat template has no place for a suffix.

- `/api/generate` and `/v1/completions` answer **HTTP 400** `<model> does not support insert` for a `suffix` that is not empty, as Ollama does for a model without the capability `insert` (`server/images.go`, `CheckCapabilities`). The model is not loaded, also if the request has no `prompt`. `<model>` is the folder name of the model. Ollama writes the full name there, for example `registry.ollama.ai/library/<name>:latest`.
- A `suffix` that is not a text or `null` answers **HTTP 400** `suffix must be a string`.
- `""`, `null` and a missing `suffix` have no effect.
- A request that only unloads the model still works with a `suffix`.
- If the model was trained to fill in text, write its special tokens for this into the `prompt` and send `"raw": true` to `/api/generate`, without `suffix`. See "Send a prompt without the chat template".

For `.gguf` models, see "Generate and embed with .gguf models".

### Fields without an effect (`logprobs`, `top_logprobs`, `truncate`, `shift`)

For an `.rkllm` model, these fields of Ollama have no effect on `/api/chat` and `/api/generate`, and a wrong value gives no error:

- `logprobs` and `top_logprobs`: rkllama has no probabilities of the tokens. The two fields have no effect on `/v1/chat/completions` and `/v1/completions` either.
- `truncate`: rkllama never cuts a chat or a prompt. If it is longer than the context, the answer is **HTTP 400**, as with `"truncate": false` in Ollama. This also holds for a request with images, see "Images, audio and video in a request". The embed routes read `truncate`, see "Embedding input longer than the context".
- `shift`: an answer ends when the context is full, as with `"shift": false` in Ollama. See "End reason of an answer".

### Pull a model (`/api/pull`)

rkllama downloads one model file from Hugging Face. `model` (or the legacy `name`, if `model` is missing, `null` or empty) is a path, not a name of the Ollama registry: `<owner>/<repo>/[<folder>/]<file>[/<custom name>]`. The file can be in a folder of the repository, or in several. The first part after the repository that ends with `.rkllm`, `.gguf` or `.rknn` (lower case only) is the file, and the text after it is the custom name. The custom name is the local model name. It can start with `library/`, but not with another namespace (`model_naming.md`, "Optional namespace"). Without it, the file name is the model name. `model_name` in the body, an extension of rkllama, replaces both.

- A path without a file with one of these endings answers **HTTP 400** before the download, and no file changes. Copy other files, for example a `config.ini`, into the model directory by hand.
- The model directory gets the file without the folder. So a pull cannot install a model that needs folders, for example Stable Diffusion.
- A pull does not work for a file in a folder whose name ends with one of these endings, because rkllama takes this folder as the file.
- If the server has a Hugging Face token (for example `HF_TOKEN` in its environment), a pull uses it for the file information, for the download and for the tokenizer. So each client that can reach the server can pull each file that this token can open, also from a gated or private repository. Without a token, such a repository answers **HTTP 404**. With `HF_HUB_DISABLE_IMPLICIT_TOKEN=1` in the environment of the server, a pull sends no token.

```bash
curl -X POST http://localhost:8080/api/pull -d '{"model": "<owner>/<repo>/<file>.rkllm/<custom name>"}'
```

The answer has the shape of Ollama (`docs/api.md`, "Pull a Model"): one JSON object on each line, with a progress line for each whole percent. `<file>` is the path in the repository, with the folder. Ollama has the first 12 digits of the digest there.

```json
{"status": "pulling manifest"}
{"status": "pulling <file>", "digest": "sha256:<64 hex digits>", "total": 2142590208, "completed": 21425903}
{"status": "verifying sha256 digest"}
{"status": "tokenizer repository: <repository>"}
{"status": "success"}
```

`digest` is the SHA-256 that Hugging Face publishes for a file in Git LFS, the usual place of a model file. After the download, rkllama computes the SHA-256 of the complete file, as Ollama does. For a file of several gigabytes, no line comes during this time. Only on `/api/pull`, a pull that waits for another one gets the line `verifying sha256 digest` again each second (see "Two pulls of the same file" below). If the SHA-256 is different, the pull ends with the error `digest mismatch, file must be downloaded again: ...`, an existing model is unchanged, and rkllama removes the downloaded file. For a file without a published SHA-256, the lines have no `digest`, the line `verifying sha256 digest` is missing, and rkllama compares only the size. `/pull` makes the same check, but has no line about it.

Only a pull of an `.rkllm` file has a line about the tokenizer (see "The tokenizer of a pulled model" below).

- With `"stream": false`, the answer is one object, `{"status": "success"}`, after the download. The lines about the tokenizer are then only in the server log.
- An error before the download starts answers `{"error": "..."}` with a status. **HTTP 400**: a wrong body, a name of the Ollama registry, an invalid path or an invalid local name. **HTTP 404**: the repository or the file does not exist at Hugging Face, or is not accessible. **HTTP 500**: any other error.
- An error during the download or the check of the SHA-256 is a last line `{"error": "..."}`. With `"stream": false` it is an **HTTP 500**.
- After an error or a disconnect of the client during the download of the model file, an existing model with the same name is unchanged. If the client disconnects after this download and the SHA-256 is right (or not published), the new model still replaces the old one. A stream of `/api/pull` that waits for another pull is different: if its client disconnects before the end of the check, it ends without the new model. A pull that replaces the model can then end without the tokenizer, and the first request downloads it.
- A new pull continues a stopped pull, as in Ollama (see "A pull that stopped" below).
- With `"stream": false`, a disconnect also stops the pull during the download of the model file (**HTTP 499**).
- A successful pull replaces a file with the same name. Other files of the model directory stay. The rest depends on the kind of file:
  - `.rkllm`: the pull writes a new Modelfile with the defaults of the configuration. If the old Modelfile names another file in `FROM=`, the file is a new model. The pull then renames the `tokenizer/` directory to `tokenizer.old-1`, or to the next free number, because the tokenizer belongs to the old model. The server log names the backup. rkllama does not use a backup and does not delete it. If the file has the same name, or if there is no old Modelfile or no `FROM=` in it, `tokenizer/` stays. So a file with the same name from another repository keeps the old tokenizer.
  - `.rknn` (vision encoder): an existing Modelfile stays as it is. Without a Modelfile, the pull writes one.
  - `.gguf`: the pull writes a new Modelfile with the defaults of the configuration.
- A model directory with two `.gguf` files loads only one of them, so delete the old model first if the new file has another name. If the pull puts an `.rkllm` file into the directory of a `.gguf` model, the `.rkllm` file wins. If the model is loaded, the next request waits for its running requests, unloads it and loads the `.rkllm` file.

**A pull that stopped.** The unfinished file is `<sha256>.part`, directly in the models directory. `<sha256>` is the SHA-256 that Hugging Face publishes. The file stays after a disconnect of the client, a network error, a full disk or a stop of the server.

- The next pull of the same file asks only for the missing bytes, also with another custom name. Its first progress line has the bytes that are already there. If the first answer of Hugging Face does not have exactly the missing bytes, or if the unfinished file is too long, the download starts from the beginning. The check of the SHA-256 covers the complete file. If it fails, rkllama removes the file, and the next pull starts from the beginning.
- The unfinished file needs disk space until a pull completes it or until the server removes it. If the model directory is a link to another disk, the disk of the models directory needs the space for the complete file too. At the end, rkllama copies the file to the other disk and then removes it from the models directory. As in Ollama, the server removes unfinished files at its start, if they did not change for one hour. After a restart within one hour, the file stays until a later start. The log names each removed file.
- **A full disk stays full**, because the unfinished file stays. Free other space and pull again, or delete `<sha256>.part` in the models directory by hand while no pull runs.
- After the download starts, rkllama tries again after a network error or a wrong answer of Hugging Face. It waits 1, 2, 4, 8 and 16 seconds between the tries, and the pull fails after 6 failed tries in a row. If Hugging Face sends the complete file to a later try, the download starts from the beginning, and `completed` goes back. During a wait, a progress line with the current size comes each second. This line also shows rkllama that a client left. While the file has no byte, no line comes, so rkllama notices this only after new bytes arrive. Ollama uses several connections and counts the tries for each part of the file. rkllama uses one connection, so new bytes start the count again. An error before the download starts and a full disk are not tried again.
- A file without a published SHA-256 always starts from the beginning, and its unfinished file does not stay. After a stop of the server, the cleanup at a later start removes it.

**Two pulls of the same file.** Pulls of a file with the same SHA-256 at the same time share one download, as in Ollama. The local names can be different.

- One of the pulls receives the file, and the others wait for it. Each client gets progress lines and its own `success`. A pull that waits gets a line with the newest state each second, also if nothing changed. So the same line can come more than once. This line also shows rkllama that a client left. The first line comes with the first good answer of Hugging Face. Before the first byte of the file, no line is repeated, and `/pull` has no line during the check of the SHA-256. During these times, rkllama does not notice that a client left. With `"stream": false`, it also does not notice it during the check.
- If one client leaves, the download goes on for the others. If the client of the pull that receives the file leaves, another pull asks Hugging Face for the missing bytes. If the last client leaves, the download stops, and the unfinished file stays.
- An error of the download ends each of these pulls. A pull that comes later starts a new download, and it uses the unfinished file if there is one.
- If the pulls name different repositories with the same file, each pull asks its own repository for the size and the SHA-256. The file itself comes only from the repository of the pull that receives it. An error of this download also ends the pulls from the other repositories. If a request failed or the download is incomplete, the error text names the repository that was asked for the file. Other errors, for example `digest mismatch`, name no repository. A new pull can then get the file from its own repository.
- If the client of the pull that receives the file stays connected but does not read, the others can wait until it reads or leaves. In Ollama, the download does not depend on one client.
- With different local names, the model directories have hard links to one file, so the file needs its disk space only once. If a hard link is not possible, for example on another disk, each model directory gets a copy. A delete of one model does not change the other one.
- A file without a published SHA-256 is not shared. Each pull downloads it alone.
- Only pulls at the same time share a download. A later pull of a file that another model already has downloads it again. Ollama does not download it again.

**The tokenizer of a pulled model.** Ollama models bring their own tokenizer, but most `.rkllm` repositories have no tokenizer files. So a pull of an `.rkllm` file also selects a repository for the tokenizer. It writes the name as `HUGGINGFACE_PATH` into the new Modelfile, and a status line and the server log name it. If the model has a `tokenizer/` directory that stays, it does not need this repository. The status line and the server log then only say that `tokenizer/` stays. A pull of a `.gguf` or `.rknn` file does not do this.

1. If the pulled repository has a `tokenizer.json`, `tokenizer_config.json`, `tokenizer.model` or `vocab.json` outside of a folder, rkllama uses this repository.
2. If not, rkllama uses the `base_model` of its model card. If the card is wrong, the model gets a wrong tokenizer. Then set `HUGGINGFACE_PATH` to the right repository and delete `tokenizer/`.
3. If the card does not name exactly one base model, a status line and the server log say that you must set `HUGGINGFACE_PATH`. The Modelfile then names the pulled repository, and the pull downloads no tokenizer.

If rkllama cannot get the file list or the model card, the pull goes on with the pulled repository, and the server log names the failure.

The pull then saves the tokenizer in the `tokenizer/` directory of the model, and runs no code from the repository. So `/api/show` lists `tools` and `thinking` at once, and the first request needs no internet access. If `tokenizer/` stays, the pull downloads no tokenizer. If the tokenizer cannot be downloaded or saved, for example because its repository needs a login, the pull still ends with `success`. A status line and the server log then name the repository, and the first request tries again.

### List Models

```bash
curl http://localhost:8080/api/tags
```

## Tool/Function Calling Support

✅ **Fully Compatible** - RKLLama implements complete tool calling functionality matching Ollama's API specification.

### Features
- **Form of a call from the chat template**: JSON after a `<tool_call>` tag, XML in this tag, or a JSON object at the start of the answer
- **Streaming Support**: Tool calls work in both streaming and non-streaming modes  
- **Format Normalization**: Automatically handles different parameter formats (`parameters` vs `arguments`)

### Tool Call Example

```bash
curl -X POST http://localhost:8080/api/chat \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen2.5:3b",
    "stream": false,
    "messages": [
      {"role": "user", "content": "Get the weather in Tokyo"}
    ],
    "tools": [
      {
        "type": "function",
        "function": {
          "name": "get_weather",
          "description": "Get current weather for a location",
          "parameters": {
            "type": "object",
            "properties": {
              "location": {
                "type": "string",
                "description": "City name"
              }
            },
            "required": ["location"]
          }
        }
      }
    ]
  }'
```

### Response Format

Tool calls return the standard Ollama format:

```json
{
  "model": "qwen2.5:3b",
  "message": {
    "role": "assistant",
    "content": "",
    "tool_calls": [
      {
        "id": "call_3f9a2c71",
        "function": {
          "index": 0,
          "name": "get_weather",
          "arguments": {
            "location": "Tokyo"
          }
        }
      }
    ]
  },
  "done_reason": "stop",
  "done": true
}
```

### Model Compatibility for Tools

| Model Type | Tool Format | Support Level |
|------------|-------------|---------------|
| **Qwen 2.5+** | `<tool_call></tool_call>` | ✅ Native (Recommended) |
| **Granite 4.2** | `<tool_call>` with `<function=...>` XML | ✅ Native |
| **Llama 3.2+** | JSON object without a tag | ⚠️ No text before the call. A second call can be text |
| **Other Models** | JSON object without a tag | ⚠️ As Llama 3.2. Calls in tags that rkllama does not know stay text (see "Answer parsers") |

**Recommendation**: Use Qwen models for best tool calling performance.

For complete tool calling documentation, see the [Tool Calling Guide](./tools.md).

## Platform Auto-detection

RKLLAMA automatically detects whether you're using an RK3588 or RK3576 platform. If detection fails, you'll be prompted to select your CPU model:

```
CPU model not detected automatically.
Please select your CPU model:
1) rk3588
2) rk3576
Enter selection (1-2):
```

## Important Differences from Ollama

1. **Model Format**: RKLLAMA uses `.rkllm` files optimized for Rockchip NPUs, not Ollama's format
2. **Modelfile Requirements**: RKLLAMA Modelfiles require a `HUGGINGFACE_PATH` parameter. They have `KEY=value` lines, not Ollama's instructions. Also accepted: `export KEY=value`, spaces around the `=`, a value in `"` or `'` (it can span lines, with `\"` and `\\` as escapes), and a comment on its own line or after a value (`KEY=value # comment`). There is no `${VAR}`, and the last line of a key wins. rkllama skips a line that does not parse, for example a line without a `=` or with a quote that is not closed. `/api/create` (also if it answers 400) and each load of an `.rkllm` model write one warning to the server log with the model name and the numbers of these lines. `TEMPLATE` and `LICENSE` are read only as `KEY="value"` without an escape: the first match counts, also in a comment. `FROM` names an `.rkllm` file in the model folder or a subfolder of it. A model whose `FROM` is an absolute path or has a `..` part does not load, and `/api/create` answers **HTTP 400** for it. To use one file for two models, put a symbolic link into the model folder
3. **NPU Acceleration**: RKLLAMA runs on NPU hardware rather than CPU/GPU
4. **External Tokenizers**: RKLLAMA uses HuggingFace tokenizers, fetched once from the repository in `HUGGINGFACE_PATH`, by the pull or by the first request, and saved in the model's `tokenizer/` directory together with `config.json`, or read from that directory when it already exists. rkllama never runs Python code of a tokenizer (see "Tokenizers with their own code")
5. **`/api/create` fields**: only `model` (or the legacy `name`, if `model` is missing, `null` or empty) and `modelfile` are read; the Modelfile needs `FROM=` (the `.rkllm` file name) and `HUGGINGFACE_PATH=`. Ollama's `from` (an existing model to create from), `files`, `template`, `system`, `parameters`, `messages`, `license`, `quantize`, `renderer`, `parser`, `draft_files`, `draft_quantize`, `requires` and `capabilities` are not implemented. In place of `parser` and `renderer`, the Modelfile can have the lines `PARSER=<name>` (see "Answer parsers") and `RENDERER=<name>` (see "Prompt of Qwen3.5 (renderer)"). When `modelfile` is missing, null, not a string, empty or only whitespace, a request with one of them (not `null`) answers **HTTP 400** `{"error": "Unsupported field: <name>"}`, naming the first present one in that order, and writes nothing. With a `modelfile` they are ignored, as are other fields such as `stream`
6. **Tool calls** (`.rkllm` models without an answer parser): rkllama uses the rules of Ollama, with the differences in "Tool calls of a model without a parser"
7. **Web origins**: as in Ollama, a request of a web page with an origin that is not permitted gets **HTTP 403** on each route. The 403 of Ollama has an empty body, and rkllama sends an error object. The key `origins` in `[server]` takes the place of `OLLAMA_ORIGINS` (`configuration.md`, "Web Pages that Use the API")

## Tokenizers with their own code

This section is about `.rkllm` models. Some Hugging Face repositories have their own Python code for the tokenizer (`AutoTokenizer` in `auto_map` of `tokenizer_config.json`, or of `config.json` if `tokenizer_config.json` names no class). rkllama never runs this code, neither from the repository nor from the `tokenizer/` directory of the model. No setting, Modelfile line or request option changes this.

- With a `tokenizer.json`, rkllama loads this file as data. The chat template is the one of the model. rkllama ignores `add_bos_token` and `add_eos_token` of `tokenizer_config.json` then: only `tokenizer.json` decides if a raw prompt gets a BOS token. Special tokens such as `bos_token` must be in the tokenizer files, because rkllama does not know the defaults of the class of the tokenizer.
- Without a `tokenizer.json`, chat and generate requests answer **HTTP 500**. The message is `The tokenizer of model '<name>' needs its own Python code, which rkllama does not run. Its tokenizer.json is missing or could not be downloaded. Put one into the tokenizer/ folder of the model, together with the other tokenizer files.` An embed request still works, but without the length check of "Embedding input longer than the context".
- If only the model has its own code (`AutoConfig` in `auto_map` of `config.json`) and `tokenizer_config.json` names no class, chat and generate requests can answer HTTP 500 with the message `Failed to load the tokenizer of model '<name>'. ...` (see "Errors on /v1").

In the first two cases, the server log has a warning with the repository or the directory.

If the download failed, send the request again. If `tokenizer.json` is missing, use one of these solutions:

- If the repository has a `tokenizer.json`, but the `tokenizer/` directory of the model has none, delete the directory. rkllama then loads the tokenizer from the repository again.
- Create the `tokenizer/` directory in the model directory, if it does not exist. Copy the tokenizer files of the repository into it, with `tokenizer_config.json`, `config.json` and the chat template, and add a `tokenizer.json` that fits the model.
- Set `HUGGINGFACE_PATH` in the Modelfile to another repository that has a `tokenizer.json` with the same tokens and a fitting chat template. If the model has a `tokenizer/` directory, delete it.

## Model file described by the model endpoints

`/api/tags`, `/api/ps` and `/api/show` describe the file that rkllama loads: for an `.rkllm` model the `FROM=` file of the Modelfile, for a `.gguf` model the first `.gguf` file by name, in the model folder before its subfolders. A file with `mmproj` in its name does not count, and neither do the projector and the draft model that `config.ini` names (see "GGUF models on NPU" in the README). `details.format` is `"rkllm"` or `"gguf"`, and `"rknn"` for an RKNN model in `/api/ps`. If `FROM=` names no `.rkllm` file in the model folder or a subfolder of it, they describe the first `.rkllm` file by name. In `/api/ps`, `size` is the size of all model files in the folder. In `/api/tags` and `/api/show`, `modified_at` is the modification time of the described file, as an RFC 3339 time with the UTC offset of the server.

`/v1/models` lists the models of `/api/tags` and also the RKNN models. `created` is the modification time of the described file. For an RKNN model, it is the time of the first `.rknn` file, `unet` folder or file such as `piper.json` in the model folder, by name.

## Answer parsers

This section is about `.rkllm` models. llama-server parses the answer of a `.gguf` model.

As in Ollama, a model can have a parser for its family. This parser separates the thinking, the content and the tool calls. A model without one uses the generic code, a port of the generic code of Ollama (see "Thinking" and "Tool calls of a model without a parser"). rkllama has the parser `qwen3.5`, also under the names `qwen4` and `ornith`, as in Ollama. It gives the same result as the parser of Ollama v0.40.26 (`model/parsers/qwen35.go` and `model/parsers/qwen3coder.go`), except for the differences below. The other parsers of Ollama are missing, see "Parsers that rkllama does not have".

**How rkllama selects the parser**

1. The line `PARSER=<name>` in the Modelfile. An empty value counts as no line. A name that rkllama does not have is no error, as in Ollama: the model uses the generic code, and the server log has a warning. So `PARSER=none` turns a derived parser off.
2. Without this line, rkllama derives the name from `architectures`, `model_type` and `llm_config.model_type` in `tokenizer/config.json` of the model, by the rule of Ollama (`create/metadata.go`, `parserNameForConfig`). Only the name of a parser that rkllama has counts. Ollama does this when it imports a model, rkllama does it for each request.

rkllama saves `config.json` together with a tokenizer that it downloads. An older version did not save it, and the download or the save of this file can fail while the tokenizer is saved. A model without this file has no derived parser, and rkllama does not download the file later. For such a Qwen3.5 model, add the line `PARSER=qwen3.5` to the Modelfile. When the tokenizer of a model loads, one line in the server log says which parser the model has, or that the file is missing. `/api/show` has the name in `parser`.

**What the parser `qwen3.5` does**

All texts of this documentation about the parser `qwen3.5` are also true for the names `qwen4` and `ornith`. rkllama derives `qwen4` for a Qwen4 MoE model. Only the line `PARSER=ornith` selects `ornith`.

- Thinking: with thinking on, the answer starts as thinking. It ends at `</think>`, or at a `<tool_call>` tag, because the model sometimes forgets `</think>`. So a complete call that the model only drafts in its thinking is a real call. If the thinking only names the tag, the text after the tag is lost.
- Calls: a call is found at any place in the answer. In a stream, the text before a call goes out at once, and each call is sent when it is complete. The text before, between and after the calls is the content.
- Values: the type comes from the tool schema of the request. `null` in any letter case is a JSON `null`. A parameter with `boolean` as its only type and another text than `true` or `false` is `false`. With more types, such a text gets one of the other types. A tag of the form `<a=b>` inside a value becomes `<a name="b">`.
- A closed call that cannot be parsed, also a call in JSON form, in a request with `tools`: the request ends with an error, and rkllama aborts the run. If nothing was sent, the answer is **HTTP 500** with the reason, for example `{"error": "EOF"}` for a call in JSON form. Else the stream ends with an error line and has no final chunk. A worker error (HTTP 500) and a worker timeout (HTTP 504) follow the same rule.
- The same call in a request without `tools`, so also on `/api/generate` and `/v1/completions`: the call is content, exactly as the model wrote it, with its tags and the white space around them. As in Ollama, some white space is lost: between `</think>` and the call, and next to a call that can be parsed. If the call ends the thinking, also the white space before it and after its `<tool_call>` tag. White space that comes after the call in a later piece of the answer follows the rules for other text.
- An unfinished call, a part of a tag and white space at the end of the answer are not sent, and `done_reason` does not change. The server log says that text was not sent, without the text.
- `/api/chat` without `tools`: the calls that can be parsed are not in the content. A stream sends them as `tool_calls`, an answer without a stream does not report them.
- `/api/generate` and `/v1/completions`: the calls that can be parsed are removed and not reported. A piece of the answer without text gives no chunk. A `raw` request does not use the parser.

**Differences from Ollama**

- For broken XML, the error text is that of the XML parser of Python, not of Go.
- A large whole number in a `number` parameter can lose its last digits: `9007199254740993` becomes `9007199254740992`. Ollama keeps a whole number of 64 bits. See [issue #580](https://github.com/Ftelf/rkllama/issues/580).
- A whole number outside 64 bits in a `number` parameter has the same value as in Ollama, but it can be written differently. For `12345678901234567890`, rkllama writes `12345678901234567168` and Ollama `12345678901234567000`. For `1e30`, rkllama writes all digits and Ollama `1e+30`.
- A `number` parameter with a hexadecimal number or a number with `_` stays a text. Ollama reads `0x1p4` as 16 and `1_000` as 1000.
- A large whole number inside an `array` or an `object` keeps all its digits. Ollama reads it as a float of 64 bits, so `12345678901234567890` becomes `12345678901234567000`.
- A client that closes a stream while the parser holds text, for example during a long tool call: Ollama stops the run at once. rkllama notices it at the next line that it sends, so the run can continue until then.
- If the last message of the request is from the assistant, Ollama continues this message. rkllama does this only for a model with a renderer, see "Prompt of Qwen3.5 (renderer)". For any other model it starts a new answer, so the parser also expects thinking there.

**Tool calls of a model without a parser**

rkllama finds these calls by the rules of Ollama v0.40.26 (`tools/tools.go`; `server/routes.go`, `ChatHandler`). `tools.md`, "Models without an Answer Parser", has the rules. As in Ollama, if rkllama uses the form without a tag, a later call goes out as text if its own last two braces come in two tokens. These points are different:

- Ollama reads the tag of a call from its own template (`tools/template.go`). rkllama has no such template, so it searches the chat template of the model for `<function=` and `<tool_call>`. For a model with another tag, for example `[TOOL_CALLS]` of Mistral, `<|tool_call|>` of Granite 3.3 and `functools` of Phi-4-mini, rkllama uses the form without a tag. So its calls are text, unless the answer starts with the JSON object. Calls of Hermes 3 work if the chat template that rkllama loads has the tag.
- If the chat template has `<function=`, for example that of Granite 4.2, rkllama reads the calls as the parser `qwen3-coder` of Ollama does. In Ollama, only the Modelfile selects this parser. A closed call that cannot be parsed is an error, and the text after a call is content.
- If an answer without a tag starts with a text, and the first `{` comes in the same piece, Ollama sends the text from the `{` twice. rkllama sends it once.
- If the thinking ends and a tag starts in the same piece, Ollama sends the start of the tag as text. rkllama holds it.
- If the object without a tag closes in the same piece as the white space before it, Ollama loses this white space. rkllama sends it if the object is no call.
- A large whole number in the arguments keeps all its digits. Ollama reads it as a float of 64 bits.

**Parsers that rkllama does not have**

Ollama v0.40.26 has 38 parser names (`model/parsers/parsers.go`, `ParserForName`, and `model/parsers/inkling2.go`). A model of a family in this table uses the generic code, except for `molmoweb2`. "Selected by Ollama" says if Ollama derives the name when it imports a Hugging Face model (`create/metadata.go`, `parserNameForIdentifier`). If not, a Modelfile or a published model names it.

| Parser | Selected by Ollama | Effect in rkllama | Why it is missing |
|---|---|---|---|
| `gemma4`, `gemma4-no-thinking` | Yes, but not `gemma4-no-thinking` | The thinking and the tool calls of Gemma 4 are text in the content | Not done yet |
| `qwen3-vl-instruct`, `qwen3-vl-thinking` | No | Calls work. A closed call that cannot be parsed, or that names an unknown tool, is not sent. Ollama answers with an error or sends the call. With thinking off, the thinking of a Thinking model is in the content. Ollama sends it as thinking | Not done yet |
| `qwen3` | Yes, also for Qwen3-VL and Qwen3-Coder | Qwen3 has its thinking in `thinking`. The parser of Ollama leaves it in the content | On purpose. The published `qwen3` models of Ollama have no parser and use the generic code too |
| `qwen3-thinking` | No | The thinking is in `thinking`, as in Ollama. If the model writes a call without `</think>` before it, the call stays in the thinking. Ollama sends it as a call. If the chat template always opens the thinking, as that of Qwen3-4B-Thinking-2507, the thinking is in the content when thinking is off | On purpose, as `qwen3` |
| `deepseek3` | Yes | The tool calls of DeepSeek V3 are text in the content. DeepSeek-OCR has no tool calls, so nothing changes. DeepSeek-R1-Distill has no parser in Ollama either | RKLLM does not support DeepSeek V3 |
| `deepseek-v41` | Yes | The tool calls of DeepSeek V4.1 are text in the content | RKLLM does not support DeepSeek V4.1 |
| `functiongemma`, `lfm2`, `lfm2-thinking` | No | The tool calls are text in the content. With thinking off, the thinking of `lfm2-thinking` is too | No `.rkllm` model is known |
| `qwen3-coder` | No | The same calls, because the chat template has `<function=` | No `.rkllm` model is known |
| `lfm3`, `lfm3-omni`, `lfm3-audio`, `nemotron-3-nano`, `nemotron-3.5-nano` | Yes, but not `nemotron-3.5-nano` | As `qwen3-coder`, if the chat template has `<function=`. For `lfm3` and the two `nemotron` names, a call without `</think>` before it stays in the thinking. Ollama sends it as a call | RKLLM does not support the family |
| `glm-4.7`, `glm-ocr`, `flint`, `laguna`, `poolside-v1` | Yes, but not `glm-ocr`. `poolside-v1` depends on the chat template, so rkllama does not derive it | The tool calls are text in the content. If the chat template has `<tool_call>` and the call after it is not JSON, the call is not sent, and only the server log says so. If an argument is a JSON object, rkllama can send the call with this object as all its arguments | RKLLM does not support the family |
| `glm-5.3` | Yes | The chat template has `<tool_call>`, but the call after it is not JSON. So the call is not sent, and only the server log says so. If an argument is a JSON object, rkllama sends the call with this object as all its arguments. With thinking off, the thinking is in the content. Ollama sends it as thinking | RKLLM does not support the family |
| `ripple` | Yes | Calls work, because they have the JSON form | RKLLM does not support the family |
| `cohere`, `glimmer`, `inkling2` | Yes, but not `inkling2` | The thinking and the tool calls are text in the content | RKLLM does not support the family |
| `nemochonk` (Mistral 5) | Yes | The thinking and the tool calls are text in the content | RKLLM does not support the family |
| `ministral`, `olmo3`, `cogito` | No | The tool calls are text in the content | RKLLM does not support the family |
| `olmo3-think` | No | The thinking is in the content. The parser of Ollama does not read tool calls | RKLLM does not support the family |
| `harmony` (gpt-oss) | For a GGUF model, by its template (`server/routes.go`, `shouldUseHarmony`) | The thinking and the tool calls are text in the content. For a `.gguf` model, llama-server parses the answer | RKLLM does not support the family |
| `molmoweb2` | No | The `config.json` of MolmoWeb2 names Qwen3.5, so rkllama derives the parser and the renderer `qwen3.5`, as Ollama does on import. A call that can be parsed is then not in the content. In a request with `tools`, a call that cannot be parsed is an error. With the parser `molmoweb2`, Ollama sends the text unchanged, with the browser actions of the model in it | Not done yet |
| `passthrough` | No | The generic code runs. Ollama sends the text unchanged | No model needs it |

"RKLLM does not support" refers to the list of models in the Rockchip RKLLM SDK 1.3.1.

## Prompt of Qwen3.5 (renderer)

This section is about `.rkllm` models. llama-server writes the prompt of a `.gguf` model.

As in Ollama, a model can have a renderer for its family. The renderer writes the prompt of a chat or generate request in place of the chat template of the model maker. rkllama has the renderer `qwen3.5`. It writes the same prompt as the renderer of Ollama v0.40.26 (`model/renderers/qwen35.go`), except for the differences below. All other models use their chat template. A `raw` request uses neither.

**How rkllama selects the renderer**

1. The line `RENDERER=<name>` in the Modelfile. An empty value counts as no line. `RENDERER=qwen3.5` selects the renderer. With a name that rkllama does not have, the model uses its chat template, and the server log has a warning. So `RENDERER=none` goes back to the chat template.
2. Without this line, rkllama selects it by the rule of Ollama (`create/metadata.go`, `rendererNameForConfig`), from `architectures`, `model_type` and `llm_config.model_type` in `tokenizer/config.json` of the model. Qwen3.5, Qwen3.6 and Qwen3-Next get the renderer. If this file is missing, the line `PARSER=qwen3.5` selects the renderer too.
3. These models keep their chat template: Qwen3.8, whose chat template has both words `resolved_reasoning_effort` and `preserve_thinking`, `qwen4_exp`, Qwen4, and a model with the line `PARSER=qwen4` or `PARSER=ornith`. Ollama has own renderers for them.

With the renderer, a change of `tokenizer/chat_template.jinja` has no effect on the prompt. Add `RENDERER=none` to use your own template. When the tokenizer of a model loads, one line in the server log says which renderer the model has.

**What the renderer does**

- Last message from the assistant: the model continues this message, on `/api/chat` and `/v1/chat/completions`. The answer has only the new text. It is in the content, with thinking on and off. White space at the end of the message is not in the prompt. With `format`, rkllama does not cut this answer to the JSON in it, because it can be the rest of a JSON document.
- `system` messages: each one is a turn of its own at its place, also an empty one. Exception: with `tools`, the text of a first `system` message is at the end of the turn with the tools, and an empty one leaves nothing. On `/v1/chat/completions`, each text part of a `system` or `developer` message is a turn of its own too.
- `tools`: the fields have the order of Ollama (`api/types.go`, `Tool`). Unknown fields of a tool and of `function` are left out. Unknown keys of a schema come last, sorted by name. `<`, `>` and `&` are `\u003c`, `\u003e` and `\u0026`.
- Thinking of earlier answers: `thinking`, or `reasoning` on `/v1`, is in the prompt only for the messages after the last question of the user, and only with thinking on. A thinking level has the same prompt as `true`. `reasoning_content` is not read.
- Images: a space comes between the images in front of a text and the text. There is none if the text is empty or starts with white space or U+FFFD, the character for a broken text. An image at the place of `[img]` gets no space (see "Place of an image in a chat").
- A message with an unknown role, for example `developer` on `/api/chat`, is left out.
- A tool, a tool call or a `thinking` with a wrong type answers **HTTP 400** with the name of the field, for example `tools.0.function.name: Input should be a valid string`. The rules are the types of Ollama. The model is loaded then. rkllama does not check these fields for a model without a renderer.
- A tool or a tool call with a too deep nesting, or with a number that is `NaN` or too large for 64 bits (`1e999`), answers **HTTP 400** too: `tools: the nesting is too deep` or `tools: a number is NaN or too large`, with `tool_calls` in place of `tools` for a call.

**Differences from Ollama v0.40.26**

- A number in the arguments of an earlier tool call can get another form, because Python reads it: `1.50` becomes `1.5`, `1e3` becomes `1000.0`, and `0.00001` becomes `1e-05`. Ollama keeps the form of the client. See [issue #581](https://github.com/Ftelf/rkllama/issues/581).
- The same change of the form occurs in the keys of a tool schema that rkllama does not know by name, for example `minimum`, `multipleOf` and `default`. Ollama keeps the form of the client there too. In `enum`, `items` and `$defs`, `0.00001` becomes `1e-05`, and Ollama writes `0.00001`. `-0.0` becomes `0` there, and Ollama writes `-0`. [Issue #581](https://github.com/Ftelf/rkllama/issues/581) includes both.
- If the last message is from the assistant and has no text, and thinking is on, the answer is content. The parser of Ollama puts the whole answer into the thinking, although the prompt has already closed the thinking.
- An unknown name in `RENDERER=` gives a warning and the chat template. Ollama answers with an error.
- Images: rkllama drops those of `system` messages, so a message with only images is an empty turn. Ollama writes the mark of the image there. For the differences of `[img]` and `[img-0]` in a text, see "Place of an image in a chat".
- The renderer leaves out a message with an unknown role, and the text before `</think>` in an earlier answer. If an image is there, its mark is left out too. rkllama then answers **HTTP 400**, because the RKLLM runtime needs a mark for each image. The prompt of Ollama has no mark there either.
- On `/v1/chat/completions`, `developer` counts as `system`. Ollama leaves such a message out of this prompt.
- The limit for the nesting of a tool is lower in rkllama: about 250 levels of `properties`. Ollama also writes 3000 levels.
- Ollama keeps a number such as `1e999` in an unknown key of a schema, for example `maximum`. rkllama answers 400 for it. In `enum`, `items` and `$defs`, Ollama refuses it too.
- The names of the fields of a tool and of a tool call are case-sensitive in rkllama. Ollama reads `Function` as `function`.
- `/api/show` has no field `renderer`.

## Context length reported by the model endpoints

- `/api/show`, `.rkllm` model: `model_info["<family>.context_length"]` is the context the model loads with (Modelfile `NUM_CTX`, else `default_num_ctx`), not the length the model was trained with as in Ollama.
- `/api/show`, `capabilities`: for an `.rkllm` model, `tools` and `thinking` come from the local chat template, the same one for both (see "Thinking"). A `.gguf` model never lists `thinking` or `vision`: rkllama does not read its template or its projector.
  - `tools`: the template contains `tools` or `tool_call`, as in Ollama (`server/images.go`, `chatTemplateHasToolSupport`). A model without a local template does not list it, for example if you copied the model into the models directory and no request has downloaded the tokenizer yet. A `.gguf` model lists it if its family is `qwen2`, `phi`, `llama3` or `mistral`.
  - `thinking`: the template can think (see "Thinking", "Capability"). There is no `thinking` object.
  - `vision`: the folder of an `.rkllm` model has an `.rknn` file, the vision encoder. A file in a subfolder does not count.
- `/api/show`, `.gguf` model: `model_info` has no `<family>.context_length`. llama-server sets the context (`config.ini`, else its own default) and rkllama does not know it, so it reports none rather than a wrong number. Ollama reports the trained length from the GGUF file here; a client that needs the key falls back to its own default.
- `/api/show`, `model_info`: the only keys are `general.architecture` and, for an `.rkllm` model, `<family>.context_length`. rkllama does not read the header of the model file. The family is a guess from the name of the model, also in `details`, and `llama` if the name has no known family. The other keys of Ollama are not there.
- `/api/ps` (and `/current_models`): `context_length` is the context a loaded `.rkllm` model runs with. For a loaded `.gguf` or RKNN model the context is unknown to rkllama and the field is left out, never `null` (Ollama types it as an integer and does not require it).

## Other fields of /api/show

rkllama reads the answer from the model folder. It sends no request to Hugging Face.

- `parser`: the `PARSER` value of the Modelfile as it is written, else the derived name of an `.rkllm` model (see "Answer parsers"). Without a name the field is left out, as in Ollama.
- `parameters`: one line `<name> <value>` for each number option that rkllama reads and that has a value in the Modelfile. If the Modelfile has an option twice, the last line counts. The number is as written, without quotes and without a comment. `MAX_NEW_TOKENS` has the name `num_predict` of Ollama, and a `NUM_PREDICT` line wins over it. Without such a line the field is left out, as in Ollama. For a `.gguf` model these lines have no effect, because llama-server does not get them.
- `template`: the `TEMPLATE="value"` text of the Modelfile, else the chat template of the local tokenizer of an `.rkllm` model (the same one as for `thinking`, see "Thinking"), else `{{ .Prompt }}`. rkllama only reports a `TEMPLATE` value and does not use it for a prompt.
- `license`: the `LICENSE="value"` text of the Modelfile. Without it the field is left out, as in Ollama. A `TEMPLATE` or `LICENSE` value without double quotes does not count.
- `system`: the `SYSTEM` text of the Modelfile (see "System prompt"). Without a text (no `SYSTEM` line or `SYSTEM=""`), the field is left out, as in Ollama.
- `details.parameter_size` and `details.quantization_level` come from the name of the model file, and `details.parent_model` is the `HUGGINGFACE_PATH` of the Modelfile.

## Other fields of /api/ps

- `expires_at`, `loaded_at` and `last_call` are RFC 3339 times with the UTC offset of the server. For `expires_at`, see "How long a model stays loaded (`keep_alive`)". `loaded_at`, `last_call`, `base_domain_id` and `loaded_by` are rkllama fields.
- `size_vram` always equals `size`. The NPU uses the system memory, so there is no separate value to report. For a `.gguf` model, rkllama does not know which part of the model runs on the NPU.
- `digest` is an identifier of the model and no checksum, also in `/api/tags`. It has 64 hexadecimal characters, and both routes give the same value for a model.
  - It is the SHA-256 of a text with the path, the size and the modification time of each `.rkllm`, `.rknn`, `.onnx` and `.gguf` file in the model folder and its subfolders, and with the text of the Modelfile. rkllama does not read the contents of the model files, and it does not enter a subfolder that is a symbolic link.
  - It changes when a model file is replaced, copied, touched or renamed, or when the Modelfile changes. So two equal models can have different digests. A new file with the same path, size and modification time as the old one does not change it.
  - It stays the same after a restart and when the model folder is renamed. Other files in the folder, such as `config.ini`, the tokenizer or the prompt cache, do not change it.
  - In Ollama, the digest is the SHA-256 of the manifest and depends only on the contents of the model. Do not compare a digest of rkllama with one of Ollama.
- `parameter_size` and `quantization_level` are `""` if rkllama does not know the value, also in `/api/tags` and `/api/show`. It never knows them for an RKNN model.

## Fields of the embed routes

For an rkllm model, each embed route reads one text field, as in Ollama v0.40.26 (`server/routes.go`, `EmbedHandler` and `EmbeddingsHandler`; `middleware/openai.go`, `EmbeddingsMiddleware`). It ignores the text field of the other routes. For a `.gguf` model, see "Generate and embed with .gguf models".

| Route | Reads | Answers | Without text |
|---|---|---|---|
| `/api/embed` | `input`, a text or a list of texts | `embeddings`, one vector for each text, with `model` and the counters | Missing, `null`, `""` or `[]`: loads the model and answers **HTTP 200** `{"model": "<model>", "embeddings": []}` |
| `/api/embeddings` | `prompt`, one text | only `{"embedding": [...]}`, one vector | Missing, `null` or `""`: loads the model and answers **HTTP 200** `{"embedding": []}` |
| `/v1/embeddings` | `input`, a text or a list of texts | the OpenAI list, one entry for each text | Missing, `null` or `[]`: **HTTP 400** `invalid input` before the model loads. `""` is embedded as one empty text |

On `/api/embed`, `[""]` is a list with one empty text, so the answer has one vector.

For an rkllm model, rkllama clears the KV cache (the stored state of earlier tokens) before each text. The vector of a text does not depend on earlier requests. If the clear fails, rkllama still answers and logs a warning. `prompt_eval_count` on `/api/embed` and `usage.prompt_tokens` on `/v1/embeddings` count all tokens that the runtime evaluated for all texts of the request. That includes the prompt template, if the runtime applies one.

On `/api/embed` and `/v1/embeddings`, each vector has an L2 norm of 1, with and without `dimensions`. A vector of zeros stays a vector of zeros. `/api/embeddings` answers the values of the runtime without scaling. An index that holds vectors without scaling, from an older version of rkllama or from `/api/embeddings`, must be built again if it uses the dot product or the Euclidean distance. An index that uses the cosine similarity stays valid.

If a vector contains NaN or Inf, `/api/embed` and `/v1/embeddings` answer **HTTP 400** `embedding contains NaN or Inf values`. `/api/embeddings` answers **HTTP 500** with the same message.

Two more fields change the vectors of an rkllm model:

| Route | `dimensions` | `encoding_format` |
|---|---|---|
| `/api/embed` | Applied | Ignored |
| `/api/embeddings` | Ignored | Ignored |
| `/v1/embeddings` | Applied | Applied |

- `dimensions` is the number of values in each vector. rkllama keeps the first values and scales the shorter vector to an L2 norm of 1 again. A missing field, `null`, `0` or a negative number gives the full vector.
- `dimensions` that is not an integer answers **HTTP 400** `dimensions must be an integer` before the model loads, also without text. An integer outside the signed 64-bit range answers **HTTP 400** `dimensions must fit into 64 bits`, also before the model loads. A number above the length of the vector answers **HTTP 400** `dimensions <d> exceeds embedding length <n>`. rkllama knows the length only after the first vector, so this error comes after the model loads. rkllama then does not embed the other texts.
- `encoding_format` is `"float"` or `"base64"`, in any letter case. `"float"` gives a list of numbers. A missing field, `null` and `""` do the same. `"base64"` gives one base64 string for each vector, with the values as little-endian 32-bit floats.
- Any other `encoding_format` answers **HTTP 400** before the model loads. See "Errors on /v1".

rkllama differs from Ollama in these points:

- Ollama refuses `dimensions` that a model was not trained for, if the model lists its sizes. rkllama has no such check and accepts each number up to the length of the vector. A size that the model was not trained for can give worse results.
- Ollama does not check the vector of `/api/embeddings` for NaN or Inf. rkllama answers **HTTP 500**, because these values are not valid JSON.
- For `dimensions` of the wrong type or outside 64 bits on `/api/embed` and `/v1/embeddings`, for `truncate` of the wrong type on `/api/embed`, and for `encoding_format` of the wrong type on `/v1/embeddings`, both answer **HTTP 400**, but the message is different.

## Embedding input longer than the context

For an `.rkllm` model, `/api/embed`, `/api/embeddings` and `/v1/embeddings` follow Ollama's `truncate` rule (default `true`): an input longer than the model's context is cut at its end to fit, and `"truncate": false` answers an error instead. On `/api/embeddings` and `/v1/embeddings`, the `truncate` field is an extension of rkllama. Ollama does not read it there.

- `truncate` is a boolean. A missing field and `null` mean `true`. Any other value, for example `"false"` or `0`, answers **HTTP 400** `truncate must be a boolean` before the model loads, on all three routes.
- An input is counted with the model's HuggingFace tokenizer. It fits when it has at most the context length minus 64 tokens: the RKLLM runtime adds its prompt template around the text, and those tokens count against the context too. An input that fits is sent unchanged.
- A longer input with `truncate` on is cut to its first (context length - 64) tokens. Each entry of a list `input` is cut on its own.
- If the context length is 64 tokens or less, no token of an input fits. The answer is **HTTP 400** `The model's context length of <c> tokens has no room for the input, ...`, also with `truncate` on, and nothing is embedded. Load the model with a larger `num_ctx`. An empty text is still embedded.
- With `"truncate": false`: **HTTP 400** `{"error": "The input has <n> tokens, more than the <fit> tokens that fit the model's context length of <c> tokens ..."}`, or on `/v1/embeddings` an OpenAI error object with `"type": "invalid_request_error"`, `"param": "input"`, `"code": null`. With a list `input`, one such entry fails the whole request and nothing is embedded.
- `/v1/embeddings` has no `truncate` field in the OpenAI API; rkllama applies Ollama's default there too, as for any request without the field.
- An input the runtime still rejects, or any other run without a vector: **HTTP 500** with the reason (`{"error": ...}`, or an OpenAI error object with `"type": "api_error"`). Never a vector of another input, and never a partial list.

## Token ids as input

The OpenAI API accepts token ids (a list of integers, or a list of such lists) as `input` on `/v1/embeddings` and as `prompt` on `/v1/completions`. Ollama v0.40.26 does not accept them (`server/routes.go`, `EmbedHandler`; `openai/openai.go`, `CompletionRequest`), and rkllama follows Ollama for rkllm models:

- `/v1/embeddings` and `/api/embed`: `input` is a text or a list of texts. Any other type answers **HTTP 400** `invalid input type` before the model loads. Ollama also accepts objects with `text`, `image` or `audio` in `input`. rkllama does not.
- `/api/embeddings`: `prompt` is one text. Any other type, also a list of texts, answers **HTTP 400** `prompt must be a string` before the model loads. For a request without text, see "Fields of the embed routes".
- `/v1/completions` and `/api/generate`: `prompt` is one text or `null`. Any other type answers **HTTP 400** `prompt must be a string` before the model loads. A list of texts is refused too. Send one request for each prompt. For a request without text, see "Load or unload a model".

`.gguf` models are different. rkllama sends a `/v1/embeddings` or `/v1/completions` request to llama-server without a check of these types, and llama-server decides what it accepts. Exception: rkllama checks the images, audio and video in `input` or `content` of `/v1/embeddings` (see "Images, audio and video in a request"). Only a `/v1/completions` request without `prompt` (missing, `null` or `""`) does not go to llama-server: rkllama loads the model and answers it (see "Load or unload a model"). For the `/api` routes with a `.gguf` model, see the next section.

## Generate and embed with .gguf models

rkllama sends these requests to the llama-server of the model and returns the answer in the Ollama format.

- A `.gguf` model answers one request at a time by default, on `/api` and `/v1`, as in Ollama (`envconfig/config.go`, `NumParallel`; `server/sched.go`, `load`). Other requests to the model wait. A request that gets nothing from llama-server for `max_seconds_waiting_worker_response` seconds answers **HTTP 504**. A stream that has already started keeps its status 200 and ends with an error line instead (see "Worker timeouts"). For a non-stream request, this time includes the wait and the whole generation. With one slot, llama-server also refuses a `/v1` request with `n` above 1. To change the number of parallel requests, see "EXPERIMENTAL - GGUF models on NPU" in the README.
- An `/api/generate` request with a `prompt` and an `/api/chat` request with `messages` stream by default, as in Ollama and as for an `.rkllm` model. A missing `stream` and `null` give a stream, and only `"stream": false` gives one JSON object. A request that only loads or unloads the model always gets one JSON object. A `stream` of another type answers **HTTP 400** `stream must be a boolean` before the model loads, for both model types. The `/v1` routes do not stream by default.
- `/api/generate`: the prompt becomes one user message, so llama-server applies the chat template of the model to it. `system`, `images`, `stream` and `"format": "json"` work too.
- The `options` that reach llama-server from `/api/generate` and `/api/chat` are `temperature`, `top_p`, `seed`, `frequency_penalty`, `presence_penalty`, `stop` and `num_predict`. rkllama ignores all other options, such as `top_k` and `num_ctx`. Set them in config.ini.
- `/api/generate` ignores `think`, `suffix`, `template`, `context` and `raw`. `/api/generate` and `/api/chat` ignore a JSON schema in `format`. On `/v1/completions`, rkllama sends `suffix` to llama-server, which ignores it.
- `/api/chat` with `tools`: llama-server finds the calls. Each call has the `id` of llama-server. In the next request, rkllama sends the `id` of a call, the `tool_call_id` of a tool result and its `tool_name` (as `name`) to llama-server without a change, as in Ollama. It adds no missing id and does not look for the call of a result. So send the calls back with their `id`, and send the `tool_call_id` with each result. Without them, the chat template decides: some templates do not use the ids, some show the result without its function or with the wrong one, and some, for example those of Mistral and Cohere, fail the request. An id that matches no call can have the same effects.
- `/api/chat` and `/api/generate`: `system` and the `content` of a message are texts, else the answer is **HTTP 400** `system must be a string` or `content must be a string` before the model loads. llama-server would read a list as parts, and it opens the URL in a part.
- `/api/chat`: the `images` of a message go to llama-server for each role, also for a tool result and for a message with `tool_calls`. llama-server answers with an error if the chat template of the model leaves out the content of such a message (`Failed to tokenize prompt`), or if the model has no vision projector.
- An `/api/generate` request without `prompt` and an `/api/chat` request without `messages` load or unload the model, as for an `.rkllm` model. A `prompt` that is not a text and an invalid `keep_alive` answer **HTTP 400** too. See "Load or unload a model" and "How long a model stays loaded (`keep_alive`)".
- `/api/embed` reads only `input`, a text or a list of texts. `/api/embeddings` reads only `prompt`, one text. Any other type answers **HTTP 400** before the model loads. Ollama also accepts objects with `text`, `image` or `audio` in `input`. rkllama does not.
- As in Ollama, an embed request without its text (missing, `null` or empty) loads the model and answers **HTTP 200** with an empty `embeddings` or `embedding` list.
- `/api/embed` and `/api/embeddings`: the model must run with embeddings on. See "Embeddings with a .gguf model" in the README. Without it, the answer is **HTTP 501**, and `error` is the message of llama-server (`This server does not support embeddings. ...`).
- An error of llama-server has the shape of the API that the client used. See "Errors of llama-server (.gguf models)".
- `truncate`, `dimensions`, `encoding_format` and `options` have no effect on a `/api/embed` or `/api/embeddings` request for a `.gguf` model. On `/v1/embeddings`, rkllama removes `library/` from the start of `model` and sends all other fields to llama-server unchanged, except for images and audio in `input` or `content` (see "Images, audio and video in a request"). The section "Embedding input longer than the context" applies to `.rkllm` models only.

## System prompt

The `SYSTEM` value in the Modelfile of an `.rkllm` model is the default system prompt, as in Ollama (`server/routes.go`). `/api/show` reports the same text as `system`. In a text on several lines, write each `"` as `\"`. With a plain `"` inside, rkllama can cut the text or ignore it. On one line, the backslash is necessary only if a `#` comes after the `"`, with or without spaces between them. The triple quotes of Ollama (`"""`) are not supported in an rkllama Modelfile.

- `/api/generate`, `/v1/completions`: rkllama uses a non-empty `system` of the request, else the default. An `/api/generate` request with `"raw": true` gets no system prompt. `/v1/completions` has no `system` field, so it always gets the default.
- `/api/chat`, `/v1/chat/completions`: a `system` message at the start of `messages` replaces the default, also when its content is empty.
- `/api/chat` also reads a `system` field next to `messages`. This is an extension of rkllama. A non-empty value replaces the default, and any `system` message replaces the field, also an empty one. The default does not come back then.
- More than one `system` message: rkllama joins the texts in their order, with a blank line between them, and puts the result in front of the conversation. Empty ones do not count. If the first message is not a `system` message and the `system` field is empty, the default comes first in this text. Ollama keeps each message at its place, but some chat templates refuse a `system` message that is not the first one. A model with a renderer keeps each message at its place too, and the default comes first as a message of its own, see "Prompt of Qwen3.5 (renderer)".
- Only empty `system` messages and no other message: the chat template gets one empty `system` message, or one empty user message if it refuses the `system` role. With another message, a `system` message without a text is left out. A model with a renderer keeps it, see "Prompt of Qwen3.5 (renderer)".
- A chat template that refuses the `system` role, for example the one of Gemma 2: rkllama puts the system prompt in front of the text of the next message, normally the first user message, with a line break between them. The marks of the images come after the system prompt. It also holds for the default system prompt. This is the rule of llama-server. In Ollama, llama-server applies the chat template only for a model without a renderer, a parser and the harmony format, and only if Ollama does not use the Go template of the model (`server/routes.go`, `usesOllamaRenderedChat` and `shouldUseGoTemplate`). One difference: without another message, the system prompt becomes the user message, but llama-server drops it. For each request with a system prompt, and for a chat with only empty `system` messages, rkllama finds such a template with a test render of one `system` and one `user` message, so the text of the refusal does not matter. A template that leaves out the `system` message without an error is not found in this way.
- After any other refusal of the chat template, rkllama joins neighbour messages of one role and asks the template once more (see "Neighbour messages of one role"). If this does not help, the answer is **HTTP 500** with the text of the template, as in Ollama. See "Errors on /v1".
- `SYSTEM=""` (what a pull writes) or no `SYSTEM` line: there is no default.
- `.gguf` models: rkllama adds no default and does not join `system` messages.

## Number options of a request

For an `.rkllm` model, rkllama checks the numbers in `options` before the model loads, as Ollama does (`api/types.go`, `Options.FromMap`; `server/routes.go`, `scheduleError`):

- Integers: `num_ctx`, `num_predict`, `top_k`, and the rkllama options `max_new_tokens` and `mirostat`. A number such as `40.0` or `40.7` is cut to `40`.
- Numbers of the type `float32`: `temperature`, `top_p`, `repeat_penalty`, `frequency_penalty`, `presence_penalty`, and the rkllama options `mirostat_tau` and `mirostat_eta`.
- A wrong type answers **HTTP 500** on `/api`, for example `{"error": "option \"num_ctx\" must be of type integer"}`. A number in quotes, such as `"4096"`, is a wrong type too. Ollama ignores the four rkllama options, so the check of them is a rule of rkllama.
- `null` counts as not sent. An unknown option is ignored.
- `seed` (`options.seed` on `/api`, `seed` on `/v1`) has no effect, because RKLLM 1.3.1 has no seed (`rkllm.h`, `RKLLMSamplingParam`). Ollama repeats an answer with the same `seed` (`docs/api.md`, "Request (Reproducible outputs)"). With `temperature` 0, three runs of one prompt gave the same answer on RK3588.
- A number that is too large, such as `1e999`, answers **HTTP 400** `option "<name>" must be a finite number`. An `options` field that is not an object or `null` answers **HTTP 400** `options must be an object`.
- On `/v1/chat/completions` and `/v1/completions`, the fields `temperature`, `top_p`, `top_k`, `frequency_penalty`, `presence_penalty` and `max_tokens` follow the same rules, but a wrong type answers **HTTP 400**. `max_tokens` must be an integer of 64 bits, so `12.0` and a larger integer are a wrong type. `/v1/chat/completions` also reads `max_completion_tokens`. If both limits have a value, `max_completion_tokens` counts, also if it is 0 or less. Ollama reads it only if it is above 0. See [issue #579](https://github.com/Ftelf/rkllama/issues/579). `/v1/embeddings` also reads `options`, as an extension of rkllama, and a wrong type there answers **HTTP 400** too.
- Unlike Ollama, a request with a wrong number and a missing model gets the error of the number, not a 404.

The values of a Modelfile are always text, so quotes are allowed there. The next section has the rule for wrong values. For the options of a `.gguf` model, see "Generate and embed with .gguf models".

## Wrong values in a Modelfile

For an `.rkllm` model, a chat, generate or embed request reads the number lines of the Modelfile before the model loads. These are the names of the number options above, in capital letters, for example `NUM_CTX` and `TEMPERATURE`. A chat or generate request also reads `ENABLE_THINKING`.

- A value that is not a number, or an `ENABLE_THINKING` that is not `true`, `yes`, `on`, `1`, `false`, `no`, `off` or `0` (or `t`, `y`, `f`, `n`, in any letter case), answers **HTTP 500** on `/api` and `/v1`. The message names the model, the line and the value, for example `Modelfile of model 'm': NUM_CTX must be a number, not "big"`. The server log has the same text.
- A request with its own value for the option, or its own `think`, does not read the line. So it works although the line is wrong.
- A `MAX_NEW_TOKENS` line is not read if the file has a `NUM_PREDICT` line with a value. So a wrong `MAX_NEW_TOKENS` gives no error then.
- `/load_model` answers the same error for a wrong number. It does not read `ENABLE_THINKING`. `/api/show` checks only `NUM_CTX`, so only a wrong `NUM_CTX` line gives the error there.
- `/api/create` does not check these values.
- If the folder has no model file, a chat, generate or embed request gives this error first, and `/load_model` answers HTTP 404.
- A chat or generate request with an image also reads `IMAGE_WIDTH`, `IMAGE_HEIGHT` and `N_IMAGE_TOKENS`, after the model is loaded. If a line is missing, empty or not a whole number, the answer is **HTTP 500**, and the vision encoder does not start. The message names the model, the line and the value, for example `Modelfile of model 'm': IMAGE_WIDTH must be a whole number, not "wide"`, or `not null` for a missing line.

## Stop texts

An answer of an `.rkllm` model ends before the first stop text. The stop text is not in the answer, and the end reason is `stop`. The RKLLM runtime has no stop texts, so rkllama looks for them in the text of the model. It uses the rules of llama-server, which does this for Ollama (`llm/llama_server.go`; llama.cpp b13665, `tools/server/server-context.cpp`, `process_token`).

- `/api/chat` and `/api/generate`: `stop` in `options` is a list of texts, and `null` counts as not sent. Any other type answers **HTTP 500** `option "stop" must be of type array`. A list with an item that is not a text answers **HTTP 500** `option "stop" must be of an array of strings`. The embed routes check it too, but it has no effect there. `/v1/embeddings` answers **HTTP 400** for it.
- `/v1/chat/completions` and `/v1/completions`: `stop` is one text or a list of texts. `/v1/chat/completions` skips an item that is not a text. `/v1/completions` answers **HTTP 400** for it. See "Errors on /v1". Any other type and a list without a text count as not sent.
- Modelfile: the line `STOP=<text>` is the stop text of the requests without their own `stop`. The list `[]` on `/api` turns it off. A Modelfile has only one stop text: if it has more `STOP` lines, the last one counts. Ollama takes several.
- White space in the stop text of a request counts. An empty text has no effect. White space at the ends of a `STOP` value is removed.
- A stop text also counts inside the thinking and inside a tool call. A tool call that is complete before the stop text is found.
- If the end of the text can still become a stop text, rkllama holds the text back. A stream then sends no chunk. The held text comes with a later token, or at the end if the model ends the answer itself. If the token limit cuts the answer or an error ends it, the held text is lost, as in Ollama.
- After a stop text, rkllama aborts the run, and the runtime then reports no counts and no times. So rkllama counts the pieces of text of the runtime and measures the times itself. A character that is split over several tokens counts as one token. The time for the prompt then includes the wait for other requests of the model. `prompt_eval_count` is the length of the prompt. For a request with images it is `0`, which means not known. `prompt_eval_cached_count` and `prompt_tokens_details` are left out.

For a `.gguf` model, llama-server looks for the stop texts.

## Fields of a chat message

For an `.rkllm` model, rkllama checks these fields before the model loads or unloads. A wrong value answers **HTTP 400**.

- `/api/chat`: in a message, `content` and `role` are texts and `images` is a list of texts, as in Ollama (`api/types.go`, `Message`). A missing field and `null` are the same as an empty one. The errors are `content must be a string`, `role must be a string` and `images must be a list of strings`. Unlike Ollama, which reads a `null` inside a list as an empty element, `/api/chat` refuses it in `messages` and `images`, and `/api/generate` refuses it in `images`.
- A list of parts as `content`, for example `[{"type": "text", "text": "a"}]`, is the form of OpenAI. `/api/chat` refuses it, as Ollama does. Send a text and put the images into `images`, or use `/v1/chat/completions`.
- Each image is base64 data, see "Images, audio and video in a request".
- `/v1/chat/completions`: a message with `tool_calls`, also an empty list, needs no `content`. A missing `content`, `null`, a number, a boolean and an object are then an empty text. In a message without `tool_calls`, a missing `content` and `null` answer `invalid message content type: <nil>`, as in Ollama (`openai/openai.go`, `FromChatRequest`). Such a client has to send a text, which can be `""`. A number, a boolean or an object without `tool_calls` gives the same error with `float64`, `bool` or `map[string]interface {}` in place of `<nil>`. So a single part must be in a list too. `role` follows the rule of `/api/chat`. `images` in a message is not a field of OpenAI or Ollama on this route, but rkllama reads it with the same rule.
- `/v1/chat/completions`: `content` can also be a list of parts. See "Lists of parts on /v1/chat/completions".
- Both routes: a message that is not an object answers `each message must be an object`. `messages` that is not a list answers `messages must be a list` on `/api/chat`. On `/api/chat`, `null` and `[]` load or unload the model (see "Load or unload a model").
- `/api/chat` and `/api/generate`: `system` is a text or `null`, and `images` is a list of texts or `null`. The errors are `system must be a string` and `images must be a list of strings`. On `/api/chat`, both fields are extensions of rkllama, and `images` needs a `user` message in `messages`, see "Place of an image in a chat".
- `.gguf` models: on `/api/chat` and `/api/generate`, rkllama checks `content`, `images` and `system` with the same rules and errors. Two exceptions: it ignores `images` beside `messages`, and with `"messages": []` it does not check `system`. A missing `content` and `null` are an empty text. rkllama does not check `role`. On `/v1/chat/completions`, rkllama checks only the parts of a `content` (see "Images, audio and video in a request"), and llama-server decides about the rest.

## Lists of parts on /v1/chat/completions

For an `.rkllm` model, rkllama reads a list of parts in `content` with these rules of Ollama (`openai/openai.go`, `FromChatRequest`):

- `user` and `assistant`: each part, a text or an image, becomes a message of its own with the same role. `[{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]` gives the turns `a` and `b`. A text, an image and a text give three turns, and the image is in the second one. The other fields of the message, for example `tool_calls`, belong to the last one.
- `reasoning` in a message with a list of parts has an effect only if the message also has at least one tool call.
- `tool`: text parts without an image become one text, with nothing between them. With an image, each part becomes a `tool` message of its own, and each one has the `name` and the `tool_call_id`.
- An empty list with at least one tool call is an empty text. The same holds for a `tool` message with a `name` or a `tool_call_id`. Any other message with an empty list does not count, also with `"tool_calls": []`, except if it has images in the field `images`, an extension of rkllama. This exception is not for `system` and `developer` messages: such a message does not count, and the log has no warning about its images. If no message is left, the request only loads the model. The answer then has an empty `content` and the `finish_reason` `load`.
- A part is a `text` or an `image_url`. A part that is not an object, a part of another type or without `type`, and a `text` that is not a text answer **HTTP 400** `invalid message format` before the model loads. For the images, see "Images, audio and video in a request".

These points are different from Ollama:

- `system` and `developer`: for a model without a renderer, rkllama joins the text parts with a blank line between them, as it does for more than one `system` message (see "System prompt"). For a model with a renderer, each text part is a message of its own, as in Ollama (see "Prompt of Qwen3.5 (renderer)").
- rkllama drops the images of `system` and `developer` messages and writes one warning to the server log.
- A message can also have images in the field `images`, an extension of rkllama. They come before the images of the parts. Their marks are in front of the first part, or at the places of `[img]` in it (see "Place of an image in a chat"). In a `tool` message without an image part, all texts are one part.
- rkllama does not support audio in a chat. A valid `input_audio` part answers **HTTP 400** `rkllama does not support audio in a chat`.
- If no message is left and `keep_alive` is `0`, Ollama unloads the model and answers `unload` (`server/routes.go`, `ChatHandler`). rkllama loads the model if necessary, answers `load`, and unloads the model directly after the answer.

The instruction of `response_format` goes to the end of the last part of the last `user` message, also if this part is an image (see "Ask for JSON").

For a `.gguf` model, llama-server reads the list. rkllama only checks the parts.

## Neighbour messages of one role

Two messages of one role in a row can come from the client, on `/api/chat` and `/v1/chat/completions`, or from a list of parts. This section is about `.rkllm` models.

rkllama uses the chat template of the model maker, except for a model with a renderer, which accepts such messages (see "Prompt of Qwen3.5 (renderer)"). The template gets the messages apart first. Most templates accept them. Some templates refuse them, for example those of Gemma 3 and Mistral 0.3, which want `user` and `assistant` in turn. After such a refusal, rkllama joins the neighbour messages of one role, with a blank line between the texts, and gives them to the template once more. An image keeps its place between the texts. `tool` messages stay apart. The template of Gemma 3 refuses the order `user`, `assistant` with a tool call, `tool`, with or without an image. It also refuses two `tool` messages in a row, for example a tool result with a text part and an image part. If nothing can be joined, or if the template refuses the messages again, the answer is **HTTP 500** with the text of the template.

This is different from Ollama. If Ollama uses the Go template of a model, it always joins neighbour messages, before the template gets them (`template/template.go`, `collate`). It then keeps only the text of the later message, so the tool calls of this message get lost. In rkllama, no tool call gets lost: a message with tool calls takes no later message, and the other fields of the later message stay in the joined one.

The template of Mistral 0.3 does not count a message with tool calls, and it leaves out the text of this message. If an assistant message comes before another one with two or more text parts and a tool call, the join puts the earlier text into the message with the call: the prompt does not contain this text then, or the template refuses the chat again (HTTP 500), for example if a `user` message comes directly after the tool result. The text of an assistant message before a message with a call is also missing if other neighbour messages cause the refusal.

## Images, audio and video in a request

A request contains the data of an image or an audio, not the place of it. rkllama and llama-server open no file path and no URL from a request. The client must read the file and send it as base64. The rules are those of Ollama v0.40.26 (`api/types.go`, `ImageData`; `openai/openai.go`, `FromChatRequest` and `decodeImageURL`). A wrong value answers **HTTP 400** before the model loads. The texts for wrong base64 are shorter than those of Ollama: they do not name the position of the wrong byte, and one text covers an `input_audio` that is no object and a missing `data`.

- `/api/chat` and `/api/generate`, for both model types: each text in the `images` of a message, or of an `/api/generate` request, is base64 without a prefix. A path, a URL, a `data:` text, a wrong character and wrong padding answer `illegal base64 data`. Line breaks (CR and LF) are valid. An `images` field beside the `messages` of `/api/chat` is not a field of Ollama: an `.rkllm` model checks it too, and a `.gguf` model ignores it.
- `/v1/chat/completions`, for both model types: the `url` of an `image_url` part is a `data:` text, for example `data:image/png;base64,...`. The type is `image/jpeg`, `image/jpg`, `image/png` or `image/webp`, or it is empty (`data:;base64,...`). `http://` and `https://` answer `image URLs are not currently supported, please use base64 encoded data instead`. Any other value, also base64 without a prefix, answers `invalid image input`. A `url` that is not a text answers `invalid message format`. `image_url` can also be this `data:` text itself, as in Ollama.
- `/v1/completions`, `.rkllm` models: `images` is an extension of rkllama. It is one `image_url` part or a list of them, with the same rule.
- `images` in a message on `/v1/chat/completions`, `.rkllm` models: this is an extension of rkllama too. Ollama ignores the field on this route. The rule is that of `/api/chat`: base64 without a prefix.
- `.gguf` models on `/v1/chat/completions`: the `data` of an `input_audio` part is base64 without a prefix, as in the OpenAI API. Any other value, also a `url` in place of `data`, answers `invalid input_audio base64 data`. Any other part than `text`, `image_url` and `input_audio` answers `invalid message format`. So rkllama refuses each `input_video` and `video_url` part, also with base64 data, as Ollama does. llama-server itself can read them.
- `.gguf` models on `/v1/embeddings`: llama-server also accepts an object with such a `content` as `input`, for example `{"content": [{"type": "image_url", ...}]}`. llama-server also reads its own field `content`. The parts in both follow the same rules, and `param` names the field. Ollama has no such object.
- `.rkllm` models on `/v1/chat/completions`: an `input_audio` part answers **HTTP 400** too, also with valid data, because rkllama does not support audio in a chat. Each video part and each other unknown part answers `invalid message format`. See "Lists of parts on /v1/chat/completions".

Two errors of an `.rkllm` model come after the load of the model, because its worker decodes the image. The language model does not run, also not for the other images of the request. Both are **HTTP 400**, also for a stream:

- `Failed to load image`: the data is valid base64, but it is empty, cut off or not an image that rkllama can decode. Ollama answers the same status, with `Failed to load image or audio file`. rkllama reads JPEG, PNG, WebP and BMP. It refuses other formats, for example GIF, TIFF, JPEG 2000 and PPM.
- `The image has <width>x<height> pixels, more than the limit of <limit> (max_image_pixels in the section [model])`: this is a difference from Ollama, which has no such limit. The default limit is 89478485 pixels. See `configuration.md`, "Size of an Image in a Request".

For an `.rkllm` model, rkllama checks the prompt of a request with images before the vision encoder runs. The model is loaded then. Both errors are **HTTP 400**, also for a stream:

- The prompt is longer than the context, as for a request without images. The tokens of an image count too: rkllama counts the text with `IMG_START` and `IMG_END` in place of each `<image>`, and adds `N_IMAGE_TOKENS` for each image. The three values come from the Modelfile. Ollama counts 768 tokens for each image and drops old messages (`server/prompt.go`, `chatPrompt`).
- `The final prompt has the text "<image>" <marks> time(s) for <images> image(s), but the RKLLM runtime needs it exactly once for each image. rkllama adds it to the message that has the image, but not to a raw prompt. The chat template can leave out a text with an image`: this is a difference from Ollama. The RKLLM runtime finds the place of each image by the text `<image>`, and rkllama puts one for each image into the message that has the image (see "Place of an image in a chat"). The runtime reads each other `<image>` in the prompt as a mark too. So a request with images cannot have this word in any other text that gets into the prompt, for example an earlier message, a tool or a schema in `format`. Ollama numbers its marks (`[img-0]`, `server/prompt.go`, `imageTaggedMessages`), so the word works there. A request without images can have the word. The same error comes if the chat template leaves out a text with an image or writes it twice, also if another text has the word `<image>`. The renderer of Qwen3.5 and the template of MiniCPM-V 4.5 leave out the text before `</think>` in an earlier `assistant` message. Send the thinking in its own field (`thinking`, or `reasoning` on `/v1`), not in the text. The templates of Qwen3-VL and MiniCPM-V 4.5 leave out a message with a role that they do not know, for example `User` or `Tool` with a capital letter.

### Place of an image in a chat

This section is about `.rkllm` models. An image stays in the message that has it, as in Ollama (`server/prompt.go`, `imageTaggedMessages`). An image of an earlier turn stays in that turn.

- `/api/chat`: the first `[img]` in the text of a message is the place of its first image, the second `[img]` that of its second image, and so on. rkllama puts one `<image>` at each of these places. The images without an `[img]` go in front of the text, in the order of `images`. For a model with a renderer, a space comes between them and the text (see "Prompt of Qwen3.5 (renderer)"). For example, `Compare [img] with [img]` and two images give `Compare <image> with <image>`.
- `[img]` is a normal text if the message has no image left for it, and in a `system` message. `[img]` in a schema of `format` is a normal text too.
- `/api/generate`: the same rule holds for `prompt` and `images`, but not with `"raw": true`. It also holds for `images` on `/v1/completions`, an extension of rkllama.
- `/v1/chat/completions`: an image part is a message of its own at its place between the texts, see "Lists of parts on /v1/chat/completions". `[img]` in a text is a normal text, as in Ollama. The exception is a message with the field `images`, an extension of rkllama: the rule of `/api/chat` then holds for the images of this field and the text. In a list of parts, it holds only for the first part, except in a `tool` message without an image part: its texts become one text first, and the rule holds for this text.
- The images of `user`, `assistant` and `tool` messages count, and those of any other role except `system`. rkllama drops the images of `system` messages and writes one warning to the server log. On `/v1/chat/completions`, `developer` is the same as `system`. In Ollama, this depends on the model.
- The model gets the images in the order of their places in the prompt, also if the chat template moves a message with an image. Ollama does the same (`llm/llama_server.go`, `Completion`). For the images A, B and C and the text `a [img] b`, the prompt has B and C in front and A at `[img]`, so the model gets them in the order B, C, A.
- `[img-0]`, or any other number, is a normal text in rkllama. Ollama writes its own marks in this form, so it can read such a text as the mark of an image. With its renderer `qwen3.5`, a text with `[img-` gets no mark for any image of the message, and no `[img]` in it is replaced (`model/renderers/image_tags.go`, `renderContentWithImageTags`).
- Ollama has a second way for `/api/chat`, for a model without a renderer and a parser, if Ollama uses the chat template of the GGUF file and not a Go template (`server/routes.go`, `chatModeForModel` and `shouldUseGoTemplate`). It sends the messages to llama-server, with the images of a message after its text, and does not replace `[img]`. rkllama has only the rule above.
- `images` beside the `messages` of `/api/chat` belong to the last `user` message and come before its own images, also for the places of `[img]`. Without a `user` message, the answer is **HTTP 400** `images beside the messages need a message with the role user`, before the model loads.
- A model without a vision encoder answers **HTTP 400** `<model> does not support images: it has no vision encoder (.rknn file)` if a message of any role except `system` has an image.
- Each request runs the vision encoder for all images of the chat, also for those of earlier turns. Each image also needs room in the context.
- The name of the prompt cache file depends on the `system` and `user` messages among the first two messages, with the number and the place of their images, and on the message count. It does not depend on what the images show. So a turn can load the file that the turn before it saved, and two chats with the same texts and different images can share a file. In a test on RK3588, the runtime then used the file only up to the image, and the answer was about the right image.

In a test on RK3588 with Qwen3-VL-2B and simple pictures, prompts of these forms gave right answers for an image between two texts, in an earlier turn, in an `assistant` message and in a tool result. With two images in one message, in front of the text or between the texts, an answer named the wrong image for a detail. With each image in its own message, it was right in both orders of the images. This was one question with one pair of images. A prompt with 16 images worked. The limit of the runtime is not known.

## Message roles on /v1/chat/completions

- A `developer` message (OpenAI's replacement for `system` in newer models; string or text-part content) is treated as a `system` message on rkllm models. `/api/chat` has no `developer` role (Ollama defines none) and passes it to the chat template unchanged, but the renderer of Qwen3.5 leaves it out; for `.gguf` models, llama-server gets the role as it is.

## End reason of an answer

`done_reason` on `/api` and `finish_reason` on `/v1` follow Ollama (`server/routes.go`; `openai/openai.go`, `ToChatCompletion`, `FinishChunk`):

- `length`: the token limit cut the answer (`num_predict` on `/api`, `max_tokens` on `/v1`). For an `.rkllm` model without a limit in the request, the limit is `NUM_PREDICT` of the Modelfile, else `MAX_NEW_TOKENS` of the Modelfile (a name of rkllama), else `default_max_new_tokens` of the configuration. The order of the two lines does not matter. This also holds for an answer with a tool call.
- `stop`: any other complete answer, also after a tool call on `/api/chat`, and an answer that ends at a stop text, also if that is the last token of the limit (see "Stop texts").
- `tool_calls`: only on `/v1/chat/completions`, for an answer with a tool call that the limit did not cut.
- `load` and `unload`: see "Load or unload a model".

The RKLLM runtime does not report why an answer ended, so rkllama compares the token count with the limit. This has these effects for an `.rkllm` model:

- The runtime counts one token less than the limit when it cuts an answer. An answer that ends by itself on exactly that count also says `length`.
- A negative limit means no limit, as in Ollama. A limit of 0 does the same, see below. rkllama then uses the free context: the context length of the loaded model minus the tokens of the prompt. A limit above the free context also becomes the free context. An answer that reaches it says `length`.
- For a request with images, the tokens of the prompt include those of the images, see "Images, audio and video in a request".

Two points are different from Ollama:

- rkllama cannot shift the context and go on. An answer always ends when the context is full.
- A limit of 0 always means no limit, because the RKLLM runtime has no limit of 0. In Ollama, the result depends on the way to llama-server (`llm/llama_server.go`). If Ollama renders the prompt itself, as for `/api/generate`, it leaves out the 0, so there is no limit. If llama-server renders a chat, Ollama sends the 0, and llama-server then generates no text.

For an `.rkllm` model, the end line of the request in the server log says `token limit` exactly when the answer says `length` (see `documentation/request-log.md`).

## Chunks of a stream on /v1

For an `.rkllm` model, a stream on `/v1/chat/completions` has the order of Ollama (`middleware/openai.go`, `ChatWriter`; `openai/openai.go`, `ToStreamChunks`, `FinishChunk`):

1. The chunks with the thinking, the text and the tool calls. Only the first chunk has a `role`. Their `finish_reason` is `null`. An answer without text, thinking and tool calls has one such chunk, with an empty `content`.
2. One chunk with an empty `delta` (`{}`) and the `finish_reason`.
3. The usage chunk, if the request asks for it.
4. `data: [DONE]`.

A stream that ends with an error has no finish chunk. After the error comes only `data: [DONE]`.

On `/v1/completions`, the `finish_reason` is in the last chunk with a `text`, as in Ollama (`ToCompleteChunk`). That `text` can be empty.

Each answer and each chunk on both routes has `"system_fingerprint": "fp_ollama"`, as in Ollama. An error does not have it.

For a `.gguf` model, llama-server decides. The exception is a `/v1/completions` request without `prompt`, which rkllama answers itself.

## Usage on /v1/chat/completions and /v1/completions

For an `.rkllm` model, the usage follows Ollama (`openai/openai.go`, `Usage`, `ToTimings`; `middleware/openai.go`, `ChatWriter`, `CompleteWriter`):

- `usage` has `prompt_tokens`, `completion_tokens` and `total_tokens`, and `prompt_tokens_details` if the request has no images. A non-stream answer always has a `usage`, without speed values.
- `prompt_tokens` is the length of the whole prompt. `prompt_tokens_details.cached_tokens` is the part of it that came from the prompt cache, `0` if none. On `/api/chat` and `/api/generate`, the same two numbers are `prompt_eval_count` and `prompt_eval_cached_count`.
- For a request with images, `prompt_tokens` and `prompt_eval_count` are the tokens that the runtime evaluated, and the answer has no `prompt_tokens_details` and no `prompt_eval_cached_count`. An answer that only loads the model does not have them either. For an answer that ends at a stop text, see "Stop texts".
- A stream sends the usage only if the request has `"stream_options": {"include_usage": true}`. One more chunk then comes before `data: [DONE]`. It has an empty `choices` list, the `usage` and a `timings` object with the times and speeds, for example `prompt_ms` and `predicted_per_second`. An answer that only loads the model has no `timings`. As in Ollama, `prompt_n` and `prompt_per_second` count the cached tokens too, so `prompt_per_second` is higher than the real speed if a part of the prompt came from the cache.
- On `/v1/completions` with `include_usage`, each other chunk has a `usage` with zeros and without `prompt_tokens_details`. OpenAI sends `null` there, but rkllama follows Ollama.
- A `stream_options` that is not an object or `null`, or an `include_usage` that is not a boolean or `null`, answers **HTTP 400** before the model loads, also without `"stream": true`. Ollama rejects it too, when it decodes the JSON, but with a different message.

For a `.gguf` model, llama-server decides. The exception is a `/v1/completions` request without `prompt`, which rkllama answers itself with the rules above.

For an `.rkllm` model, the speed of each finished chat and generate request is also in the server log (see `documentation/request-log.md`), and `/api/chat` and `/api/generate` send the times with the end of the answer (`prompt_eval_duration`, `eval_duration`). As in Ollama, `load_duration` there and on `/api/embed` is the time from the start of the request until the model is loaded, and `total_duration` contains it. For a `.gguf` model, rkllama gives none of these.

## Image generation

`POST /v1/images/generations` works with the RKNN models of the README section "For Image Generation Installation". It reads these fields:

- `model`.
- `prompt`: a text. It is required.
- `n`: the number of images, an integer from 1 to 10. The default is 1, also for `null`.
- `output_format`: `png` (the default, also for `null`), `jpeg`, `webp` or `gif`. The value `svg` of the OpenAI API is not supported.
- `size`: `<width>x<height>` in pixels, as in the OpenAI API, without leading zeros. The default, also for `null` and `auto`, is the size that the model was converted for (see the README section). rkllama reads it from `vae_decoder/model.rknn`. Any other size gets a 400 that names the size of the model. If the model has several sizes, or if rkllama cannot read the size, the default is `512x512`, and rkllama does not check that the model has the `size` of the request. If it cannot read the size, the server log has a warning.
- `response_format`: `b64_json` (the default) sends the image in the answer. `url` saves it in `<model>/images/` in the models directory and sends its URL.
- `seed`: a rkllama field, an integer. The image with the index `i` (from 0) uses the seed `(seed + i) % 2^32`, so you can generate each image of a request again alone. Without `seed`, or with `null`, rkllama takes a random seed below 2^32.
- `num_inference_steps`: a rkllama field, a positive integer. The default is 4, also for `null`.
- `guidance_scale`: a rkllama field, a number. The default is 7.5, also for `null`.
- `stream`: a true value gets a 400, because rkllama cannot stream images.

The URL is `<scheme>://<host>/files/<model>/images/<file>`. The host and port come from the `Host` header of the request, so the URL has the address that the client used. A reverse proxy must pass the `Host` header of the client on. The scheme is that of the connection to rkllama, so it is `http` behind a proxy that ends TLS.

rkllama does not delete the saved files. They stay until the model is deleted, and anyone who can reach the server can read them at their URL without a login. If you use `url` often, delete old files in `<model>/images/` yourself.

## Speech

`POST /v1/audio/speech` works with the Piper and MMS-TTS voices of the README section "For Speech Generation (TTS) Installation". It reads these fields:

- `model`.
- `input`: a text of 1 to 4,096 characters.
- `voice`: the name of a speaker of a Piper voice. Without it, or with an unknown name, the default speaker talks. MMS-TTS has one speaker and ignores the field.
- `response_format`: `mp3`, `opus`, `aac`, `flac`, `wav` or `pcm`. The default, also for `null`, is `wav` for MMS-TTS and `mp3` for Piper. Each format except `wav` and `pcm` needs the program `ffmpeg` on the server. Without it, the answer is a 400.
- `speed`: a number from 0.25 to 4. The default is 1. A high speed can be weaker than asked (see the README section).
- `stream_format`: only `audio`.

Differences from Ollama:

- Ollama accepts only the formats `wav` and `pcm`, and its default is `wav`. The other formats, and the default `mp3` of Piper, follow the OpenAI API.
- Ollama accepts only the speed 1. rkllama follows the OpenAI API.
- Ollama sends `wav` with 24 kHz. rkllama sends it with the sample rate of the voice, for example 16 kHz for MMS-TTS. `pcm` has 24 kHz in both, because it has no header that names the rate.
- An unknown `voice` is not an error, and rkllama ignores `instructions`.
- Ollama streams the audio. rkllama sends it when it is complete.

An MMS-TTS model takes only a limited length of text and speech at a time. rkllama cuts a longer text at the end of a sentence or at a line break, else at a space, else in the middle of a word, and joins the audio. A line break counts as a space. The model does not speak a character that is not in its vocabulary (`mms_tts.json`), for example a digit in many voices. The server log then has one warning with the number of these letters and digits. If the model knows no character of the text, the answer is a 500.

A long text can take more time than `max_seconds_waiting_worker_response`. The answer is a 504 then (see "Worker timeouts").

## Transcription and translation

`POST /v1/audio/transcriptions` and `POST /v1/audio/translations` read a form with `file` and `model`, and the fields below.

The limits of `file`:

- Use WAV, FLAC, MP3 or OGG. rkllama also reads other formats that libsndfile knows, for example AIFF. A file that cannot be opened gets a 400, for example M4A, MP4 or WEBM. Ollama documents only WAV. OpenAI lists FLAC, MP3 and OGG too.
- The file has at most 512 MB, or the answer is a 413. The audio has at most 7,200 seconds (2 hours) and a sample rate of at most 384,000 Hz, or the answer is a 400. These are the limits of Ollama. In Ollama, the 512 MB count for the complete form.
- rkllama reads the length from the header of the file, before it loads the model. A FLAC file without a length in its header gets the 400 for the length.
- A file that is cut in the middle can have a correct header. The model is loaded then. A cut FLAC file gives a 500. A cut WAV, MP3 or OGG file gives the text of the part that is there.
- A long file can take more time than `max_seconds_waiting_worker_response`. The answer is a 504 then, also for a file within the limits (see "Worker timeouts").

All channels are mixed to one channel, as in Ollama.

The other fields:

- `response_format`: `json` (the default, also for an empty value) answers `{"text": "..."}`. `text` answers only the text, with the media type `text/plain; charset=utf-8`. Any other value gets a 400. Ollama also has `verbose_json`, rkllama does not support it yet ([#512](https://github.com/Ftelf/rkllama/issues/512)).
- `language`: the language of the audio, for a Whisper model. It is an ISO 639-1 code (`fr`), another code of Whisper (`yue`, `haw`), a language tag (`fr-CA`) or an English name (`French`), in upper or lower case. A language that Whisper does not know gets a 400. If Whisper knows the language, but this model has no token for it, the answer is a 500, and the server log names the language. An omniASR model accepts any value and ignores it.
- `to_language`: only for translations. A Whisper model translates only to English, so only English is accepted, in the same forms as in `language` (`en`, `EN`, `en-US`, `English`), or an empty value. In Ollama, `to_language` is the ISO 639-1 code of any output language, with the default `en`.

Without `language`, or with an empty one, the `LANGUAGE` in the `whisper.ini` of the model counts. It is a code that the model has a token for, for example `es`, or empty. If it is empty, the model gets no language token. Ollama lets the model detect the language then, rkllama does not support it yet ([#513](https://github.com/Ftelf/rkllama/issues/513)). Any other value gives a 500, and the server log names `whisper.ini` and the value. If `INSTRUCTIONS` is set in `whisper.ini`, the language has no effect, but rkllama still checks the `language` of the request.

## Errors on /v1

An error that ends a chat, completion or embedding request before its answer starts (rkllm and `.gguf` models), an image, speech, transcription or translation request (RKNN models), or a `/v1/models` or `/v1/models/<id>` request, has the same HTTP status on both APIs. `/api/*` answers Ollama's `{"error": "<message>"}`. `/v1/*` answers an OpenAI error object, `{"error": {"message": "<message>", "type": ..., "param": ..., "code": ...}}`, with the same message. Requests without their main field are an exception. For an rkllm model, `/v1/embeddings` answers 400 if `input` is missing, `null` or `[]`, but `/api/embed` and `/api/embeddings` answer 200 without text (see "Fields of the embed routes"). `/v1/chat/completions` without `messages` answers 400 too, but `/api/chat` answers 200. For an rkllm model, a missing or `null` `content` in a message without `tool_calls` answers 400 only on `/v1/chat/completions`, and a list as `content` answers 400 only on `/api/chat` (see "Fields of a chat message"). A field that only some routes read is an exception too. For an rkllm model, a bad `encoding_format` answers 400 only on `/v1/embeddings`. Bad `dimensions` answer 400 on `/v1/embeddings` and `/api/embed`. The other embed routes ignore the field. For an rkllm model, a vector with NaN or Inf answers 400 on `/v1/embeddings` and `/api/embed`, but 500 on `/api/embeddings`. For an rkllm model, a message `reasoning` that is not a string or `null` answers 400 only on `/v1/chat/completions`. `/api/chat` does not check it. For an rkllm model, a bad `response_format` answers 400 or 500 only on `/v1/chat/completions`. The other chat, completion and embedding routes ignore the field. Bad `stream_options` answer 400 only on `/v1/chat/completions` and `/v1/completions`. The `/api` routes ignore the field. A bad `keep_alive` answers 400 only on `/api/chat` and `/api/generate`. The `/v1` routes ignore the field. For an rkllm model, a number option of a wrong type answers 500 on `/api` and 400 on `/v1` (see "Number options of a request"). For an rkllm model, a `stop` of a wrong type answers 500 on `/api`, and on `/v1/completions` a `stop` list with an item that is not a text answers 400 (see "Stop texts"). For a `.gguf` model, llama-server decides the status of these requests on `/v1`, except for bad `stream_options` in a `/v1/completions` request without `prompt`. The `type` follows from the status, as in Ollama's `openai.NewError` (`openai/openai.go`): 400 is `invalid_request_error`, 404 is `not_found_error`, and any other status is `api_error`. An error answer of llama-server keeps its status and its message. Its other fields go only to the server log (see "Errors of llama-server (.gguf models)"):

| Error | Status | `type` | `param` | `code` |
|---|---|---|---|---|
| The `Origin` header names a web origin that is not permitted (each route, also for `.gguf` models; message `This origin is not allowed. To allow it, add it to the key origins in [server]`; this check runs before all others; see `configuration.md`, "Web Pages that Use the API") | 403 | `api_error` | `null` | `null` |
| No model slot freed up in time (also `.gguf`), or the file type of a loaded model changed and its running requests did not end in time | 503 | `api_error` | `null` | `null` |
| No such model: the models directory has no directory with this name, or the name has another namespace than `library`, for example `alice/m` (`model_naming.md`, "Optional namespace"). `<name>` is the name as the request sent it (also the RKNN routes `/v1/audio/speech`, `/v1/audio/transcriptions`, `/v1/audio/translations`, `/v1/images/generations`; message `model '<name>' not found`; nothing is loaded or unloaded) | 404 | `not_found_error` | `null` | `null` |
| The model directory and its subdirectories have no `.rkllm`, `.gguf`, `.rknn` or `.onnx` file (also the RKNN audio routes `/v1/audio/speech`, `/v1/audio/transcriptions` and, for a Whisper model, `/v1/audio/translations`; message `Model file not found in '<name>' directory`; nothing is loaded) | 404 | `not_found_error` | `null` | `null` |
| The model directory exists, but the model failed to load (also `.gguf` and the RKNN audio routes `/v1/audio/speech`, `/v1/audio/transcriptions`, `/v1/audio/translations`) | 500 | `api_error` | `null` | `null` |
| The tokenizer needs its own Python code and has no `tokenizer.json` (`/v1/chat/completions`, `/v1/completions`, rkllm models; message `The tokenizer of model '<name>' needs its own Python code, ...`; see "Tokenizers with their own code") | 500 | `api_error` | `null` | `null` |
| The tokenizer could not be downloaded or loaded (`/v1/chat/completions`, `/v1/completions`, rkllm models; message `Failed to load the tokenizer of model '<name>'. Check its tokenizer/ folder and HUGGINGFACE_PATH in its Modelfile; details are in the rkllama server log`) | 500 | `api_error` | `null` | `null` |
| A `keep_alive` that is not a number of seconds, a duration string or `null` (`/v1/chat/completions`, also `.gguf` models; message `invalid keep_alive value: <v> (...)`; the model is not loaded; see "How long a model stays loaded (`keep_alive`)") | 400 | `invalid_request_error` | `"keep_alive"` | `null` |
| Prompt longer than the context, also with images (`/v1/chat/completions`) | 400 | `invalid_request_error` | `"messages"` | `null` |
| Prompt longer than the context, also with images (`/v1/completions`) | 400 | `invalid_request_error` | `"prompt"` | `null` |
| The worker reported an error, or exited without a result (non-stream answer, or a stream before its first token, or before its first chunk on `/v1/chat/completions` and for a model with an answer parser; also the RKNN audio routes. After a worker exited, the next request loads the model again) | 500 | `api_error` | `null` | `null` |
| A closed tool call that cannot be parsed (`/v1/chat/completions` with `tools`, rkllm models with the parser `qwen3.5` or whose chat template has `<function=`; a non-stream answer, or a stream before its first chunk; message for example `EOF`; see "Answer parsers") | 500 | `api_error` | `null` | `null` |
| `n` that is not an integer from 1 to 10 or `null` (`/v1/images/generations`; message `n must be an integer from 1 to 10`; no image is generated; see "Image generation") | 400 | `invalid_request_error` | `"n"` | `null` |
| `seed` that is not an integer or `null` (`/v1/images/generations`; message `seed must be an integer or null`; no image is generated) | 400 | `invalid_request_error` | `"seed"` | `null` |
| An `output_format` that is not `"png"`, `"jpeg"`, `"webp"`, `"gif"` or `null` (`/v1/images/generations`; message `output_format must be one of png, jpeg, webp, gif`; no image is generated; see "Image generation") | 400 | `invalid_request_error` | `"output_format"` | `null` |
| A `prompt` that is missing, `null` or not a text (`/v1/images/generations`; message `prompt must be a string`; no image is generated) | 400 | `invalid_request_error` | `"prompt"` | `null` |
| A `size` that is not a text of the form `<width>x<height>`, `"auto"` or `null` (`/v1/images/generations`; message `size must be <width>x<height>, auto or null`; no image is generated; see "Image generation") | 400 | `invalid_request_error` | `"size"` | `null` |
| A `size` that the image model does not have (`/v1/images/generations`; message `size must be <width>x<height> for the model '<model>'`, with the size of the model; no image is generated; see "Image generation") | 400 | `invalid_request_error` | `"size"` | `null` |
| `num_inference_steps` that is not a positive integer or `null` (`/v1/images/generations`; message `num_inference_steps must be a positive integer or null`; no image is generated) | 400 | `invalid_request_error` | `"num_inference_steps"` | `null` |
| `guidance_scale` that is not a number or `null` (`/v1/images/generations`; message `guidance_scale must be a number or null`; no image is generated) | 400 | `invalid_request_error` | `"guidance_scale"` | `null` |
| An image could not be generated (`/v1/images/generations`; message `The image generation of model '<model>' failed. Check the rkllama server log.`) | 500 | `api_error` | `null` | `null` |
| Worker timeout (see "Worker timeouts"; also `.gguf` models, the RKNN audio routes and `/v1/images/generations`, there also after a too long wait for another image request) | 504 | `api_error` | `null` | `"timeout"` |
| The client closed its connection before a non-stream chat or completion answer or an embedding answer of an rkllm model was complete, or before its `/v1/images/generations` request started (see "A client that disconnects before the answer is complete"; a client that closed only its sending side can still read this answer) | 499 | `api_error` | `null` | `null` |
| Embedding input too long with `"truncate": false`, or a context length of 64 tokens or less, which has no room for an input (nothing is embedded; see "Embedding input longer than the context") | 400 | `invalid_request_error` | `"input"` | `null` |
| A `truncate` that is not a boolean or `null` (`/v1/embeddings`, rkllm models; message `truncate must be a boolean`; the model is not loaded; see "Embedding input longer than the context") | 400 | `invalid_request_error` | `"truncate"` | `null` |
| Embedding failed, or the worker closed its connection (message then: `The model worker closed the connection without a result. Check the rkllama server log.`) | 500 | `api_error` | `null` | `null` |
| Body that is not valid JSON, empty, cut off by the client, or JSON that is not an object (`null`, `[]`, `"x"`) (all three routes and the RKNN routes `/v1/images/generations` and `/v1/audio/speech`; message `Request body must be a JSON object`) | 400 | `invalid_request_error` | `null` | `null` |
| No, `null`, empty (`""`) or non-string `model` (all three routes; message `Missing model name`; see below the table) | 400 | `invalid_request_error` | `"model"` | `null` |
| A `model` whose namespace or name is not a single directory name: `"."`, `".."`, empty (`"ns/"`, `"/m"`), more than one `/`, a control character such as a line break or a NUL byte (`"a\u0000b"`), longer than 255 bytes in UTF-8, or not possible to encode (a lone surrogate, `"\ud800"`) (all three routes, `/v1/models/<id>` and the RKNN routes `/v1/audio/speech`, `/v1/audio/transcriptions`, `/v1/audio/translations`, `/v1/images/generations`; message `Invalid model name`) | 400 | `invalid_request_error` | `"model"` | `null` |
| No `input`, `null` or `[]` (`/v1/embeddings`, rkllm models; message `invalid input`; the model is not loaded; `""` is embedded as one empty text) | 400 | `invalid_request_error` | `"input"` | `null` |
| An `input` that is not a text or a list of texts, for example token ids (`/v1/embeddings`, rkllm models; message `invalid input type`; the model is not loaded; see "Token ids as input") | 400 | `invalid_request_error` | `"input"` | `null` |
| An `encoding_format` that is not `"float"` or `"base64"` (`/v1/embeddings`, rkllm models; message `Invalid value for 'encoding_format' = <v>. Supported values: ['float', 'base64'].`, or `encoding_format must be a string`; the model is not loaded; see "Fields of the embed routes") | 400 | `invalid_request_error` | `"encoding_format"` | `null` |
| `dimensions` that is not an integer of 64 bits (`/v1/embeddings`, rkllm models; message `dimensions must be an integer` or `dimensions must fit into 64 bits`; the model is not loaded; see "Fields of the embed routes") | 400 | `invalid_request_error` | `"dimensions"` | `null` |
| `dimensions` above the length of the vector (`/v1/embeddings`, rkllm models; message `dimensions <d> exceeds embedding length <n>`; the model is loaded; see "Fields of the embed routes") | 400 | `invalid_request_error` | `"dimensions"` | `null` |
| A vector with NaN or Inf (`/v1/embeddings`, rkllm models; message `embedding contains NaN or Inf values`; the model is loaded; see "Fields of the embed routes") | 400 | `invalid_request_error` | `null` | `null` |
| A `prompt` that is not a text or `null`, for example token ids or any list, also `[]` (`/v1/completions`, rkllm models; message `prompt must be a string`; the model is not loaded; see "Token ids as input") | 400 | `invalid_request_error` | `"prompt"` | `null` |
| A `suffix` that is not empty (`/v1/completions`, rkllm models; message `<model> does not support insert`), or that is not a text or `null` (message `suffix must be a string`); the model is not loaded; see "Text after the answer" | 400 | `invalid_request_error` | `"suffix"` | `null` |
| No, `null`, non-list or empty `messages` (`/v1/chat/completions`, rkllm models; the model is not loaded. `/api/chat` without `messages` loads or unloads the model, see "Load or unload a model") | 400 | `invalid_request_error` | `"messages"` | `null` |
| A message that is not an object, or whose `role` is not a text or `null`, or whose `images` is not a list of texts or `null` (`/v1/chat/completions`, rkllm models; message `each message must be an object`, `role must be a string` or `images must be a list of strings`; the model is not loaded; see "Fields of a chat message") | 400 | `invalid_request_error` | `"messages"` | `null` |
| A message, of any role, without `tool_calls` (missing or `null`) whose `content` is missing, `null`, a number, a boolean or an object (`/v1/chat/completions`, rkllm models; message `invalid message content type: <nil>`, or `float64`, `bool` or `map[string]interface {}` in place of `<nil>`; the model is not loaded; see "Fields of a chat message") | 400 | `invalid_request_error` | `"messages"` | `null` |
| An image that is not a `data:` text with base64 data of a permitted type, in a message of any role (`/v1/chat/completions`, rkllm and `.gguf` models), in `images` (`/v1/completions`, rkllm models) or in `input` or `content` (`/v1/embeddings`, `.gguf` models): message `image URLs are not currently supported, please use base64 encoded data instead` for `http://` and `https://`, `invalid message format` for a `url` that is not a text, else `invalid image input`. The model is not loaded; see "Images, audio and video in a request" | 400 | `invalid_request_error` | `"messages"`, `"images"`, `"input"` or `"content"` | `null` |
| An item in the `images` of a message that is not base64 (`/v1/chat/completions`, rkllm models; message `illegal base64 data`; the model is not loaded; see "Images, audio and video in a request") | 400 | `invalid_request_error` | `"messages"` | `null` |
| An `input_audio` part whose `data` is not base64 (message `invalid input_audio base64 data`), or a part that is not `text`, `image_url` or `input_audio`, for example a video (message `invalid message format`) (`/v1/chat/completions`, rkllm and `.gguf` models, and `/v1/embeddings`, `.gguf` models; the model is not loaded; see "Images, audio and video in a request") | 400 | `invalid_request_error` | `"messages"`, `"input"` or `"content"` | `null` |
| A `text` part whose `text` is not a text (message `invalid message format`), or an `input_audio` part with valid data (message `rkllama does not support audio in a chat`) (`/v1/chat/completions`, rkllm models; the model is not loaded; see "Lists of parts on /v1/chat/completions") | 400 | `invalid_request_error` | `"messages"` | `null` |
| A message, of any role, whose `reasoning` is not a string or `null` (`/v1/chat/completions`, rkllm models; message `reasoning must be a string`; the model is not loaded; see "Thinking") | 400 | `invalid_request_error` | `"messages"` | `null` |
| A message, of any role, with a tool call whose `function.arguments` is neither a JSON object nor a string that holds one, for example `"abc"`, `"[1]"`, `""` or no `arguments` (`/v1/chat/completions`, rkllm models; message `invalid tool call arguments`; the model is not loaded; Ollama also refuses an object that is not in a string, but it reads an empty text or one with only white space as `{}`, and it accepts the text `"null"`, see [issue #578](https://github.com/Ftelf/rkllama/issues/578); see also `tools.md`, "Tool Calls on `/v1/chat/completions`") | 400 | `invalid_request_error` | `"messages"` | `null` |
| A tool, or a tool call of an assistant message, with a field of a wrong type (`/v1/chat/completions`, rkllm models with a renderer; or with a too deep nesting or a number that is `NaN` or too large; message `<field>: <reason>`, for example `tools.0.function.name: Input should be a valid string` or `tools: the nesting is too deep`; the model is loaded, but does not run; see "Prompt of Qwen3.5 (renderer)") | 400 | `invalid_request_error` | `"tools"` or `"messages"` | `null` |
| A `stream` that is not a boolean or `null` (`/v1/chat/completions`, `/v1/completions`, rkllm models, and `.gguf` models on `/v1/completions` without `prompt`; message `stream must be a boolean`; the model is not loaded) | 400 | `invalid_request_error` | `"stream"` | `null` |
| A `stream_options` that is not an object or `null`, or an `include_usage` in it that is not a boolean or `null` (`/v1/chat/completions`, `/v1/completions`, rkllm models, and `.gguf` models on `/v1/completions` without `prompt`; message `stream_options must be an object` or `include_usage must be a boolean`; the model is not loaded; see "Usage on /v1/chat/completions and /v1/completions") | 400 | `invalid_request_error` | `"stream_options"` | `null` |
| A `response_format` that is not an object or `null`, or a `type` in it that is not a text or `null`, or a `json_schema` in it that is not an object or `null` (`/v1/chat/completions`, rkllm models; message `response_format must be an object`, `type must be a string` or `json_schema must be an object`; the model is not loaded; see "Ask for JSON") | 400 | `invalid_request_error` | `"response_format"` | `null` |
| A `json_schema.schema` with a wrong structure, for example with an unknown `type` or a `properties` that is not an object (`/v1/chat/completions`, rkllm models; message with the place, for example `JSON schema error at #/properties: Input should be a valid dictionary`; the model is not loaded; see "Ask for JSON") | 400 | `invalid_request_error` | `"response_format"` | `null` |
| A `json_schema.schema` that is not an object, `"json"`, `""` or `null` (`/v1/chat/completions`, rkllm models; message `invalid format: "<value>"; expected "json" or a valid JSON Schema object`; the model is not loaded; see "Ask for JSON") | 500 | `api_error` | `"response_format"` | `null` |
| A `temperature`, `top_p`, `top_k`, `frequency_penalty`, `presence_penalty`, `max_tokens` or (only `/v1/chat/completions`) `max_completion_tokens` of a wrong type (`/v1/chat/completions`, `/v1/completions`, rkllm models; message `option "<name>" must be of type integer` or `float32`), or a number that is too large (message `option "<name>" must be a finite number`, or the first message for the two token limits); the model is not loaded; see "Number options of a request" | 400 | `invalid_request_error` | the name of the field | `null` |
| A `stop` list with an item that is not a text (`/v1/completions`, rkllm models; message `invalid type for 'stop' field: float64`, or `<nil>`, `bool`, `[]interface {}` or `map[string]interface {}` in place of `float64`; the model is not loaded; see "Stop texts") | 400 | `invalid_request_error` | `"stop"` | `null` |
| An `options` that is not an object or `null` (message `options must be an object`), or a number option in it that is wrong (messages as in the row about `temperature`), or a `stop` in it that is not a list of texts or `null` (message `option "stop" must be of type array` or `option "stop" must be of an array of strings`) (`/v1/embeddings`, rkllm models; the model is not loaded; see "Number options of a request" and "Stop texts") | 400 | `invalid_request_error` | `"options"` or the name of the option | `null` |
| A `reasoning_effort` or `reasoning.effort` that Ollama does not map (`/v1/chat/completions`, rkllm models; also a `reasoning` that is not an object or an effort that is not a string, where Ollama's message is Go's decoder text; message `invalid reasoning value: <v> (must be "minimal", "low", "medium", "high", "xhigh", "ultra", "max", or "none")`, where `<v>` is the value as JSON, so a string is in double quotes; see "Thinking") | 400 | `invalid_request_error` | `null` | `null` |
| A `reasoning_effort` or `reasoning.effort` that turns thinking on, for a model that cannot think (`/v1/chat/completions`, rkllm models; message `"<model>" does not support thinking`; see "Thinking") | 400 | `invalid_request_error` | `null` | `null` |
| No `file` (`/v1/audio/transcriptions`, `/v1/audio/translations`; message `file field missing`; the model is not loaded) | 400 | `invalid_request_error` | `"file"` | `null` |
| A model of the wrong type: an RKNN model (all three routes; message `"<model>" does not support chat`, `... generate` on `/v1/completions`, or `... embeddings`), or an `.rkllm` or `.gguf` model (`/v1/audio/speech`, message `"<model>" does not support speech`; `/v1/audio/transcriptions` and `/v1/audio/translations`, message `"<model>" does not support audio input`). The model is not loaded | 400 | `invalid_request_error` | `"model"` | `null` |
| An RKNN model that is not a Whisper model (`/v1/audio/translations`; message `Model '<name>' cannot translate audio, only a Whisper model can`; the model is not loaded) | 400 | `invalid_request_error` | `"model"` | `null` |
| `stream` that is not a boolean (`/v1/audio/transcriptions`; message `stream must be true or false`; the model is not loaded) | 400 | `invalid_request_error` | `"stream"` | `null` |
| A stream of an RKNN model, which rkllama does not support: `stream` turned on (`/v1/images/generations`, `/v1/audio/transcriptions`) or `"stream_format": "sse"` (`/v1/audio/speech`); message `Streaming not supported yet for image generation`, `... audio transcription` or `... audio generation`; the model is not loaded | 400 | `invalid_request_error` | `"stream"` or `"stream_format"` | `null` |
| An `input` that is missing, `null`, not a text, empty or longer than 4,096 characters (`/v1/audio/speech`; message `input must be a string of 1 to 4096 characters`; the model is not loaded) | 400 | `invalid_request_error` | `"input"` | `null` |
| A `voice` that is not a text or `null`, for example the object of a custom voice of OpenAI (`/v1/audio/speech`; message `voice must be a string`; the model is not loaded). A voice name that the model does not know gives the default speaker | 400 | `invalid_request_error` | `"voice"` | `null` |
| A `response_format` that is not `"mp3"`, `"opus"`, `"aac"`, `"flac"`, `"wav"`, `"pcm"` or `null` (`/v1/audio/speech`; message `response_format must be one of mp3, opus, aac, flac, wav, pcm`; the model is not loaded) | 400 | `invalid_request_error` | `"response_format"` | `null` |
| A `response_format` of `"mp3"`, `"opus"`, `"aac"` or `"flac"` on a server without the program `ffmpeg`, also the default `mp3` of a Piper voice (`/v1/audio/speech`; message `response_format "<value>" needs the program ffmpeg, which the server does not have, use wav or pcm`; the model is not loaded; see "Speech") | 400 | `invalid_request_error` | `"response_format"` | `null` |
| An empty `file` (message `audio file is empty`), a `file` that cannot be opened (message `audio file cannot be read, use WAV, FLAC, MP3 or OGG`), that is longer than 7,200 seconds (message `audio longer than 7200 seconds`) or that has a sample rate over 384,000 Hz (message `unsupported sample rate <rate> Hz, the maximum is 384000 Hz`) (`/v1/audio/transcriptions`, `/v1/audio/translations`; the model is not loaded; see "Transcription and translation") | 400 | `invalid_request_error` | `"file"` | `null` |
| A `file` over 512 MB (`/v1/audio/transcriptions`, `/v1/audio/translations`; message `audio uploads are limited to 512 MB`; the model is not loaded) | 413 | `api_error` | `"file"` | `null` |
| A `response_format` that is not `json`, `text` or empty (`/v1/audio/transcriptions`, `/v1/audio/translations`; message `response_format "<value>" is not supported, use json or text`; the model is not loaded; see "Transcription and translation") | 400 | `invalid_request_error` | `"response_format"` | `null` |
| A `language` that Whisper does not know (`/v1/audio/transcriptions`, `/v1/audio/translations`, Whisper models; message `unsupported language "<value>", use an ISO 639-1 code such as "en"`; the model is not loaded; see "Transcription and translation") | 400 | `invalid_request_error` | `"language"` | `null` |
| A `to_language` that is not empty (`/v1/audio/transcriptions`; message `to_language is only supported for translations`) or not English (`/v1/audio/translations`; message `unsupported to_language "<value>", a Whisper model translates only to English`); the model is not loaded | 400 | `invalid_request_error` | `"to_language"` | `null` |
| A `speed` that is not a number from 0.25 to 4.0 or `null` (`/v1/audio/speech`; message `speed must be a number from 0.25 to 4.0`; the model is not loaded) | 400 | `invalid_request_error` | `"speed"` | `null` |
| A `stream_format` that is not `"audio"`, `"sse"` (see the row about streams) or `null` (`/v1/audio/speech`; message `stream_format must be audio`; the model is not loaded) | 400 | `invalid_request_error` | `"stream_format"` | `null` |
| A text field of a form that is longer than 500,000 bytes (`/v1/audio/transcriptions`, `/v1/audio/translations`; message `The data value transmitted exceeds the capacity limit.`; the model is not loaded). The `file` has its own limit | 413 | `api_error` | `null` | `null` |
| An image for a model whose folder has no `.rknn` file, the vision encoder (`/v1/chat/completions`, rkllm models, also a stream; `/v1/completions` only for `images` as one part or a list of parts `{"type": "image_url", "image_url": {"url": ...}}` or `{"type": "image_url", "image_url": "data:..."}`, because it ignores a list of plain texts; message `<model> does not support images: it has no vision encoder (.rknn file)`; the model is loaded, but does not run) | 400 | `invalid_request_error` | `"model"` | `null` |
| A request with images whose final prompt does not have exactly one `<image>` for each image, for example because a text of the request has the word `<image>` (`/v1/chat/completions` and `/v1/completions`, rkllm models, also a stream; message `The final prompt has the text "<image>" <marks> time(s) for <images> image(s), but the RKLLM runtime needs it exactly once for each image. rkllama adds it to the message that has the image, but not to a raw prompt. The chat template can leave out a text with an image`; the model is loaded, but does not run; see "Images, audio and video in a request") | 400 | `invalid_request_error` | `"messages"` or `"prompt"` | `null` |
| An image that cannot be decoded (`/v1/chat/completions` and `/v1/completions`, rkllm models, also a stream; message `Failed to load image`; the model is loaded, but does not run; see "Images, audio and video in a request") | 400 | `invalid_request_error` | `null` | `null` |
| An image with more pixels than `max_image_pixels` (`/v1/chat/completions` and `/v1/completions`, rkllm models, also a stream; message `The image has <width>x<height> pixels, more than the limit of <limit> (max_image_pixels in the section [model])`; the model is loaded, but does not run; Ollama has no such limit) | 400 | `invalid_request_error` | `null` | `null` |
| A wrong number in the Modelfile (all three routes, rkllm models), or a wrong `ENABLE_THINKING` in it (`/v1/chat/completions` and `/v1/completions`, rkllm models; message `Modelfile of model '<name>': <KEY> must be a number, not "<value>"` or `... must be true or false, not "<value>"`; the model is not loaded; see "Wrong values in a Modelfile") | 500 | `api_error` | `null` | `null` |
| An `.rkllm` or audio model that was unloaded after its load and before its task (all three routes and the RKNN audio routes; message `Model '<name>' is not loaded (it may have been unloaded for another model). Try again.`) | 500 | `api_error` | `null` | `null` |
| An image, if `N_IMAGE_TOKENS` in the Modelfile does not match the vision encoder (`/v1/chat/completions` and `/v1/completions`, rkllm models, also a stream; message `The vision encoder of model '<name>' gave <n> image tokens for <n> image(s), but N_IMAGE_TOKENS=<n> in the Modelfile needs <n>`; the model is loaded, but does not run) | 500 | `api_error` | `null` | `null` |
| An image, if `IMAGE_WIDTH`, `IMAGE_HEIGHT` or `N_IMAGE_TOKENS` in the Modelfile is missing, empty or not a whole number (`/v1/chat/completions` and `/v1/completions`, rkllm models, also a stream; message `Modelfile of model '<name>': <KEY> must be a whole number, not "<value>"`, or `not null` for a missing line; the model is loaded, but does not run; see "Wrong values in a Modelfile") | 500 | `api_error` | `null` | `null` |
| An image, if the vision encoder fails or its worker exits (`/v1/chat/completions` and `/v1/completions`, rkllm models, also a stream; message `The worker of model '<name>' failed the vision encoder task. Check the rkllama server log.`) | 500 | `api_error` | `null` | `null` |
| The chat template refuses the messages or, on `/v1/chat/completions`, the thinking level, for example if it wants a user message and the chat has none (`/v1/chat/completions` and `/v1/completions`, rkllm models, also a stream; message `The chat template of model '<name>' refused the request: <text of the template>`; the model is loaded, but does not run; see "Neighbour messages of one role") | 500 | `api_error` | `null` | `null` |
| Any other error before the answer starts (also the RKNN routes, `/v1/models` and `/v1/models/<id>`; message: `Internal server error; details are in the rkllama server log`) | 500 | `api_error` | `null` | `null` |
| `.gguf` model, but the server was started without `--llamacpp` (message `Missing llama-server. Must set with the flag --llamacpp when start the rkllama_server`) | 500 | `api_error` | `null` | `null` |
| `.gguf` model unloaded right after it was loaded for this request | 500 | `api_error` | `null` | `null` |
| `.gguf` model: the request to its llama-server failed, for example no connection (also a stream that has not started; message: `Internal server error; details are in the rkllama server log`. If llama-server crashed, the next request loads the model again. If the process needs more than 3 s to exit, that request can fail in the same way) | 500 | `api_error` | `null` | `null` |
| `.gguf` model: llama-server answered an HTTP error (also for a stream; message: the message of llama-server) | the status of llama-server | 400: `invalid_request_error`, 404: `not_found_error`, any other: `api_error` | `null` | `null` |
| `/v1/models/<id>`: no such model, or another namespace than `library` (message `model '<name>' not found`, with the name of the request) | 404 | `not_found_error` | `null` | `null` |

After the check of the `Origin` header, the body check runs first (on the transcription and translation routes the `file` check), then the `model` checks, before any model lookup or filesystem access: such a request never reaches a `.gguf` model's llama-server and never loads a model. On the transcription route, the check that `stream` is a boolean follows, also before the model lookup. The checks of the model type come later: they read the model directory, and they do not load the model either. A missing directory still answers 404. The translation route then checks for a Whisper model. The speech route checks its other fields after the model type, and the transcription route refuses a stream there. Then the transcription and translation routes check `response_format`, `language` and `to_language`, in this order. When both `model` and `messages` are missing, the error names `model`.

Ollama sends the text of an unexpected error to the client (`server/routes.go`, `scheduleError`). rkllama sends the fixed text `Internal server error; details are in the rkllama server log` instead, on `/api` and on `/v1`, because the text of an error can contain a path of the server. If a tokenizer does not download or load, the text names the settings to check, and the cause is only in the server log. A refusal of the chat template (`raise_exception` in the template) is a known error, so its text goes to the client. A broken template, for example one with a syntax error, answers the fixed text.

A stream of an rkllm model starts with the first message of the worker, usually its first token. If this message is an error, the answer is HTTP 500, as for a non-stream request (Ollama's `streamResponse` in `server/routes.go`). For a model with an answer parser, the stream starts with its first chunk, so an error or a timeout of the worker before it also gives its HTTP status (see "Answer parsers"). An error after a stream has started stays an error line of the stream (see "Worker timeouts"). An unexpected error in rkllama itself while a chat or generate stream runs also ends the stream with one error line, `{"error": "Internal server error; details are in the rkllama server log"}` (on `/v1` the error frame of an `api_error`, then `data: [DONE]`). The details are in the server log, not in the answer. Unlike Ollama, this also happens when the error comes after the worker's first message but before the first chunk: the status stays 200. For a model with an answer parser, such an error gives HTTP 500, as in Ollama.

### Errors of llama-server (.gguf models)

These rules hold for all chat, completion and embedding routes. The `/v1` shape is that of Ollama (`openai/openai.go`, `NewError`; `middleware/openai.go`, `writeError` and `writeMidStreamError`), not that of llama-server.

- An HTTP error of llama-server, with or without `"stream": true`: the client gets the same status. `/api/*` answers `{"error": "<message>"}`. `/v1/*` answers the OpenAI error object of the table above.
- The message is `error.message` of the llama-server body, or `error` if that is a text. If the body is not such JSON, the message is the body itself. If the body is empty, the message is `llama-server answered HTTP <status> without a message`.
- The server log keeps the full body of llama-server, with fields such as `n_prompt_tokens` and `n_ctx`.
- An error in a running stream: the status stays 200. On `/api/*` the last line is `{"error": "<message>"}`, and no `done` line follows. On `/v1/*` the stream ends with `data: {"error": {"message": "<message>", "type": "api_error", "param": null, "code": null}}` and `data: [DONE]`.
- `/api/chat`: the request fails if the arguments of a tool call are not a JSON object, for example because the token limit cut the call. Ollama does the same (`llm/llama_server.go`, `accumulatedToolCalls`). The answer is **HTTP 500** `llama-server returned invalid tool call arguments for "<name>"`. A running stream ends with an error line in the same way. The client then gets no call of this answer, also no complete one. Without a stream, it gets no text either. Empty arguments count as `{}`, as in Ollama. If llama-server sends empty arguments for a cut call, the call looks complete to the client, and `done_reason` is `length`.
- If the connection to llama-server breaks, or if rkllama itself fails in a running stream, the stream ends in the same way. The message is then `Internal server error; details are in the rkllama server log`.
- If llama-server sends nothing for `max_seconds_waiting_worker_response` seconds in a running stream, the stream ends in the same way, with the message of a worker timeout (see "Worker timeouts").
- The content type of a stream is `application/x-ndjson` on `/api/*` and `text/event-stream` on `/v1/*`.

## Thinking

As Ollama v0.40.26 for a model without thinking metadata (`api/types.go`, `ValidateLegacyThinking`; `openai/openai.go`, `ThinkingFromReasoningEffort`; "no metadata": `docs/capabilities/thinking.mdx`, "Discover a model's thinking controls"). This applies to rkllm models: a `.gguf` request goes to its llama-server unchanged, before these checks.

- Capability: an rkllm model can think when its local chat template (`tokenizer/chat_template.jinja`, else `chat_template` in `tokenizer_config.json`; of a list of named templates only the one named `default`, which transformers uses for a request without tools) reads `enable_thinking`, the switch that rkllama passes to the template, or when Ollama counts the template (`thinking/template.go`, `TemplateSupportsThinking`): it contains `<think>` and `</think>`, or it splits the content at `</think>` and contains neither `reasoning_content` nor `<SPECIAL_12>`. Ollama takes the capability from `Model.Capabilities()` (`server/images.go`), separate from the thinking metadata, which rkllama models do not have. `/api/show` then lists `thinking` in `capabilities`, with no `thinking` object (no metadata, `thinking.mdx`). A model with no local template yet (neither a pull nor a request has downloaded its tokenizer) has an unknown capability: no `thinking` capability, no 400 below, and the default stays the Modelfile, else off. A template without the switch that always opens `<think>`, as that of DeepSeek-R1-Distill, cannot turn thinking off: with thinking off, the model still thinks, and the thinking is in the content. Ollama does not count `enable_thinking`, but it also counts a model whose parser reads thinking.
- Default (no `think`, `null`, or on `/v1` no or an empty effort): `ENABLE_THINKING` from the Modelfile when the Modelfile has the key with a value (a line `ENABLE_THINKING=` with no value counts as no key). A Modelfile that rkllama writes itself, for example on `/pull` or `/api/pull`, has the key, from `default_enable_thinking` (default `False`). `/api/create` stores the Modelfile as the client sent it, so the key is there only if the client wrote it. Without the key, thinking is on for a model that can think and off otherwise, as Ollama turns `Think` on for a model with the `thinking` capability (`server/routes.go`, `GenerateHandler` and `ChatHandler`).
- A value that turns thinking on (`true`, a level, or a `/v1` effort other than `"none"`) for a model that cannot think answers 400 `"<model>" does not support thinking`, with the model name as the client sent it, before the model loads. The checks of the values below run first, as in Ollama.
- `/api/chat` and `/api/generate`: `think` is `true`, `false` or a level, `"low"`, `"medium"`, `"high"` or `"max"`. A level turns thinking on, and the chat template gets it too. As Ollama for a Jinja template (`llm/llama_server.go`, `llamaServerChatTemplateKwargs`), rkllama gives the template `enable_thinking` (true or false) and, only for a level, `reasoning_effort` with the level. The template decides what a level does. The one of Granite 4.2 reads only `"low"`, which asks for less thinking. The renderer of Qwen3.5 has no levels, so each level gives the prompt of `true`. A template can refuse a level. The answer is then a 500 with the text of the template. No `think` (or `null`) uses the default. Any other value answers 400 before the model loads. rkllama's own `enable_thinking` key follows the same rules and wins over `think` when both are sent, even when it is `null`.
- `/v1/chat/completions`: `reasoning.effort` or, without a `reasoning` object, `reasoning_effort` sets the thinking. `"none"` turns it off. `"minimal"`, `"low"`, `"medium"`, `"high"`, `"max"`, `"xhigh"` and `"ultra"` turn it on. They are levels as on `/api`: `"minimal"` is `"low"`, and `"xhigh"` and `"ultra"` are `"max"`. An empty or missing value uses the default. A `reasoning` object wins over `reasoning_effort`, even with an empty `effort`. Any other value answers 400, and so does a `reasoning` that is not an object or an effort that is not a string (also a `reasoning_effort` next to a `reasoning` object). Ollama rejects those last two at JSON decoding with a different message (Go's decoder text); rkllama answers its invalid reasoning value message. `think` and `enable_thinking` are ignored on `/v1`, as in Ollama.
- `/v1/completions`: the request has no thinking field, so the default always applies. A model that can think thinks unless its Modelfile sets `ENABLE_THINKING` to a false value (for example `False`), and that line is the only way to turn thinking off on this route. The thinking is left out of the answer `text`, as Ollama does (`openai/openai.go`, `ToCompleteChunk` and `ToCompletion` read only `response`). The thinking still counts against `max_tokens`.
- Output on `/api/chat` and `/api/generate` for a model without an answer parser (see "Answer parsers"): with thinking on, the answer is split as Ollama's think-tag parser splits it (`thinking/parser.go`, `server/routes.go`, `ChatHandler` and `GenerateHandler`). The thinking is in `message.thinking` (chat) or `thinking` (generate) and `content` or `response` holds only the answer. The field is left out when empty (`api/types.go`, `Message.Thinking` and `GenerateResponse.Thinking`). The tags of a thinking that started are not sent, and they are case-sensitive. If the rendered prompt, without its trailing whitespace, ends with `<think>`, the answer starts as thinking. Otherwise the model has to write `<think>` before any other text (whitespace aside). If it writes other text first, the whole answer is content, kept as it is, later tags included. The whitespace after `<think>` and after `</think>` is dropped. Text that may still become a tag, such as a `</th` at the end of a token, is held back until later text settles it. This can take more than one token. Text still held when the answer ends, such as a cut `</thi`, is dropped, as in Ollama. A tool-call answer keeps its thinking in `message.thinking`, and calls are searched only in the answer. `/api/generate` sends a chunk for every token, as Ollama does. The `response` is empty for a token without answer text, for example a complete tag or text that the parser holds back. `/api/chat` sends no chunk for a token without thinking and answer text. With thinking off nothing changes: the text, tags included, is the content. Measured on the board (rk-sbox `api-e2e-tools`, issue #228): with thinking on, Granite 4.2 sends its thinking in `thinking`, and no `content` holds a tag. Not checked: whether the tags arrive as whole tokens. The parser handles both.
- Output on `/v1/chat/completions`: the thinking is `reasoning` in `message` and in each streamed `delta` (`openai/openai.go`, `Message.Reasoning`, `Delta.Reasoning`). A streamed chunk with both thinking and an answer or a tool call goes out as two chunks, the reasoning first (`ToStreamChunks`). The finish reason comes later, in a chunk of its own (see "Chunks of a stream on /v1").
- Input: an assistant message sent back with `thinking` reaches the chat template as `reasoning_content`, the field that many templates read. A message with its own non-empty `reasoning_content` keeps it. The renderer of Qwen3.5 reads only `thinking`. On `/v1/chat/completions`, the `reasoning` of a message becomes its `thinking`, as in Ollama. In a message whose `content` is a list, this holds only together with at least one tool call (`openai/openai.go`, `FromChatRequest`). The `reasoning` must be a string or `null`. Any other type answers 400 before the model loads, for a message of any role. Ollama rejects such a value too, when it decodes the JSON (`openai/openai.go`, `Message.Reasoning`), but with a different message. A `thinking` key sent to `/v1` is not used.
- Unlike Ollama, a request with both an invalid `think` string and a missing model answers 400, not 404: the `think` check runs before the model lookup. A `think` that is a number, object or array answers 400 in both, but Ollama's message for it is not in the pinned spec.

## Worker timeouts

Each loaded model answers through its own worker process. When the worker sends nothing within `max_seconds_waiting_worker_response` (config section `[model]`), the request fails with **HTTP 504** and the header `x-should-retry: false`:

- `/api/generate`, `/api/chat` with `"stream": false`, and with `"stream": true` before the response starts: `{"error": "The worker of model '<model>' did not answer within <n> seconds ..."}`, never the timeout text as the model's answer. Text generated before the timeout is dropped: a non-stream answer is complete or an error.
- `/v1/chat/completions`, `/v1/completions`, under the same conditions: the OpenAI error object below.
- A chat or generate request with images to an `.rkllm` model waits for the vision encoder first. The limit holds for the encoder run of all images together, and then again for the first message of the model. A timeout of the encoder is always the HTTP error, also for a stream.
- `/api/embed`, `/api/embeddings`: `{"error": "The worker of model '<model>' did not answer within <n> seconds ..."}`. With a list `input`, a timeout fails the whole request (no partial list of vectors). For an `.rkllm` model, the limit holds for each entry, and the entries after a timeout are not sent. A `.gguf` list goes to llama-server as one request.
- `/v1/embeddings`, `/v1/audio/speech`, `/v1/audio/transcriptions`, `/v1/audio/translations`, `/v1/images/generations`, and the `/v1` routes above (non-stream, or a stream before its response starts): an OpenAI error object, `{"error": {"message": "...", "type": "api_error", "param": null, "code": "timeout"}}`.

`/v1/images/generations` has no worker that stays loaded. It starts a new process for each image, and the limit holds for each image. A process that reaches the limit is stopped, although the message says that the worker can still be busy. rkllama sends the answer after the process is gone, so the 504 can come some seconds after the limit. rkllama waits at most 15 s for this. If the process still runs then, the request ends anyway, and the server log has a warning with the pid of the process.

One image request runs at a time, for all image models together. Another image request waits until all images of the first one are done. If it waits longer than `max_seconds_waiting_worker_response`, it gets the same 504, and the message says that it waited for another image request. No image is generated for it then. A request with many images can cause this. For example, at 40 s for each image, 8 images take longer than the default limit of 300 s. Ollama also puts requests into a queue when it is busy, but it takes them in the order of their arrival and has no time limit for the wait (`server/sched.go`, `processPending`). In rkllama, several image requests that wait have no fixed order.

For `.gguf` models, the same limit and the same errors hold for the wait for llama-server. This differs from Ollama, which has no time limit for a request to its llama-server (`llm/llama_server.go`, `newLlamaServerHTTPClient`). llama-server sends nothing for a non-stream request before the whole answer is ready, so the limit holds for the wait behind other requests and the whole generation together. Raise the limit for longer answers, or use a stream. llama-server starts a stream when it begins to process the prompt, and then, by default, sends a ping after each 30 s without output (`sse-ping-interval` of llama-server). From this start on, the status is 200, and a timeout ends the stream with the error line below, also if no token was sent. So a stream reaches the limit only while it waits behind other requests, or if llama-server hangs. If the limit is not above this interval, or if the ping is turned off, a long prompt can also end a stream. The key also bounds the wait for a free model slot and for llama-server to start.

`x-should-retry: false` tells the OpenAI SDKs not to retry automatically. The timed-out run of an `.rkllm` model keeps the NPU busy until it ends (the runtime cannot abort a prompt prefill), so an immediate retry would wait behind it. Not checked: whether llama-server stops the run of a `.gguf` model. A stream of an `.rkllm` model waits for the worker's first token before its response starts (on the chat routes and with an answer parser, for its first chunk), so a timeout before that is the HTTP error above. A stream that has already started keeps its status 200; a timeout then ends it with one error line instead of the final `done` chunk of a finished answer (Ollama's rule for errors while streaming). On `/v1`, `[DONE]` still follows the error line. For an `.rkllm` model, text that rkllama still holds, for example an unfinished tool call, is not sent (a worker error is treated the same). With a `.gguf` model, `/api/chat` drops the pieces of an unfinished tool call. The error line:

- `/api/generate`, `/api/chat`: `{"error": "The worker of model '<model>' did not answer within <n> seconds ..."}` as the last line.
- `/v1/chat/completions`, `/v1/completions`: `data: {"error": {"message": "...", "type": "api_error", "param": null, "code": null}}`, then `data: [DONE]` as the last event, as Ollama's `writeMidStreamError` sends (`middleware/openai.go`). The OpenAI SDKs raise the error frame as an `APIError`. Nothing follows `[DONE]`. Any other error line of an Ollama stream, such as a runtime failure, reaches a `/v1` stream the same way.

## A client that disconnects before the answer is complete

A streamed `/api/generate`, `/api/chat`, `/v1/chat/completions` or `/v1/completions` request for an rkllm model waits for the model's first token before the response starts. For a model with an answer parser, the response starts later, with the first chunk (see "Answer parsers"). During the wait for the first token, but not after it, rkllama checks every 0.25 s whether the client has closed its connection (a "stop" click on a long prompt). If it has, the request is aborted and the server log says so.

- A request that was still queued behind another one on the same model is skipped: it never runs.
- A request whose prompt the model is already processing (the prefill) still runs to the end of the prefill on the NPU: the RKLLM runtime cannot stop a running prefill. A request queued behind it on the same model waits for that, then for its own answer. On a long prompt this can take minutes.
- Exception: if the prompt has at least `prefill_drop_kill_min_tokens` tokens (config section `[model]`, default 1000, 0 turns it off), the model's worker is killed at once instead, and the next request loads the model again (reload time instead of the rest of the prefill). The worker is not killed while another request runs or waits on the model, and never for a request with images. This also holds for a non-stream request whose client leaves before the first token. A client that leaves after the first token only aborts its run, as below.
- The check needs the built-in server (werkzeug), which exposes the client socket. A client that shuts down only its sending side while it waits is taken as gone.

A non-stream `/api/generate`, `/api/chat`, `/v1/chat/completions` or `/v1/completions` request is checked the same way for its whole run, not only before the first token: the server checks the client socket each time it waits for the worker's next message. If the client has closed its connection, the request is aborted, the worker stops decoding it, and the request ends with HTTP 499 (in the error shape of the API, as for any other error) and `outcome=client gone` in the request log. A client that stays connected gets the same answer as before. A client that shuts down only its sending side (`shutdown(SHUT_WR)`) and keeps reading is taken as gone too. For a non-stream request this now holds for the whole run, so such a client gets 499 where it got an answer before.

An `/api/embed`, `/api/embeddings` or `/v1/embeddings` request for an rkllm model is checked in the same way while it waits for each vector. If the client has closed its connection, the request ends with HTTP 499 and `outcome=client gone`, and the other texts of a list `input` are not embedded. A text that already runs still ends on the NPU, because the RKLLM runtime cannot stop a running prefill. rkllama does not kill the worker for this, so `prefill_drop_kill_min_tokens` has no effect.

A `/v1/images/generations` request is checked in the same way while it waits for another image request, and once before its first image. If the client has closed its connection, the request ends with HTTP 499, and no image is generated for it. rkllama does not check the client after that, so a request that has started generates all its images, and other image requests wait for them.

`.gguf` requests are forwarded to llama-server without a check of the client socket.

A client can also close a stream of an rkllm model in the middle of the answer. This holds for `/api/chat`, `/api/generate`, `/v1/chat/completions` and `/v1/completions`. The server sees the drop when a later write to the client fails. A write can still succeed into the socket buffer after the client left. Tokens that rkllama holds back (for example a possible `<tool_call>` tag, or a whole tool call) are not written yet. So the server can see the drop one or more chunks later. It then aborts the run, so the worker stops decoding it, and the request log says `outcome=client gone`.

## Optional Debugging Mode

For troubleshooting purposes, RKLLAMA includes an optional debug mode that can be enabled when starting the server:

```bash
rkllama_server --debug
```

In debug mode, the server writes more lines to the console and to its log file `rkllama_server.log`, in the folder of the key `logs` (config section `[paths]`). These lines can contain the prompts and answers of your requests and the output of llama-server, so read them before you share a log.

Debug mode is entirely optional and not needed for normal operation.

## Stream Reliability Improvements

Recent updates have significantly improved streaming reliability:
- Enhanced "done" signaling for proper stream completion
- Fixed token tracking across streaming sessions

## Limitations

- Only core endpoints (`/api/chat` and `/api/generate`) are fully implemented
- The Create endpoint has a basic implementation, and the Pull endpoint downloads only from Hugging Face
- Some advanced Ollama formatting features are not yet supported
- Not all Ollama clients have been tested for compatibility
- OpenAI API compatibility is still in development

## Troubleshooting Tips

- Check if server is running and accessible
- Verify models are properly loaded before making requests
- Try non-streaming requests (`"stream": false`) if streaming has issues
- Ensure your Modelfile includes required `HUGGINGFACE_PATH` parameter
- For advanced troubleshooting, enable debug mode with `--debug` flag
