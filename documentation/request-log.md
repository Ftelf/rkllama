# Reading the server log: the life of one request

Every request to one of these routes writes one **start** line and one **end** line at INFO level, with the same short random id (8 hex characters):

```
rkllama.request - INFO - request 3fa9c21e start endpoint=chat api=ollama model=qwen2.5:3b
rkllama.request - INFO - request 3fa9c21e end outcome=finished duration_ms=1840 tokens=57 prompt_tokens=214 prompt_ms=310 answer_ms=1420 tokens_per_second=40.14
```

| routes | `endpoint` | model |
|---|---|---|
| `/api/chat`, `/v1/chat/completions` | `chat` | `.rkllm` or `.gguf` |
| `/api/generate`, `/v1/completions` | `generate` | `.rkllm` or `.gguf` |
| `/api/embed`, `/api/embeddings`, `/v1/embeddings` | `embed` | `.rkllm` or `.gguf` |
| `/v1/images/generations` | `image` | RKNN |
| `/v1/audio/speech` | `speech` | RKNN |
| `/v1/audio/transcriptions` | `transcription` | RKNN |
| `/v1/audio/translations` | `translation` | RKNN |

The start line comes before the load of the model. A request that rkllama refuses before the load writes no line, for example a request with a wrong field.

Only categories, numbers and the model name are logged. Prompt text, answer text, options and error texts never are.

## Outcomes

| outcome | meaning |
|---|---|
| `finished` | the worker finished the answer. A request without text (an embed request on `/api`, `/api/generate` and `/v1/completions` without `prompt`, `/api/chat` without `messages`) only loads the model and ends with `tokens=0` |
| `token limit` | the answer was cut by `max_new_tokens` (the limit of the request or the Modelfile, or the free context if that is smaller or if there is no limit), and its `done_reason` or `finish_reason` is `length`. The worker reports no finish reason, and on RK3588 (rkllm 1.3.x) the runtime counts one token less than the limit at a cut (limits 6, 8, 12, 16 gave 5, 7, 11, 15), so this is `tokens >= max_new_tokens - 1`; a model that ends by itself on exactly that count looks the same |
| `stop text` | the answer reached a text of `stop` (the request) or `STOP` (the Modelfile), and rkllama aborted the run. Its `done_reason` or `finish_reason` is `stop` |
| `client gone` | the client closed its connection before the answer was complete. A non-stream chat or completion request and an embed request of an rkllm model show it too: the server checks the client socket while it waits for the worker (it needs the built-in werkzeug server). A `.gguf` request without a stream is never checked. `tokens` is what was read so far. For an embed request, it is the input tokens of the texts that were embedded before the server saw the drop |
| `aborted` | the worker reported empty stats although this request did not time out. A request's timeout aborts only its own run (issue #37), so this is not expected; an unverified possible cause is a run that reports all-zero stats by itself (e.g. a prompt-cache hit) |
| `timed out` | no worker message within `max_seconds_waiting_worker_response`. `tokens` is what was read before the timeout: the answer tokens of a generate or chat, or the input tokens of the entries an embed request had already embedded; `0` when nothing was read. The timeout itself is never counted. An image request also ends so if it waits too long for another image request |
| `worker dead` | the worker process exited or closed the pipe without a result |
| `error` | anything else: the worker reported an error, the model directory does not exist or has no model file (HTTP 404), the model could not be loaded (HTTP 500/503), the prompt was longer than the context (HTTP 400), an embed request that the context has no room for or that `truncate` does not allow to cut (HTTP 400), `dimensions` of an embed request was above the length of the vector (HTTP 400), a vector with NaN or Inf (HTTP 400, on `/api/embeddings` HTTP 500), an exception in the load or in the handler |

After `tokens`, the end line of a chat or generate request has four more fields from the worker's own stats. For the outcome `stop text`, rkllama counted and measured them itself:

- `prompt_tokens`: the tokens of the prompt that the runtime evaluated in `prompt_ms`, without those from the prompt cache. For a request without images, the `prompt_eval_count` and `usage.prompt_tokens` of the answer count the cached tokens too. If the runtime evaluated only one token, it reports `0`. For the outcome `stop text` it is `-` (not known).
- `prompt_ms`: the time for the prompt. For the outcome `stop text`, it includes the wait in the queue.
- `answer_ms`: the time for the answer tokens.
- `tokens_per_second`: `tokens` divided by the answer time, or `-` if the runtime reported no answer time.

The fields are absent if the worker sent no stats (an error, a timeout, a client that left, the outcome `aborted`), if the request only loaded the model, and on embed requests. `duration_ms` is the whole request, with the load of the model and the wait in the queue.

`tokens=-` means that the count is not known, for example if the model could not be loaded or the worker of a chat request died before the first token. An embed request that fails in or after a run shows the input tokens of the texts that were embedded, `0` if none.

## `.gguf`, image and audio requests

These requests have the same two lines, with these differences:

- The outcomes are only `finished`, `client gone`, `timed out`, `worker dead` and `error`. A `.gguf` request never says `token limit` or `stop text`. An answer that the limit cut is `finished`.
- `client gone`: rkllama sees only a client that leaves a `.gguf` stream before the last line, or an image request before its first image starts. rkllama sees the closed connection of a stream only when it sends a later line, so a client that leaves shortly before the last lines can still give `finished`. It does not see a client that leaves a `.gguf` request without a stream, or an audio request. Such a request ends as `finished`.
- `worker dead`: rkllama could not connect to llama-server, or the connection broke. For an image request, the image process ended without an image. That is also the outcome if the generation failed with an exception.
- `error`: also an HTTP error of llama-server or an error event in its stream. An image request with `stream` turned on has both lines and this outcome.
- `tokens`: for `.gguf`, the count comes from the usage data of llama-server: `completion_tokens`, or `prompt_tokens` for an embed request. It is `0` if the request only loaded the model, and `-` if the answer has no usage data. A stream of `/api/chat` or `/api/generate` always has `-`. A stream of `/v1/chat/completions` has a count only if the request sets `include_usage` in `stream_options`. For an image or audio request it is always `-`.
- The four fields after `tokens` are always absent.
- For an image request, `duration_ms` includes the wait for another image request.

## Following one id

The id is also sent to the worker (as the last element of the task) and used by the worker manager. For a `.gguf` or audio request, only the lines `model reused` and `loading` have it. For an image request, no other line has it. Grep for it:

```
request 3fa9c21e start endpoint=chat api=ollama model=qwen2.5:3b
request 3fa9c21e model reused model=qwen2.5:3b            (or: loading (not loaded) / loading (reload after a dead worker))
request 3fa9c21e queued model=qwen2.5:3b
request 3fa9c21e run started task=inference model=qwen2.5:3b          <- worker process
Running inference for model qwen2.5:3b...                  <- existing worker lines, no id
Aborting inference for model qwen2.5:3b...
Run of model qwen2.5:3b stopped after 93 ms (aborted=True, ...)
Could not deliver inference result for model qwen2.5:3b: the requesting client already disconnected
request 3fa9c21e run ended outcome=aborted tokens=0 model=qwen2.5:3b
request 3fa9c21e end outcome=client gone duration_ms=2210 tokens=12
```

This example is a stream whose client left after 12 tokens. The server aborts the run on the request's pipe and then closes the pipe. So the worker usually logs `run ended outcome=aborted`, and an aborted run reports `tokens=0`. The worker then sends the result of the run to the closed pipe. That send usually fails, and the worker logs the WARNING `Could not deliver inference result for model ...: the requesting client already disconnected`. The worker can also send a token after the server closed the pipe and before the worker reads the abort. Then that send fails first. The worker logs `The client of model ... disconnected during the answer (...): stopping the run` and `run ended outcome=client gone`. When the worker finds the pipe closed without an abort, it logs `The client of model ... disconnected during the answer (its end of the request pipe is closed): stopping the run` and `run ended outcome=client gone`.

A worker handles one task at a time, so every worker line between `run started` and `run ended` of an id belongs to that request. If the worker dies, the request also logs `request <id> worker exited exitcode=<n>`.

A request that timed out (or whose client left) while its task was still queued is not run: the worker logs `request <id> run skipped outcome=aborted` (or `outcome=client gone`) instead of `run started` / `run ended`. The worker's `run ended outcome=aborted` means that the request's own reader aborted the run. The reader does this on a timeout, after its client left, after a stop text, or when rkllama's own code failed in a stream (an exception in the stream, or a failure of the `/v1` converter). The request's end line then says `timed out`, `client gone`, `stop text` or `error`. After a stop text, the worker logs the same lines as in the example above, also the WARNING about a client that disconnected, although the client got its answer.

## Model lifecycle

Each unload logs one line with its reason, followed by the existing `Worker <model> stopped.` line:

```
Unloading model qwen2.5:3b (reason: idle)
```

If the process survives SIGKILL, an ERROR line with its process id replaces the `stopped` line. After the reason `dead worker`, there is no `stopped` line.

At SIGTERM or SIGINT (`docker stop`, Ctrl+C), rkllama kills all its child processes at once, also those with a running answer and those that still load a model. There is no unload task and no grace period. The log has one `Unloading model` line with the reason `shutdown` for each loaded model, and one line for all processes instead of the `stopped` lines:

```
Received signal 15, killing all child processes...
Unloading model qwen2.5:3b (reason: shutdown)
All child processes are gone.
```

Running requests and loads can add their own ERROR lines after `Received signal`. These lines come from the kill and are not a crash, and the exit code in them can be `None`.

If a process is still alive after 5 s, a WARNING line with its process id replaces the last line, and the server ends.

Reasons: `idle` (its time from `keep_alive` or `max_minutes_loaded_in_memory` is over, counted from the end of its last request; a model with a running request is never unloaded for being idle), `slot` (all NPU domains taken, idle model with the shortest `keep_alive` evicted, and of these the least recently used one), `memory` (not enough RAM or RKNN memory; a model with a running request is not evicted), `dead worker` (the worker process had died), `file type` (the type of the model folder changed after the load, for example after an `.rkllm` file was added to the folder of a `.gguf` model; the next request waits for the running requests, then unloads the model and loads the new file. If it must wait, one INFO line says so: `The file type of model <model> changed: a request waits for the running requests before the reload`), `shutdown` (server stopping), `api` (unload, delete, or a `generate` or `chat` request without text and with `keep_alive` 0; it waits for the model's running loads and requests, up to `max_seconds_waiting_worker_response`, then stops the model anyway and logs a warning. If the model still loads at this limit, the warning says so, and an `Unloading model` line follows only if the model is stopped), `prefill drop` (the client of a chat or completion request left before the first token, and its prompt has at least `prefill_drop_kill_min_tokens` tokens; the worker is killed without waiting: the kill logs `Killing worker <model> without waiting (reason: prefill drop).` at INFO, and after the lines of the unload one line names the request id, the prompt's token count and the key: `request <id>: the client of model <model> left before the first token of a prompt of <n> tokens (prefill_drop_kill_min_tokens=<key>): killed its worker (unload reason: prefill drop)`. If another request runs or waits on the model, or the model was unloaded or loaded again meanwhile, the worker is not killed, and that line ends instead with `: its worker was not killed, because another request runs or waits on the model, or the model was unloaded or loaded again meanwhile`). A load is logged by the existing `Worker for model <model> created and running...` line.

The next line of the same load has the facts of the model. A failed load has neither of these two lines. It writes one ERROR line with the same facts and with the other loaded models, after the ERROR lines with the reason:

```
Loaded model qwen2.5:3b: format=rkllm file=Qwen2.5-3B.rkllm size=3530000000 num_ctx=4096 domains=9 duration_ms=5210
Could not load model qwen3.5:4b: format=rkllm file=Qwen3.5-4B.rkllm size=4640000000 num_ctx=4096 domains=8 duration_ms=2100. Other loaded models: qwen2.5:3b (size=3530000000 num_ctx=4096 domains=9)
```

- `format`: `rkllm`, `gguf` or `rknn`.
- `file`: the path in the model folder. For an RKNN model, all `.rknn` and `.onnx` files, separated by commas. It is left out if a `.gguf` folder has no file to load, for example only an `mmproj` file.
- `size`: the bytes of all `.rkllm`, `.gguf` and `.rknn` files in the model folder, as in `/api/ps`, and not only of the loaded file. An `.onnx` file does not count.
- `num_ctx`: the context length, only for `.rkllm`. For `.gguf`, llama-server decides it.
- `domains`: the NPU domains that rkllama gave to the model.
- `duration_ms`: the time from the start of the process to the result of the load. For a failed load, it includes the stop of the process. For `.gguf`, it includes each new start with one more domain. It does not include the time to unload other models before the load.

Some loads end earlier and have none of these lines, for example if no NPU domain is free, if the Modelfile is missing or not usable, if the `config.ini` of a `.gguf` model cannot be parsed, or if the system cannot start the process of an `.rkllm` or RKNN model. A `.gguf` load writes the ERROR line also if llama-server cannot start. Image generation starts one process for each image and also has none of them.

## Not covered

A `generate` or `chat` request without text that unloads the model has no request lines, only the unload line, and no line at all if the model is neither loaded nor loading.
