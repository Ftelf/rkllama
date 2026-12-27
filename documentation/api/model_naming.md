# Model Naming in RKLLAMA

The name of a model is the name of its folder in the models directory. RKLLAMA does not convert a name, and it does not search for a similar one.

For example, only the folder `qwen2.5:3b` is the model `qwen2.5:3b`. If there is no such folder, a chat request answers 404 `model 'qwen2.5:3b' not found`.

`m` and `m:latest` are two models. In Ollama, both names are the same model.

## Optional namespace

The model name can have a namespace in front of it, as in Ollama. The default namespace is `library`, so `library/qwen2.5:3b` and `qwen2.5:3b` are the same model. The letter case of `library` does not count.

Another namespace names another model. RKLLAMA stores no such model, so `alice/m` is never the local model `m`. If a client sends `alice/m` for the local model `m`, change the name to `m`.

| Request | `library/m` | `alice/m` |
|---|---|---|
| chat, generate, embed, `/api/show`, audio, image | `m` | 404 `model 'alice/m' not found` |
| `/api/delete`, `/rm`, `/load_model`, `/unload_model`, `/v1/models/<id>` | `m` | 404 `model 'alice/m' not found` |
| `/api/create`, the local name of a pull | `m` | 400 `Invalid model name`, and nothing is written |

The 404 of a model that does not exist also has the name of the request, for example `model 'library/x' not found`. `/unload_model` answers 400 `No model x are currently loaded.` for `x` and for `library/x`.

The check of the namespace comes before most other checks of the body. So a request with `alice/m` and another error in the body can answer the 404.

`/pull` answers 200 with the text line `Error: Invalid model name` in place of the 400.

A name with more than one `/`, with an empty part (`/m`, `library/`), with `.` or `..` as a part, or with a control character answers 400 `Invalid model name` on each of these routes. This includes a name with a host, such as `registry.ollama.ai/library/m`. One exception: `/v1/models//m` redirects to `/v1/models/m`.

## Listing Available Models

To see the names of the available models, use the `/v1/models` endpoint:

```bash
curl http://localhost:8080/v1/models
```
