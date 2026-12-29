# New Architecture - Version 0.0.3

## Updating the Architecture for Models Installed Before Version 0.0.3

If you have models installed with a version older than 0.0.3, follow these steps to adapt your installation to the new architecture.

---

## New Directory Structure

The new directory structure is as follows:

```
~/RKLLAMA
    └── models
        |
        |── DeepSeek-v3-7b
        |   |── Modelfile
        |   └── deepseek.rkllm
        |
        └── Llama3-7b
            |── Modelfile
            └── deepseek.rkllm
```

### Previous Architecture (Version 0.0.1)

Before the update, the structure was as follows:

```
~/RKLLAMA
    └── models
        |── llama3-7b.rkllm
        └── qwen2.5-3b.rkllm
```

---

## Move the Model Files

rkllama does not move model files. Make a folder for each model and move its `.rkllm` file into it. The name of the folder is the name of the model. For example:

```bash
cd ~/RKLLAMA/models
mkdir llama3-7b
mv llama3-7b.rkllm llama3-7b/
```

If model files are still directly in `models`, the server logs a warning with their names at its start.

---

## Error Handling

If you encounter the following error when launching a model:

```
- Modelfile not found in 'model_name' directory.
```

Create the file `Modelfile` in the folder of the model (see "Example"). `FROM` is the name of the `.rkllm` file and `HUGGINGFACE_PATH` is a HuggingFace repository. Then launch the model again:

```bash
rkllama_client run model_name
```

### Notes:
- **HUGGINGFACE_PATH**: The HuggingFace repository is required even when the model directory has a `tokenizer/` directory. On a pull of an `.rkllm` file, or else on the first chat, generate or embedding request, the tokenizer and chattemplate are downloaded from it once and saved in `tokenizer/` inside the model directory. When that directory exists, it is used instead of the download and no internet connection is needed (see the README). You can use a repository different from that of the model, as long as the tokenizer is compatible and the chattemplate meets your needs.
- For the quantized version of the `Qwen2.5-3B` model, you can use the official repository as the **HUGGINGFACE_PATH** (example: [https://huggingface.co/Qwen/Qwen2.5-3B](https://huggingface.co/Qwen/Qwen2.5-3B)).

---

## Example

For a model such as [deepseek-llm-7b-chat-rk3588-1.1.1](https://huggingface.co/c01zaut/deepseek-llm-7b-chat-rk3588-1.1.1), create the file `~/RKLLAMA/models/deepseek-llm-7b-chat-rk3588-w8a8-opt-0-hybrid-ratio-0.5/Modelfile` with this content:

```env
FROM="deepseek-llm-7b-chat-rk3588-w8a8-opt-0-hybrid-ratio-0.5.rkllm"
HUGGINGFACE_PATH="c01zaut/deepseek-llm-7b-chat-rk3588-1.1.1"
SYSTEM=""
TEMPERATURE=1.0
```

Then launch the model:

```bash
rkllama_client run deepseek-llm-7b-chat-rk3588-w8a8-opt-0-hybrid-ratio-0.5
```

The server logs will display:

```bash
FROM: deepseek-llm-7b-chat-rk3588-w8a8-opt-0-hybrid-ratio-0.5.rkllm
HuggingFace Path: c01zaut/deepseek-llm-7b-chat-rk3588-1.1.1
```

---

## In Summary

- **New Organization**: Each model now has its own folder containing a Modelfile and the `.rkllm` file.
- **Move by Hand**: Make the folder of each existing model and move its `.rkllm` file into it.
- **Modelfile Creation**: If the Modelfile is missing, create it in the folder of the model (this step is required only once for each updated model).
- **HuggingFace Integration**: The tokenizer and chattemplate come from the model's `tokenizer/` directory when it exists, otherwise they are downloaded once from the HuggingFace path and saved there. `HUGGINGFACE_PATH` is required in either case.

Please take note of these changes if you have models installed prior to version 0.0.3.