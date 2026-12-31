# Hugging Face to RKLLM converter

This tool converts a text model from Hugging Face into a complete model folder for RKLLama. It uses [rkllm-toolkit](https://github.com/airockchip/rknn-llm/tree/release-v1.3.1) 1.3.1 from Rockchip, the version of the runtime in RKLLama.

Run the tool on a PC or a Mac, not on the board. The toolkit exists only for x86_64 Linux.

## Requirements

- Docker. The tool was tested only on a Mac with Apple silicon. Linux and Windows hosts are not tested. On a Mac with Apple silicon, turn on Rosetta for x86_64/amd64 emulation in the settings of Docker Desktop.
- Memory for Docker: about 12 GB for each billion parameters of the model is a careful estimate. If the container has less, the tool prints a warning before the step `convert`. `Qwen/Qwen3.5-2B` failed with 16 GiB and passed with 32 GiB. `Qwen/Qwen3-0.6B` used about 4 GiB.
- Disk space for the image (about 3 GB), the source model and the converted model. For `Qwen/Qwen3-0.6B`, the source model has 1.5 GB and the converted model has 1 GB. The step `convert` also needs 1 GiB of free space on the disk of Docker for temporary files. If less is free, the step stops at its start.
- Time: `Qwen/Qwen3-0.6B` took about 30 minutes on a Mac with Apple silicon.

## Convert a model

Get the repository and run the tool in its root folder:

```bash
git clone https://github.com/Ftelf/rkllama
cd rkllama
docker build --platform linux/amd64 -t rkllm-converter converter
docker run --rm --platform linux/amd64 -v "$PWD/work:/work" rkllm-converter Qwen/Qwen3-0.6B
```

On Linux, add `--user "$(id -u):$(id -g)"` after `--rm` and create the folder `work` first. The files then belong to your user.

The tool does these steps:

| Step | Result in `work/` |
|---|---|
| `download` | `source/`: the model files at one commit of the Hugging Face repository |
| `calibrate` | `calibration/`: the answers of the model to sample prompts. The toolkit uses them to choose the number ranges for the quantization. |
| `convert` | `out/<name>/<name>.rkllm`, where `<name>` is for example `Qwen3-0.6B-w8a8-rk3588`. The file `out/<name>/conversion.json` records the settings. The tool uses it to recognize a finished conversion and the owner of the model. The board does not need it. |
| `setup` | `out/<name>/Modelfile` and `out/<name>/tokenizer/` |

If a step fails, correct the cause and run the same command again. The tool does not repeat finished steps. To run one step only, add `--step <name>`. The step `setup` always runs again and replaces the `Modelfile` and the folder `tokenizer/`.

`<name>` contains only the model name, the quantization type and the target. A conversion with another commit, other `--prompts` or another toolkit version replaces the earlier folder, so copy the earlier folder first. The default `--revision main` means the newest commit: if the repository has a new commit, the same command converts the model again. To stay on one commit, give its hash with `--revision`. If the folder holds a model of another owner, the tool stops. If the folder has no `conversion.json`, the tool cannot know the owner and replaces the folder.

Only one conversion at a time can use a `work` folder. A second one stops with a message. If the tool prints `Cannot lock`, it cannot find a second conversion, so do not start one.

## Copy the model to the board

Copy the folder from `work/out/` into the models directory of RKLLama:

```bash
scp -r work/out/Qwen3-0.6B-w8a8-rk3588 <user>@<board>:<models directory>/
```

The folder name is the model name in RKLLama. You can rename the folder. The board does not download a tokenizer, because the folder contains it. Then start a chat on the board, where the [RKLLama server](../README.md) must run: `rkllama_client run Qwen3-0.6B-w8a8-rk3588`.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--target` | `rk3588` | `rk3588` or `rk3576`. A model for `rk3576` is not tested. |
| `--quant` | `w8a8` | Quantization type. RK3588: `w8a8`, `w8a8_g128`, `w8a8_g256`, `w8a8_g512`. RK3576: `w8a8`, `w4a16`, `w4a16_g32`, `w4a16_g64`, `w4a16_g128`. For a type with `_g<size>`, the size must divide the output dimension of each linear layer of the model. If it does not, the step `convert` fails. Only `w8a8` for RK3588 is tested. |
| `--context` | `4096` | `NUM_CTX` in the `Modelfile`. The converted file accepts up to 16384 tokens, so you can change `NUM_CTX` later without a new conversion. If the model supports less context, the tool uses the limit of the model. |
| `--prompts` | `prompts.txt` in this folder | Calibration prompts in a UTF-8 text file, one on each line. The default prompts are in English. `docker build` copies them into the image, so build the image again after you change this file. Your file replaces the default prompts. Use prompts that are similar to your use of the model, in a language that the model knows well. |
| `--revision` | `main` | Branch, tag or commit of the Hugging Face repository |
| `--step` | all steps | `download`, `calibrate`, `convert` or `setup` |

The path for `--prompts` is a path in the container. Put the file into `work/` and use `--prompts /work/<file>`. If you use your own prompts, read the answers in `work/calibration/`. They show if the model understood the prompts. Each answer stops after 128 tokens, so a long answer is not complete.

## Models with restricted access

Accept the license of the model on its Hugging Face page. Export the variable `HF_TOKEN` in your shell, then add `-e HF_TOKEN` after `--rm` in the `docker run` command. The tool uses the token only for Hugging Face and does not save it. The download of a model with restricted access is not tested.

## Limits

The tool converts text models that have `.safetensors` files and a chat template. rkllm-toolkit must support the architecture of the model: see "Support Models" in the [README of Rockchip](https://github.com/airockchip/rknn-llm/blob/release-v1.3.1/README.md). This tool does not convert all models of that list. For example, it refuses `internlm/internlm2-chat-1_8b`, `openbmb/MiniCPM4-0.5B` and `Tele-AI/TeleChat2-3B`, because they need their own Python code. Only the converted model `Qwen/Qwen3-0.6B` was tested on the board.

The tool does not convert:

- the vision or audio part of a multimodal model
- embedding models
- LoRA adapters
- `.gguf` files
- models that need their own Python code from Hugging Face
- models whose tokenizer does not work correctly in the container

If a model has no chat template, needs its own Python code or has such a tokenizer, the tool stops before it downloads the weights. It also stops there if rkllm-toolkit refuses the architecture of the model.
