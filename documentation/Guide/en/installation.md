# RKLLama Installation Guide

This guide provides step-by-step instructions to install **RKLLama**, a solution optimized for running AI and deep learning models on Rockchip devices with NPU support.

## Prerequisites

- **Hardware:** Device with Rockchip RK3588(S) or RK3576 processor
- **Operating System:** Ubuntu arm64
- **Internet Connection:** Required for downloading dependencies and models

## Installation Steps

1. **Clone the RKLLama Repository:**

```bash
   git clone https://github.com/Ftelf/rkllama
   cd rkllama
```


2. **Install RKLLama** (a virtual environment is recommended, for example conda, uv or venv):
```bash
   python -m pip install .
```

The [README](../../../README.md#docker-installation) describes the installation with Docker.

## Update

Run the commands in the folder `rkllama` of your checkout. If `git remote -v` shows another repository than `Ftelf/rkllama`, replace the checkout in place of the update. The steps are in the [README](../../../README.md#update).

- **With pip**, in the same virtual environment. Restart the server after it:

```bash
  git pull
  python -m pip install .
```

- **With Docker Compose:**

```bash
  git pull
  docker compose up --build --detach --remove-orphans
```

## Post-Installation

- **Start the Server:**

```bash
  rkllama_server --models <models_dir>
```

  A relative path starts in the working directory.

- **Access the Client:**

```bash
  rkllama_client
```
