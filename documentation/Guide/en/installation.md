# RKLLama Installation Guide

This guide provides step-by-step instructions to install **RKLLama**, a solution optimized for running AI and deep learning models on Rockchip devices with NPU support.

## Prerequisites

- **Hardware:** Device with Rockchip RK3588(S) or RK3576 processor
- **Operating System:** Ubuntu arm64
- **Internet Connection:** Required for downloading dependencies and models

## Installation Steps

1. **Clone the RKLLama Repository:**

```bash
   git clone https://github.com/notpunchnox/rkllama
   cd rkllama
```


2. **Install RKLLama** (a virtual environment is recommended, for example conda, uv or venv):
```bash
   python -m pip install .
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
