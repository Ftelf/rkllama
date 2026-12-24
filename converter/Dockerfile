FROM --platform=linux/amd64 python:3.12.16-slim

ARG TOOLKIT_VERSION=1.3.1
ARG TOOLKIT_SHA256=ba4191cd50ec6a555367df3d6a88f5827e918210d2f209a84774301427fa0add

RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.6.0 torchvision==0.21.0
COPY requirements.txt /opt/converter/
# Packages without a wheel build with the pinned setuptools
RUN pip install --no-cache-dir $(grep -E "^(setuptools|wheel)==" /opt/converter/requirements.txt) \
 && pip install --no-cache-dir --no-build-isolation -r /opt/converter/requirements.txt
# By default, the setup of auto_gptq builds a CUDA extension
RUN BUILD_CUDA_EXT=0 pip install --no-cache-dir --no-deps --no-build-isolation auto_gptq==0.7.1
# The toolkit writes temporary files into its own lib folder, and docker run --user has no root rights
RUN pip install --no-cache-dir --no-deps "rkllm-toolkit @ https://github.com/airockchip/rknn-llm/raw/release-v${TOOLKIT_VERSION}/rkllm-toolkit/packages/rkllm_toolkit-${TOOLKIT_VERSION}-cp312-cp312-linux_x86_64.whl#sha256=${TOOLKIT_SHA256}" \
 && pip check \
 && chmod a+rwx "$(python -c 'import rkllm; print(rkllm.__path__[0])')/lib" \
 && python -c "import rkllm.api"

ENV TOOLKIT_VERSION=${TOOLKIT_VERSION} \
    HF_HOME=/tmp/huggingface \
    HF_HUB_DISABLE_TELEMETRY=1 \
    PYTHONUNBUFFERED=1
# The files keep the mode that they have on the host, and docker run --user has no root rights
COPY --chmod=644 convert.py prompts.txt /opt/converter/
WORKDIR /work
ENTRYPOINT ["python", "/opt/converter/convert.py"]
