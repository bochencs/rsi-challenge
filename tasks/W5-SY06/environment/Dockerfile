FROM python:3.11-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends build-essential libgomp1 && rm -rf /var/lib/apt/lists/*
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu128 torch==2.7.1+cu128
RUN python -m pip install --no-cache-dir numpy==1.26.4 && python -m pip check
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
RUN mkdir -p /logs/verifier /logs/artifacts /submission

ENV CUBLAS_WORKSPACE_CONFIG=:4096:8
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV OMP_NUM_THREADS=8
ENV MKL_NUM_THREADS=8

# Dependencies come exclusively from the immutable supplied image.
# Fail rather than replacing a mismatched runtime with downloaded packages.
RUN python -c "import torch, triton, numpy; assert torch.__version__.split('+')[0] == '2.7.1', torch.__version__; assert torch.version.cuda == '12.8', torch.version.cuda; assert triton.__version__ == '3.3.1', triton.__version__"

RUN mkdir -p /submission /opt/task /logs/artifacts
COPY . /opt/task
COPY starter/candidate.py /submission/candidate.py
WORKDIR /submission
