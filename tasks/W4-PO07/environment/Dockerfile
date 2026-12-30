FROM python:3.11-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends build-essential libgomp1 && rm -rf /var/lib/apt/lists/*
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu128 torch==2.7.1+cu128
RUN python -m pip install --no-cache-dir numpy==1.26.4 transformers==4.46.3 tokenizers==0.20.3 safetensors==0.4.5 && python -m pip check
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
RUN mkdir -p /logs/verifier /logs/artifacts /submission
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
COPY model/ /task/model/
COPY public/ /task/public/
COPY data/ /task/data/
COPY starter/ /task/starter/
COPY adapters/ /task/adapters/
RUN mkdir -p /submission
WORKDIR /submission
