FROM python:3.11-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends build-essential libgomp1 && rm -rf /var/lib/apt/lists/*
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu128 torch==2.7.1+cu128
RUN python -m pip install --no-cache-dir numpy==1.26.4 && python -m pip check
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
RUN mkdir -p /logs/verifier /logs/artifacts /submission
# Build with tests/ as context. Integration supplies runtime/evaluate.py by
# copying the public evaluator, never by copying the task root or agent assets.
WORKDIR /tests
COPY . /tests/
ENV PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
CMD ["bash", "/tests/test.sh"]
