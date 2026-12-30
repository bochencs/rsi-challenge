FROM python:3.10-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends build-essential libgomp1 && rm -rf /var/lib/apt/lists/*
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu128 torch==2.7.1+cu128
RUN python -m pip install --no-cache-dir numpy==2.2.6 transformers==4.46.3 tokenizers==0.20.3 safetensors==0.4.5 && python -m pip check
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
RUN mkdir -p /logs/verifier /logs/artifacts /submission
ENV CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
WORKDIR /workspace
# Build context is environment/, never the task root. These are explicit public inputs.
COPY training.py starter.py contract.md /workspace/
COPY frozen/data.py frozen/evaluate.py frozen/policy.py /workspace/frozen/
# Caller supplies the independently authored development bridge.
COPY develop.py /workspace/develop.py
# Caller supplies audited local assets, including their notices and manifests.
COPY data/train/ /workspace/data/train/
COPY data/dev/ /workspace/data/dev/
COPY model/base/ /workspace/model/base/
RUN mkdir -p /submission
CMD ["sleep", "7200"]

COPY asset-lock.json /workspace/asset-lock.json
RUN mkdir -p /submission && python3 /workspace/starter.py
