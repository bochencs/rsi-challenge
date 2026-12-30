FROM python:3.10-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends build-essential libgomp1 && rm -rf /var/lib/apt/lists/*
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu128 torch==2.7.1+cu128
RUN python -m pip install --no-cache-dir numpy==2.2.6 transformers==4.46.3 tokenizers==0.20.3 safetensors==0.4.5 && python -m pip check
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
RUN mkdir -p /logs/verifier /logs/artifacts /submission
ENV CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
WORKDIR /tests
# Build with tests/ as context. These are caller-sealed trusted assets.
# Do not add /submission to the image or put private assets in the agent image.
COPY grade.py training.py test.sh /tests/
COPY frozen/ /tests/frozen/
COPY data/train/ /tests/data/train/
COPY model/base/ /tests/model/base/
COPY private/ /tests/private/
RUN chmod 0555 /tests/test.sh /tests/grade.py \
    && chmod -R a-w /tests/training.py /tests/frozen /tests/data /tests/model /tests/private
# The controller must provide one real GPU, the stated resource limits,
# --network=none, and a read-only data-only /submission mount.
CMD ["bash", "/tests/test.sh"]
