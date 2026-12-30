FROM python:3.11-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends build-essential libgomp1 && rm -rf /var/lib/apt/lists/*
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu128 torch==2.7.1+cu128
RUN python -m pip install --no-cache-dir numpy==1.26.4 transformers==4.46.3 tokenizers==0.20.3 safetensors==0.4.5 soundfile==0.12.1 scipy==1.14.1 librosa==0.10.2.post1 pyarrow==18.1.0 && python -m pip check
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
RUN mkdir -p /logs/verifier /logs/artifacts /submission
ENV CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4

# R4/R6. Dependencies are installed during image construction, never at scoring.
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
WORKDIR /tests
COPY public/ /tests/public/
COPY private/ /tests/private/
COPY model/ /tests/model/
COPY final.py /tests/final.py
COPY test.sh /tests/test.sh
RUN chmod -R go-rwx /tests/private && chown -R root:root /tests && chmod 755 /tests/test.sh
# R3: the host mounts the locked pristine shared model read-only at /tests/model.
# No model weights are copied into this image or downloaded at runtime.
