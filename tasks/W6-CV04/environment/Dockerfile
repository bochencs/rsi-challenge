FROM python:3.11-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends build-essential libgomp1 && rm -rf /var/lib/apt/lists/*
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu128 torch==2.7.1+cu128
RUN python -m pip install --no-cache-dir numpy==1.26.4 transformers==4.46.3 tokenizers==0.20.3 safetensors==0.4.5 soundfile==0.12.1 scipy==1.14.1 librosa==0.10.2.post1 pyarrow==18.1.0 && python -m pip check
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
RUN mkdir -p /logs/verifier /logs/artifacts /submission
ENV CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
WORKDIR /task
COPY public/ /task/public/
COPY starter/ /task/starter/
COPY data/ /task/data/
COPY model/ /task/model/
RUN mkdir -p /submission

# The shared-assets bootstrap materializes the immutable model before image build.
# No task root, solution, authoring directory, private data, or model cache is copied.
