FROM python:3.11-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends build-essential libgomp1 && rm -rf /var/lib/apt/lists/*
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu128 torch==2.7.1+cu128
RUN python -m pip install --no-cache-dir numpy==1.26.4 && python -m pip check
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
RUN mkdir -p /logs/verifier /logs/artifacts /submission

ENV OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONUNBUFFERED=1
RUN python -c "import torch, triton; assert torch.__version__.split('+')[0] == '2.7.1', torch.__version__; assert torch.version.cuda == '12.8', torch.version.cuda; assert triton.__version__ == '3.3.1', triton.__version__"
RUN mkdir -p /submission /logs/artifacts /opt/task/starter
COPY . /opt/task/
RUN cp /opt/task/starter/candidate.py /submission/candidate.py
WORKDIR /submission
