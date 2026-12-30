FROM rsi-cpu-ml-v1
ENV PATH=/opt/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=8 \
    OPENBLAS_NUM_THREADS=8 \
    MKL_NUM_THREADS=8


WORKDIR /workspace
# The caller supplies the pristine feature/evaluation sources and public assets.
# Explicit file copies exclude final data, authoring files, and reference code.
COPY features.py develop.py starter.py contract.md /workspace/
COPY data/train.jsonl.gz data/dev.jsonl.gz /workspace/data/
RUN mkdir -p /submission
