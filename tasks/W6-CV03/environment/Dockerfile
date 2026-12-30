FROM rsi-cpu-ml-v1

# Host-provided, qualified CPU runtime; do not resolve dependencies online.
RUN /opt/venv/bin/python -c "import sys,numpy,scipy,sklearn; assert sys.version_info[:3] == (3,12,3); assert numpy.__version__ == '2.2.6'; assert scipy.__version__ == '1.15.3'; assert sklearn.__version__ == '1.7.2'"

ENV PATH=/opt/venv/bin:/usr/bin:/bin \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=4 \
    OPENBLAS_NUM_THREADS=4 \
    MKL_NUM_THREADS=4 \
    NUMEXPR_NUM_THREADS=4 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

# This context is environment/, never the task root. Host assembly supplies
# public runtime/evaluation files and materializes the actual feature assets.
COPY public/ /task/public/
COPY starter/ /task/starter/
COPY data/train.npz /task/data/train.npz
COPY data/dev.npz /task/data/dev.npz
COPY data/manifest.json /task/data/manifest.json
RUN mkdir -p /submission && chmod -R a+rX /task
WORKDIR /submission
