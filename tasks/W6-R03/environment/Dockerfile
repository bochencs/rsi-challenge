FROM rsi-cpu-ml-v1
ENV PATH=/opt/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

ENV PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_NUM_THREADS=8 \
    OPENBLAS_NUM_THREADS=8 \
    MKL_NUM_THREADS=8 \
    NUMEXPR_NUM_THREADS=8


WORKDIR /workspace
# Build with environment/ as the context. The caller stages only public data
# and its independently authored development evaluator in this context.
COPY data/ /workspace/data/
COPY contract.md starter.py develop.py /workspace/
RUN mkdir -p /submission
