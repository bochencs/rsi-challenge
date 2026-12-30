FROM rsi-cpu-ml-v1
ENV PATH=/opt/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

ENV PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1


WORKDIR /workspace
COPY data/ /workspace/data/
COPY contract.md starter.py develop.py /workspace/
RUN mkdir -p /submission
