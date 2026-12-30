FROM rsi-cpu-ml-v1

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

COPY requirements.lock /task/requirements.lock
COPY public/ /task/public/
COPY data/ /task/data/
RUN python /task/public/check_install.py && python /task/public/check_staging.py
RUN mkdir -p /submission/artifacts && cp /task/public/starter/candidate.py /submission/candidate.py
WORKDIR /submission
