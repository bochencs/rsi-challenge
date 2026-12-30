FROM rsi-cpu-ml-v1
ENV OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 BLIS_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8
COPY requirements.lock /tmp/requirements.lock
RUN pip install --no-deps --require-hashes --only-binary=:all: -r /tmp/requirements.lock
COPY data/ /task/data/
COPY public/ /task/public/
COPY starter/ /task/starter/
RUN python /task/public/check_release.py && \
    python /task/public/baseline_cache.py build --public /task/public --data /task/data --output /task/baseline-control && \
    python /task/public/baseline_cache.py starter --public /task/public --output /task/starter && \
    cp /task/starter/* /submission/
WORKDIR /submission
