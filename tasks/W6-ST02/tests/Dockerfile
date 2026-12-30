FROM rsi-cpu-ml-v1
ENV OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
COPY public/ /task/public/
COPY data/ /task/data/
COPY private/ /tests/private/
COPY final.py test.sh /tests/
WORKDIR /tests
