FROM rsi-cpu-ml-v1
ENV OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OMP_THREAD_LIMIT=4 PYTHONDONTWRITEBYTECODE=1
COPY public/ /task/public/
COPY data/ /task/data/
COPY starter/ /task/starter/
RUN mkdir -p /submission && cp /task/starter/candidate.py /submission/candidate.py
WORKDIR /submission
