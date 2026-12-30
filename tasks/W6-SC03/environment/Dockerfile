FROM rsi-cpu-ml-v1
WORKDIR /task
COPY public/ /task/public/
COPY data/ /task/data/
COPY starter/ /task/starter/
RUN mkdir -p /submission /logs/artifacts && chmod -R a+rX /task
ENV OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
