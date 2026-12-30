FROM rsi-cpu-ml-v1

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

COPY . /tests/
RUN chmod -R go-rwx /tests && mkdir -p /logs/verifier
WORKDIR /tests

# Final evaluation uses the supplied CPU worker boundary inside the pristine,
# root-owned, offline verifier. Full FI02 integration qualification is separate.
