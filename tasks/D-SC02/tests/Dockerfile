FROM rsi-cpu-ml-v1
# Separate tests/ build context. Integration supplies these three public copies;
# private arrays and provenance are provisioned only into the verifier runtime.
COPY runtime/ /tests/runtime/
COPY score.py test.sh /tests/
ENV OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8 BLIS_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
RUN chmod 755 /tests/test.sh
WORKDIR /tests

COPY data /data
