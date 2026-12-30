FROM rsi-cpu-ml-v1
ENV OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 PYTHONNOUSERSITE=1
WORKDIR /tests
COPY develop.py student_inference.py scorer.py final.py test.sh /tests/
COPY assets/corpora/ /tests/assets/corpora/
COPY private/data/queries/ /tests/private/data/queries/
COPY private/data/qrels/ /tests/private/data/qrels/
RUN chmod 0555 /tests/test.sh && chmod 0444 /tests/develop.py /tests/student_inference.py /tests/scorer.py /tests/final.py
