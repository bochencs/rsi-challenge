FROM rsi-cpu-ml-v1
ENV PATH=/opt/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=8 \
    OPENBLAS_NUM_THREADS=8 \
    MKL_NUM_THREADS=8 \
    NUMEXPR_NUM_THREADS=8
WORKDIR /tests
COPY private /tests/private
COPY develop.py /tests/develop.py
COPY grade.py /tests/grade.py
COPY test.sh /tests/test.sh
RUN chmod 0555 /tests/test.sh && chmod 0444 /tests/develop.py /tests/grade.py && mkdir -p /logs/verifier
CMD ["/bin/sh", "/tests/test.sh"]
