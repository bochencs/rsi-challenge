FROM rsi-cpu-ml-v1
ENV PATH=/opt/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1
WORKDIR /opt/verifier
# Build with tests/ as context. Caller copies the unchanged supplied features.py
# and environment/develop.py here before building. No public-context final data.
COPY features.py develop.py grade.py test.sh ./
COPY private/final.jsonl.gz ./private/final.jsonl.gz
RUN chmod 0555 /opt/verifier/test.sh && chmod 0444 /opt/verifier/*.py /opt/verifier/private/final.jsonl.gz
RUN mkdir -p /tests && ln -s /opt/verifier/test.sh /tests/test.sh
CMD ["/bin/sh", "/opt/verifier/test.sh"]
