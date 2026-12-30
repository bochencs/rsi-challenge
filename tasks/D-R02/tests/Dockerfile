FROM rsi-cpu-ml-v1
ENV PATH=/opt/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

# R4/R6: build-time installation only; no runtime acquisition.
ENV OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8 BLIS_NUM_THREADS=8
WORKDIR /tests

# The caller stages the independent environment/develop.py as develop.py in
# this separate build context. No candidate code or author solution is copied.
COPY data/ /tests/data/
COPY private/ /tests/private/
COPY develop.py grade.py test.sh /tests/
RUN chmod 0555 /tests/test.sh /tests/grade.py /tests/develop.py
