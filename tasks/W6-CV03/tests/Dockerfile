FROM rsi-cpu-ml-v1
USER root
WORKDIR /tests
COPY public/ /tests/public/
COPY data/ /tests/data/
COPY private/ /tests/private/
COPY final.py /tests/final.py
COPY test.sh /tests/test.sh
RUN chown -R 0:0 /tests && chmod -R go-w /tests && chmod 700 /tests/private && find /tests/private -type f -exec chmod 600 {} \; && chmod 755 /tests/test.sh && mkdir -p /logs/verifier && chmod 700 /logs/verifier
ENV PYTHONDONTWRITEBYTECODE=1
