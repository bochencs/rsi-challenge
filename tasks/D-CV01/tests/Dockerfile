FROM rsi-cpu-ml-v1
USER root
COPY public/ /tests/public/
COPY data/ /tests/data/
COPY private/ /tests/private/
COPY final.py /tests/final.py
COPY test.sh /tests/test.sh
RUN chmod -R go-w /tests && chmod 700 /tests/private /tests/data && chmod -R go-rwx /tests/private /tests/data && chmod 755 /tests/test.sh && mkdir -p /logs/verifier && chmod 700 /logs/verifier
WORKDIR /tests
