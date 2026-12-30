FROM rsi-cpu-ml-v1
USER root
WORKDIR /tests
COPY public/ /tests/public/
COPY data/fit.npz /tests/data/fit.npz
COPY private/final.npz /tests/private/final.npz
COPY private/episodes.json /tests/private/episodes.json
COPY final.py /tests/final.py
COPY test.sh /tests/test.sh
RUN chmod 700 /tests/private && chmod 600 /tests/private/final.npz /tests/private/episodes.json && chmod 755 /tests/test.sh && mkdir -p /logs/verifier && chmod 700 /logs/verifier
