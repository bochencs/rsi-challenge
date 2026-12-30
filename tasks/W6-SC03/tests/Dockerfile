FROM rsi-cpu-ml-v1
USER root
WORKDIR /tests
COPY public/ /tests/public/
COPY data/ /tests/data/
COPY private/ /tests/private/
COPY final.py /tests/final.py
COPY test.sh /tests/test.sh
RUN chmod -R a-w /tests && chmod 700 /tests/private && chmod 600 /tests/private/final.npz && chmod 755 /tests/test.sh
ENV PYTHONDONTWRITEBYTECODE=1
