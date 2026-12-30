FROM rsi-cpu-ml-v1
COPY . /tests
WORKDIR /tests
ENV PYTHONDONTWRITEBYTECODE=1

RUN python3 /tests/hash_seed_check.py --output /tests/hash-seed-check.json
