FROM rsi-cpu-ml-v1
COPY . /opt/task
WORKDIR /opt/task
ENV PYTHONDONTWRITEBYTECODE=1

RUN python3 /opt/task/hash_seed_check.py --output /opt/task/hash-seed-check.json
