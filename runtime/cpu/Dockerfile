FROM python:3.12.3-slim-bookworm
ENV PATH="/opt/venv/bin:${PATH}" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
COPY requirements.txt /tmp/requirements.txt
RUN python -m venv /opt/venv && pip install --no-cache-dir --only-binary=:all: -r /tmp/requirements.txt && pip check
RUN mkdir -p /submission /logs/verifier /logs/artifacts
