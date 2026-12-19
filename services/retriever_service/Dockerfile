FROM python:3.11-slim

WORKDIR /app

# The cache mount keeps finished downloads, so a failed build doesn't start over
ENV PYTHONUNBUFFERED=1 PIP_DEFAULT_TIMEOUT=60 PIP_RETRIES=10
COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip pip install -r requirements.txt

COPY worker.py ./

CMD ["python", "worker.py"]
