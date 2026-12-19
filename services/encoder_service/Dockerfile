FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*

# The cache mount keeps finished downloads, so a failed build doesn't start over
ENV PYTHONUNBUFFERED=1 PIP_DEFAULT_TIMEOUT=60 PIP_RETRIES=10
COPY requirements.txt .

# CPU-only PyTorch: the service runs on CPU, and the default build pulls in GBs of CUDA libraries
RUN --mount=type=cache,target=/root/.cache/pip pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
RUN --mount=type=cache,target=/root/.cache/pip pip install -r requirements.txt

COPY app.py health.py ./

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
