FROM python:3.11-slim
WORKDIR /app

# Install build deps and pip
RUN apt-get update && apt-get install -y --no-install-recommends gcc build-essential git && rm -rf /var/lib/apt/lists/*

COPY services/encoder_service/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY services/encoder_service /app

ENV PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
# In services/encoder_service/Dockerfile

FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*

# Copy service requirements
COPY requirements.txt .

# The cache mount keeps finished downloads, so a failed build doesn't start over
ENV PIP_DEFAULT_TIMEOUT=60 PIP_RETRIES=10
RUN --mount=type=cache,target=/root/.cache/pip pip install --upgrade pip

# CPU-only PyTorch: the service runs on CPU, and the default build pulls in GBs of CUDA libraries
RUN --mount=type=cache,target=/root/.cache/pip pip install torch --index-url https://download.pytorch.org/whl/cpu
RUN --mount=type=cache,target=/root/.cache/pip pip install -r requirements.txt

# Copy service-specific application code
COPY app.py health.py ./

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]

HEALTHCHECK --interval=15s --timeout=2s --start-period=10s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8000/live || exit 1
