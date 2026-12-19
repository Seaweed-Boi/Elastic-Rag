#!/bin/sh
# Run the HTTP API (health checks) in the background and the queue worker in the foreground
uvicorn app:app --host 0.0.0.0 --port 8000 &
exec python worker.py
