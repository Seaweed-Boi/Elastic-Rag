"""Health endpoints. /live: the process is up. /ready: it can do its job right now.

The service defines /ready itself, from checks only it can run, and answers with
ready_response(). Each service has its own copy, since images only get their own folder.
"""
import time

from fastapi import APIRouter
from fastapi.responses import JSONResponse

router = APIRouter()
SERVICE_NAME = "mock_llm"


@router.get("/live")
async def live():
    return {"status": "ok", "service": SERVICE_NAME, "ts": time.time()}


def ready_response(checks: dict[str, dict]) -> JSONResponse:
    """200 when every check is ok, else 503, so health checks and scripts can rely on it."""
    ok = all(check["status"] == "ok" for check in checks.values())
    return JSONResponse(
        status_code=200 if ok else 503,
        content={"status": "ok" if ok else "down", "service": SERVICE_NAME, "checks": checks},
    )


@router.get("/ready")
async def ready():
    return ready_response({})  # no dependencies
