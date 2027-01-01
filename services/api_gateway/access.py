"""Who may query the gateway, and how often.

API keys: set API_KEYS to a comma-separated list. Clients then send one, either as
"Authorization: Bearer <key>" or as "X-API-Key: <key>". Keys in ADMIN_API_KEYS may also
add, replace and delete documents; other keys may only query and list them. With no keys of either kind set,
anyone who can reach the gateway may do everything (fine on localhost, where Compose
publishes it).

Rate limit: set RATE_LIMIT_PER_MINUTE to cap the queries each client makes in any
60-second window; 0 turns it off. A client is its API key, or its IP address when no keys
are set. The counts live in Redis, so several gateways would share them.
"""
import hashlib
import hmac
import math
import os
import time
import uuid

from fastapi import Depends, HTTPException, Request
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer
from prometheus_client import Counter


def _keys(variable: str) -> list[str]:
    return [key.strip() for key in os.getenv(variable, "").split(",") if key.strip()]


API_KEYS = _keys("API_KEYS")
ADMIN_API_KEYS = _keys("ADMIN_API_KEYS")
RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "0"))
WINDOW_SECONDS = 60

rejected = Counter("api_gateway_rejected_total", "Requests refused before running", ["reason"])

# Both optional here, so a missing key gets our 401 rather than FastAPI's 403
KEY_DESCRIPTION = "An API key from API_KEYS or ADMIN_API_KEYS"
bearer = HTTPBearer(auto_error=False, description=KEY_DESCRIPTION)
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False, description=KEY_DESCRIPTION)


def key_id(key: str) -> str:
    """A stable name for a key, for Redis and logs, that doesn't reveal the key."""
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def auth_enabled() -> bool:
    return bool(API_KEYS or ADMIN_API_KEYS)


def _matches(key: str | None, keys: list[str]) -> bool:
    # Compare with every key, in constant time, so timing reveals nothing about them
    matched = False
    for valid in keys:
        matched |= bool(key) and hmac.compare_digest(key.encode(), valid.encode())
    return matched


def _identify(request: Request, credentials, header_key) -> tuple[str, bool]:
    """The client making this request, and whether it may change documents.

    The client is its key's id, or its IP when auth is off.
    """
    if not auth_enabled():
        return f"ip:{request.client.host if request.client else 'unknown'}", True
    key = credentials.credentials if credentials else header_key
    admin = _matches(key, ADMIN_API_KEYS)
    if not admin and not _matches(key, API_KEYS):
        rejected.labels(reason="unauthorized").inc()
        raise HTTPException(
            status_code=401,
            detail="Missing or invalid API key",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return f"key:{key_id(key)}", admin


def authenticate(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
    header_key: str | None = Depends(api_key_header),
) -> str:
    """For querying: any valid key, of either kind."""
    return _identify(request, credentials, header_key)[0]


def authenticate_admin(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
    header_key: str | None = Depends(api_key_header),
) -> str:
    """For changing documents: a key from ADMIN_API_KEYS."""
    client, admin = _identify(request, credentials, header_key)
    if not admin:
        rejected.labels(reason="forbidden").inc()
        raise HTTPException(
            status_code=403, detail="This API key may not change documents (see ADMIN_API_KEYS)",
        )
    return client


async def check_rate_limit(redis_client, client: str, now: float | None = None) -> None:
    """Raise 429 if the client already made RATE_LIMIT_PER_MINUTE queries in the last minute.

    A sliding window: each query is a member of a sorted set scored by its time. One
    transaction drops the ones older than the window, adds this one and counts; a
    rejected query is removed again, so it doesn't count against the client.
    """
    limit = RATE_LIMIT_PER_MINUTE
    if limit <= 0:
        return
    now = time.time() if now is None else now
    key = f"ratelimit:{client}"
    member = f"{now}:{uuid.uuid4().hex}"
    pipe = redis_client.pipeline()  # MULTI/EXEC: no other request's commands in between
    pipe.zremrangebyscore(key, "-inf", now - WINDOW_SECONDS)
    pipe.zadd(key, {member: now})
    pipe.zcard(key)
    pipe.zrange(key, 0, 0, withscores=True)
    pipe.expire(key, WINDOW_SECONDS)
    _, _, count, oldest, _ = await pipe.execute()
    if count <= limit:
        return
    await redis_client.zrem(key, member)
    rejected.labels(reason="rate_limited").inc()
    # Seconds until the oldest query in the window leaves it
    retry_after = max(1, math.ceil(oldest[0][1] + WINDOW_SECONDS - now))
    raise HTTPException(
        status_code=429,
        detail=f"Rate limit exceeded: at most {limit} queries per minute",
        headers={"Retry-After": str(retry_after)},
    )
