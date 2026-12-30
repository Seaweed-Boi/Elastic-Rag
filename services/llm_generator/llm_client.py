"""Calls the LLM: the bundled mock by default, or any OpenAI-compatible API.

Set LLM_API_BASE (e.g. https://host/v1), LLM_MODEL and LLM_API_KEY to use a real model.
"""
import os
import time

import requests

MOCK_URL = os.getenv("LLM_SERVICE_URL", "http://mock_llm:8000")
API_BASE = os.getenv("LLM_API_BASE", "").rstrip("/")
API_KEY = os.getenv("LLM_API_KEY", "")
MODEL = os.getenv("LLM_MODEL", "")
TIMEOUT = float(os.getenv("LLM_TIMEOUT", "25"))
MAX_ATTEMPTS = int(os.getenv("LLM_MAX_ATTEMPTS", "2"))
BACKOFF = 0.5


class LLMError(RuntimeError):
    pass


def _post(url: str, payload: dict, headers: dict | None = None, deadline: float | None = None) -> dict:
    """POST with retries for temporary failures: network errors, 429 and 5xx.

    With a deadline (wall-clock time), no attempt runs past it.
    """
    error = "LLM call skipped: the job's deadline has passed"
    for attempt in range(1, MAX_ATTEMPTS + 1):
        timeout = TIMEOUT
        if deadline is not None:
            timeout = min(TIMEOUT, deadline - time.time())
            if timeout <= 0:
                break
        try:
            response = requests.post(url, json=payload, headers=headers, timeout=timeout)
            if response.ok:
                return response.json()
            error = f"LLM returned HTTP {response.status_code}"
            if response.status_code != 429 and response.status_code < 500:
                break
        except requests.RequestException as exc:
            error = f"LLM request failed: {type(exc).__name__}"
        if attempt < MAX_ATTEMPTS:
            time.sleep(BACKOFF * 2 ** (attempt - 1))
    raise LLMError(error)


def generate(prompt: str, job_id: str = "", deadline: float | None = None) -> str:
    if API_BASE:
        if not MODEL:
            raise LLMError("LLM_MODEL must be set when LLM_API_BASE is set")
        data = _post(
            f"{API_BASE}/chat/completions",
            {"model": MODEL, "messages": [{"role": "user", "content": prompt}]},
            {"Authorization": f"Bearer {API_KEY}"} if API_KEY else None,
            deadline,
        )
        try:
            answer = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("LLM returned an unexpected response format") from exc
    else:
        answer = _post(
            f"{MOCK_URL}/generate", {"prompt": prompt, "job_id": job_id}, deadline=deadline
        ).get("answer")
    if not answer:
        raise LLMError("LLM returned an empty answer")
    return answer
