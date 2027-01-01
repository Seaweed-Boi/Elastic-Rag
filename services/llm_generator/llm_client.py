"""Calls the LLM: the bundled mock by default, or any OpenAI-compatible API.

Set LLM_API_BASE (e.g. https://host/v1), LLM_MODEL and LLM_API_KEY to use a real model.
`generate` returns the whole answer; `generate_stream` yields it in pieces as it is written.
"""
import json
import os
import time
from collections.abc import Iterator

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


def _request(
    url: str, payload: dict, headers: dict | None = None, deadline: float | None = None,
    stream: bool = False,
) -> requests.Response:
    """POST with retries for temporary failures: network errors, 429 and 5xx.

    With a deadline (wall-clock time), no attempt runs past it. When streaming, the
    timeout is the longest wait for the next piece, and retries end once a response
    arrives: an answer half sent can't be taken back.
    """
    error = "LLM call skipped: the job's deadline has passed"
    for attempt in range(1, MAX_ATTEMPTS + 1):
        timeout = TIMEOUT
        if deadline is not None:
            timeout = min(TIMEOUT, deadline - time.time())
            if timeout <= 0:
                break
        try:
            response = requests.post(url, json=payload, headers=headers, timeout=timeout, stream=stream)
            if response.ok:
                return response
            response.close()
            error = f"LLM returned HTTP {response.status_code}"
            if response.status_code != 429 and response.status_code < 500:
                break
        except requests.RequestException as exc:
            error = f"LLM request failed: {type(exc).__name__}"
        if attempt < MAX_ATTEMPTS:
            time.sleep(BACKOFF * 2 ** (attempt - 1))
    raise LLMError(error)


def _post(url: str, payload: dict, headers: dict | None = None, deadline: float | None = None) -> dict:
    return _request(url, payload, headers, deadline).json()


def _api_headers() -> dict | None:
    return {"Authorization": f"Bearer {API_KEY}"} if API_KEY else None


def _events(response: requests.Response, deadline: float | None) -> Iterator[dict]:
    """The JSON of each server-sent event, until the stream ends or sends [DONE]."""
    with response:
        for line in response.iter_lines(decode_unicode=True):
            if deadline is not None and time.time() > deadline:
                raise LLMError("LLM stopped: the job's deadline has passed")
            if not line or not line.startswith("data:"):
                continue  # blank separators, comments and other fields
            data = line[5:].strip()
            if data == "[DONE]":
                return
            try:
                yield json.loads(data)
            except ValueError as exc:
                raise LLMError("LLM sent a malformed stream event") from exc


def generate_stream(prompt: str, job_id: str = "", deadline: float | None = None) -> Iterator[str]:
    """Yield the answer in pieces as the LLM writes them. Raises LLMError on failure."""
    if API_BASE:
        if not MODEL:
            raise LLMError("LLM_MODEL must be set when LLM_API_BASE is set")
        response = _request(
            f"{API_BASE}/chat/completions",
            {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "stream": True},
            _api_headers(), deadline, stream=True,
        )

        def piece(event: dict) -> str | None:
            choices = event.get("choices") or [{}]  # some APIs end with a usage-only event
            return (choices[0].get("delta") or {}).get("content")
    else:
        response = _request(
            f"{MOCK_URL}/generate/stream", {"prompt": prompt, "job_id": job_id}, deadline=deadline,
            stream=True,
        )

        def piece(event: dict) -> str | None:
            return event.get("text")

    wrote = False
    try:
        for event in _events(response, deadline):
            text = piece(event)
            if text:
                wrote = True
                yield text
    except requests.RequestException as exc:
        raise LLMError(f"LLM stream failed: {type(exc).__name__}") from exc
    if not wrote:
        raise LLMError("LLM returned an empty answer")


def generate(prompt: str, job_id: str = "", deadline: float | None = None) -> str:
    if API_BASE:
        if not MODEL:
            raise LLMError("LLM_MODEL must be set when LLM_API_BASE is set")
        data = _post(
            f"{API_BASE}/chat/completions",
            {"model": MODEL, "messages": [{"role": "user", "content": prompt}]},
            _api_headers(),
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
