"""HTTP side of the LLM generator: health checks and a direct /generate endpoint."""
import time

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

load_dotenv()

from health import router as health_router  # noqa: E402
from llm_client import LLMError, generate  # noqa: E402  (reads its settings at import time)

app = FastAPI(title="LLM Generator Service", version="1.1")
app.include_router(health_router)


class GeneratorRequest(BaseModel):
    prompt: str
    job_id: str = ""


class GeneratorResponse(BaseModel):
    job_id: str
    answer: str
    latency_ms: float


@app.post("/generate", response_model=GeneratorResponse)
def generate_response(request: GeneratorRequest):
    start = time.monotonic()
    try:
        answer = generate(request.prompt, request.job_id)
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return GeneratorResponse(
        job_id=request.job_id, answer=answer, latency_ms=(time.monotonic() - start) * 1000
    )
