"""
Quick mock LLM service for local testing.

Answers from the top retrieved passage in the prompt, so you can see retrieval working
without a real LLM. With no passages, it falls back to canned answers by keyword.
/generate/stream sends the same answer a word at a time, as server-sent events.
"""
import json
import os
import re
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import time
from health import router as health_router
app = FastAPI(title="Mock LLM Service", version="1.0")
# Seconds per word when streaming. Empty: the whole answer takes as long as /generate's,
# so streamed and plain queries load the system alike. Set e.g. 0.05 to watch it type.
STREAM_WORD_SECONDS = os.getenv("MOCK_STREAM_WORD_SECONDS", "")

app.include_router(health_router)
class GenerateRequest(BaseModel):
    prompt: str = None
    query: str = None  # Accept both prompt and query
    job_id: str = None

class GenerateResponse(BaseModel):
    job_id: str
    answer: str
    latency_ms: float

# Mock knowledge base - deterministic responses based on keywords
MOCK_RESPONSES = {
    "recursion": "Recursion is a programming technique where a function calls itself to solve smaller instances of the same problem. It typically has a base case (where recursion stops) and a recursive case (where it calls itself). Classic examples include factorial, Fibonacci, and tree traversal.",
    "microservices": "Microservices is an architectural approach where an application is built as a collection of small, loosely coupled, independently deployable services. Each service handles a specific business function and communicates with others via APIs. Benefits include scalability, flexibility, and easier maintenance.",
    "rag": "RAG (Retrieval-Augmented Generation) is an AI technique that combines information retrieval with text generation. It retrieves relevant documents or context first, then uses that context to generate more accurate and informed responses. This reduces hallucinations and grounds responses in real data.",
    "kubernetes": "Kubernetes (K8s) is an open-source container orchestration platform that automates the deployment, scaling, and management of containerized applications. It provides features like load balancing, self-healing, rolling updates, and resource management.",
    "distributed systems": "Distributed systems consist of multiple independent computers that communicate and coordinate to achieve a common goal. They enable scalability and fault tolerance but introduce challenges like consistency, latency, and network failures.",
    "caching": "Caching stores frequently accessed data in fast-access storage (like memory) to reduce latency and load on slower storage. Common caching strategies include LRU (Least Recently Used), LFU (Least Frequently Used), and TTL (Time To Live).",
    "load balancing": "Load balancing distributes incoming requests across multiple servers to optimize resource use, maximize throughput, minimize response time, and avoid overload on any single server. Methods include round-robin, least-connections, and IP-hash.",
    "api": "An API (Application Programming Interface) defines how software components communicate. REST APIs use HTTP methods (GET, POST, PUT, DELETE) and are widely used for web services. APIs enable integration between different systems and services.",
    "database": "A database is an organized collection of structured data stored and accessed electronically. Types include relational (SQL), NoSQL (document, key-value, graph), and time-series databases. Each has different trade-offs for consistency, availability, and scalability.",
    "default": "That's an interesting question. Based on the context provided and my knowledge, I can offer the following insights: The topic you're asking about involves several key concepts related to modern software architecture and distributed systems. I'd recommend exploring the specific components and their interactions to gain a deeper understanding."
}

NO_DOCUMENTS = "(no relevant documents found)"


def top_passage(prompt: str) -> str | None:
    """The first passage of the CONTEXT section the retriever builds, if there is one."""
    if "CONTEXT:\n" not in prompt or "\n\nUSER QUESTION:" not in prompt:
        return None
    context = prompt.split("CONTEXT:\n", 1)[1].rsplit("\n\nUSER QUESTION:", 1)[0]
    passage = context.split("\n---\n", 1)[0].strip()
    return passage if passage and passage != NO_DOCUMENTS else None


def canned_answer(text: str) -> str:
    # Only look at the question, so words in the instructions or context don't match
    question = text.rsplit("USER QUESTION:", 1)[-1].lower()
    for keyword, response in MOCK_RESPONSES.items():
        if re.search(rf"\b{re.escape(keyword)}s?\b", question):
            return response
    return MOCK_RESPONSES["default"]


def thinking_seconds(answer: str) -> float:
    """Simulated processing time, 50-150 ms, to be realistic."""
    return 0.05 + (len(answer) % 100) * 0.001


def answer_for(request: GenerateRequest) -> str:
    # Support both 'prompt' and 'query' fields
    text = request.prompt or request.query or ""
    passage = top_passage(text)
    return f"(mock) From the documents: {passage}" if passage else canned_answer(text)


@app.post("/generate", response_model=GenerateResponse)
def generate_response(request: GenerateRequest):
    """
    Generate a response by matching keywords in the prompt
    against a mock knowledge base.
    """
    start_time = time.time()
    answer = answer_for(request)

    time.sleep(thinking_seconds(answer))
    
    latency_ms = (time.time() - start_time) * 1000
    
    return GenerateResponse(
        job_id=request.job_id or "",
        answer=answer,
        latency_ms=latency_ms
    )

@app.post("/generate/stream")
def generate_stream(request: GenerateRequest):
    """The same answer, one word at a time: `data: {"text": "..."}` events, then [DONE]."""
    answer = answer_for(request)
    words = re.findall(r"\S+\s*", answer)
    if STREAM_WORD_SECONDS:
        pause = float(STREAM_WORD_SECONDS)
    else:
        pause = thinking_seconds(answer) / max(len(words), 1)

    def events():
        for word in words:
            time.sleep(pause)  # like a real LLM writing
            yield f"data: {json.dumps({'text': word})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
