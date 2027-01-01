"""Chat UI for the RAG pipeline: asks the API gateway and shows each answer with its sources."""
import os

import requests
import streamlit as st

API_GATEWAY_URL = os.getenv("API_GATEWAY_URL", "http://localhost:8000")
API_KEY = os.getenv("API_KEY", "")  # needed when the gateway has API_KEYS set
HEADERS = {"Authorization": f"Bearer {API_KEY}"} if API_KEY else {}
QUERY_TIMEOUT = 65  # a little longer than the gateway's own 60 s limit

st.set_page_config(page_title="RAG Chat", page_icon="💬")


def backend_status() -> tuple[bool, str]:
    """Whether the gateway can take queries, from its /ready check."""
    try:
        response = requests.get(f"{API_GATEWAY_URL}/ready", timeout=3)
    except requests.RequestException:
        return False, f"Cannot reach {API_GATEWAY_URL}"
    if response.ok:
        return True, "Ready"
    try:
        checks = response.json().get("checks", {})
        down = [name for name, check in checks.items() if check.get("status") != "ok"]
    except ValueError:
        down = []
    return False, f"Not ready: {', '.join(down)}" if down else f"HTTP {response.status_code}"


def error_text(response: requests.Response) -> str:
    """The gateway's error message (FastAPI's "detail"), or the raw body."""
    try:
        detail = response.json().get("detail")
    except ValueError:
        detail = None
    if isinstance(detail, list):  # validation errors
        detail = "; ".join(item.get("msg", str(item)) for item in detail)
    return f"{response.status_code}: {detail or response.text[:300]}"


def ask(query: str) -> dict:
    """One chat message for the answer, or for what went wrong."""
    try:
        response = requests.post(
            f"{API_GATEWAY_URL}/query", json={"query": query}, headers=HEADERS,
            timeout=QUERY_TIMEOUT,
        )
    except requests.Timeout:
        return {"role": "assistant", "error": "The request timed out. The backend may be overloaded."}
    except requests.ConnectionError:
        return {
            "role": "assistant",
            "error": f"Cannot reach the backend at {API_GATEWAY_URL}. Is Docker Compose running?",
        }
    if response.status_code == 401:
        return {"role": "assistant", "error": "The gateway needs an API key: set CLIENT_API_KEY to one of its API_KEYS."}
    if response.status_code == 429:
        wait = response.headers.get("Retry-After", "a few")
        return {"role": "assistant", "error": f"Rate limit reached. Try again in {wait} seconds."}
    if not response.ok:
        return {"role": "assistant", "error": f"The backend returned {error_text(response)}"}
    data = response.json()
    return {
        "role": "assistant",
        "content": data.get("answer", ""),
        # With scores where the gateway gives them, else just the text
        "sources": data.get("sources") or [{"text": text} for text in data.get("retrieved_docs", [])],
        "latency_ms": data.get("latency_ms"),
        "worker": data.get("answered_by"),
    }


def source_label(number: int, source: dict) -> str:
    """"Passage 1 · similarity 0.62 · corpus.txt, chunk 4", with whatever the gateway reported."""
    parts = [f"Passage {number}"]
    if source.get("score") is not None:
        parts.append(f"similarity {source['score']:.2f}")
    origin = [source["document"]] if source.get("document") else []
    if source.get("chunk") is not None:
        origin.append(f"chunk {source['chunk']}")
    if origin:
        parts.append(", ".join(origin))
    return " · ".join(parts)


def show(message: dict) -> None:
    with st.chat_message(message["role"]):
        if message.get("error"):
            st.error(message["error"])
            return
        # Markdown never renders raw HTML here (no unsafe_allow_html), so answers and
        # documents can't inject any into the page
        st.markdown(message["content"])
        if message["role"] != "assistant":
            return
        sources = message.get("sources") or []
        if sources:
            with st.expander(f"Sources ({len(sources)})"):
                for number, source in enumerate(sources, 1):
                    st.caption(source_label(number, source))
                    st.markdown(source["text"])
        else:
            st.caption("No matching passages were found in the documents.")
        if message.get("latency_ms") is not None:
            st.caption(f"{message['latency_ms']:.0f} ms · answered by worker {message['worker']}")


with st.sidebar:
    st.title("RAG Chat")
    ready, status = backend_status()
    (st.success if ready else st.warning)(f"Backend: {status}")
    st.caption(API_GATEWAY_URL)
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    show(message)

if query := st.chat_input("Ask a question about your documents"):
    question = {"role": "user", "content": query}
    st.session_state.messages.append(question)
    show(question)
    with st.spinner("Thinking..."):
        answer = ask(query)
    st.session_state.messages.append(answer)
    show(answer)
