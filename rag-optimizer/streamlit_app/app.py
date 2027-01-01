"""Chat UI for the RAG pipeline: asks the API gateway and shows each answer with its sources.

Answers appear as they are written, from the gateway's /query/stream.
"""
import itertools
import json
import os

import requests
import streamlit as st

API_GATEWAY_URL = os.getenv("API_GATEWAY_URL", "http://localhost:8000")
API_KEY = os.getenv("API_KEY", "")  # needed when the gateway has API_KEYS set
HEADERS = {"Authorization": f"Bearer {API_KEY}"} if API_KEY else {}
# The gateway sends something at least every 15 s, and gives up on a query after 60 s
CONNECT_TIMEOUT, READ_TIMEOUT = 5, 30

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


def refusal(response: requests.Response) -> str:
    """What to tell the user when the gateway refuses the query."""
    if response.status_code == 401:
        return "The gateway needs an API key: set CLIENT_API_KEY to one of its API_KEYS."
    if response.status_code == 429:
        wait = response.headers.get("Retry-After", "a few")
        return f"Rate limit reached. Try again in {wait} seconds."
    return f"The backend returned {error_text(response)}"


def events(response: requests.Response):
    """The (event, data) pairs of the gateway's server-sent events."""
    event = None
    for line in response.iter_lines(decode_unicode=True):
        if line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            yield event, json.loads(line[5:])
        elif not line:
            event = None


def ask(query: str) -> dict:
    """Stream the answer into the page, and return it as a chat message for the history."""
    message = {"role": "assistant", "content": ""}
    try:
        response = requests.post(
            f"{API_GATEWAY_URL}/query/stream", json={"query": query}, headers=HEADERS,
            stream=True, timeout=(CONNECT_TIMEOUT, READ_TIMEOUT),
        )
    except requests.ConnectionError:
        message["error"] = f"Cannot reach the backend at {API_GATEWAY_URL}. Is Docker Compose running?"
        return message
    except requests.Timeout:
        message["error"] = "The backend did not answer. It may be overloaded."
        return message
    with response:
        if not response.ok:
            message["error"] = refusal(response)
            return message

        def pieces():
            for event, data in events(response):
                if event == "start":
                    message["sources"] = data.get("sources", [])
                elif event == "delta":
                    message["content"] += data["text"]
                    yield data["text"]
                elif event == "done":
                    message.update(
                        content=data.get("answer", message["content"]),
                        sources=data.get("sources") or message.get("sources", []),
                        latency_ms=data.get("latency_ms"), worker=data.get("answered_by"),
                    )
                elif event == "error":
                    message["error"] = f"The backend returned {data.get('status')}: {data.get('detail')}"

        stream = pieces()
        try:
            with st.spinner("Thinking..."):
                first = next(stream, None)  # the spinner shows until the first piece
            if first is not None:
                st.write_stream(itertools.chain([first], stream))
        except requests.RequestException:
            message["error"] = "The connection to the backend was lost."
    return message


def source_label(number: int, source: dict) -> str:
    """"Passage 1 · similarity 0.62 · relevance 5.3 · corpus.txt, chunk 4", as far as known."""
    parts = [f"Passage {number}"]
    if source.get("score") is not None:
        parts.append(f"similarity {source['score']:.2f}")
    if source.get("rerank_score") is not None:
        parts.append(f"relevance {source['rerank_score']:.1f}")
    origin = [source["document"]] if source.get("document") else []
    if source.get("chunk") is not None:
        origin.append(f"chunk {source['chunk']}")
    if origin:
        parts.append(", ".join(origin))
    return " · ".join(parts)


def show(message: dict) -> None:
    with st.chat_message(message["role"]):
        show_body(message)


def show_body(message: dict, answer_shown: bool = False) -> None:
    # Markdown never renders raw HTML here (no unsafe_allow_html), so answers and
    # documents can't inject any into the page
    if message.get("content") and not answer_shown:
        st.markdown(message["content"])
    if message.get("error"):
        st.error(message["error"])  # after whatever part of the answer arrived
        return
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
    with st.chat_message("assistant"):
        answer = ask(query)
        show_body(answer, answer_shown=True)
    st.session_state.messages.append(answer)
