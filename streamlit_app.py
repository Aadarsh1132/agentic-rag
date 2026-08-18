"""Streamlit chat UI for the Agentic RAG FastAPI backend.

Run the backend first (`uv run uvicorn app.main:app --reload`), then:
    uv run --group ui streamlit run streamlit_app.py
"""

import httpx
import streamlit as st

st.set_page_config(page_title="Agentic RAG", page_icon="📄", layout="wide")

DEFAULT_API_BASE_URL = "http://localhost:8000"
QUERY_TIMEOUT_SECONDS = 180.0
SHORT_TIMEOUT_SECONDS = 5.0

if "api_base_url" not in st.session_state:
    st.session_state.api_base_url = DEFAULT_API_BASE_URL
if "messages" not in st.session_state:
    st.session_state.messages = []


def api_base_url() -> str:
    return st.session_state.api_base_url.rstrip("/")


def check_health() -> tuple[bool, bool]:
    """Returns (service_up, ollama_ready)."""
    try:
        r = httpx.get(f"{api_base_url()}/health", timeout=SHORT_TIMEOUT_SECONDS)
        service_up = r.status_code == 200
    except httpx.HTTPError:
        return False, False

    try:
        r = httpx.get(f"{api_base_url()}/health/ready", timeout=SHORT_TIMEOUT_SECONDS)
        ollama_ready = r.status_code == 200
    except httpx.HTTPError:
        ollama_ready = False

    return service_up, ollama_ready


def fetch_documents() -> list[dict]:
    try:
        r = httpx.get(f"{api_base_url()}/documents", timeout=SHORT_TIMEOUT_SECONDS)
        r.raise_for_status()
        return r.json()["documents"]
    except httpx.HTTPError as exc:
        st.sidebar.error(f"Couldn't load documents: {exc}")
        return []


def upload_document(file, collection: str) -> dict | None:
    try:
        response = httpx.post(
            f"{api_base_url()}/documents",
            files={"file": (file.name, file.getvalue(), "application/pdf")},
            data={"collection": collection},
            timeout=QUERY_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as exc:
        detail = exc.response.json().get("detail", exc.response.text)
        st.sidebar.error(f"Ingestion failed: {detail}")
    except httpx.HTTPError as exc:
        st.sidebar.error(f"Couldn't reach the API: {exc}")
    return None


def ask_question(question: str, collection: str) -> dict | None:
    try:
        response = httpx.post(
            f"{api_base_url()}/query",
            json={"question": question, "collection": collection},
            timeout=QUERY_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as exc:
        try:
            detail = exc.response.json().get("detail", exc.response.text)
        except ValueError:
            detail = exc.response.text
        return {"error": f"{exc.response.status_code}: {detail}"}
    except httpx.HTTPError as exc:
        return {"error": f"Couldn't reach the API: {exc}"}


with st.sidebar:
    st.header("Agentic RAG")
    st.text_input("API base URL", key="api_base_url")

    service_up, ollama_ready = check_health()
    if service_up and ollama_ready:
        st.success("API up · Ollama ready")
    elif service_up:
        st.warning("API up · Ollama unreachable")
    else:
        st.error("API unreachable")

    st.divider()
    st.subheader("Ingest a document")
    uploaded_file = st.file_uploader("PDF file", type=["pdf"])
    collection_input = st.text_input("Collection name", value="default")
    if st.button("Ingest", disabled=uploaded_file is None):
        with st.spinner("Ingesting..."):
            result = upload_document(uploaded_file, collection_input)
        if result:
            st.success(f"Ingested {result['filename']} ({result['chunk_count']} chunks)")
            st.rerun()

    st.divider()
    st.subheader("Ingested documents")
    documents = fetch_documents()
    if documents:
        st.dataframe(
            documents,
            hide_index=True,
            column_order=["collection", "filename", "page_count", "chunk_count"],
        )
        collections = sorted({doc["collection"] for doc in documents})
    else:
        st.caption("No documents ingested yet.")
        collections = []

st.title("Ask questions about your documents")

if not collections:
    st.info("Ingest a PDF from the sidebar to get started.")
    active_collection = None
else:
    active_collection = st.selectbox("Collection", collections)

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Sources"):
                for i, source in enumerate(message["sources"], start=1):
                    st.markdown(f"**Chunk {i}**")
                    st.text(source)

question = st.chat_input(
    "Ask a question, or leave blank + press Enter for the default full-report analysis",
    disabled=active_collection is None,
)

if question is not None and active_collection is not None:
    display_question = question or "(default full-report analysis)"
    st.session_state.messages.append({"role": "user", "content": display_question})
    with st.chat_message("user"):
        st.markdown(display_question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = ask_question(question or None, active_collection)

        if result and "error" in result:
            st.error(result["error"])
            st.session_state.messages.append(
                {"role": "assistant", "content": f"⚠️ {result['error']}"}
            )
        else:
            st.markdown(result["answer"])
            if result["sources"]:
                with st.expander("Sources"):
                    for i, source in enumerate(result["sources"], start=1):
                        st.markdown(f"**Chunk {i}**")
                        st.text(source)
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result["sources"],
                }
            )
