# Agentic RAG

A FastAPI service for asking questions over ingested PDF documents, using a
CrewAI financial-analyst agent backed by a local Ollama model and a Chroma
vector store.

## Prerequisites

- [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/) running locally with a model pulled, e.g.:
  ```
  ollama pull llama3.2
  ```

## Setup

```
uv sync
cp .env.example .env   # optional, defaults work out of the box
```

## Run

```
uv run uvicorn app.main:app --reload
```

The API is then available at `http://localhost:8000` (docs at `/docs`).

## Endpoints

| Method | Path            | Description                                          |
|--------|-----------------|-------------------------------------------------------|
| GET    | `/health`       | Liveness check                                        |
| GET    | `/health/ready` | Readiness check (verifies Ollama is reachable)         |
| POST   | `/documents`    | Upload + ingest a PDF (`file`, optional `collection`)  |
| GET    | `/documents`    | List ingested documents                                |
| POST   | `/query`        | Ask a question (`question`, optional `collection`)     |

Example:

```
curl -X POST http://localhost:8000/documents \
  -F "file=@annual-report-2025-2026.pdf" \
  -F "collection=annual_report"

curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What were the major business highlights?", "collection": "annual_report"}'
```

If `question` is omitted, `/query` runs a default full-report financial
analysis (performance, highlights, risks, outlook).

## Web UI (Streamlit)

A chat-style frontend (`streamlit_app.py`) talks to the API above — upload a
PDF, pick a collection, and ask questions in a chat interface, with sources
shown per answer.

With the API already running (see above), in a separate terminal:

```
uv run --group ui streamlit run streamlit_app.py
```

Opens at `http://localhost:8501`. It points at `http://localhost:8000` by
default; change the "API base URL" field in the sidebar if your API runs
elsewhere. Streamlit isn't installed by `uv sync` alone since it's a separate
`ui` dependency group — that keeps it out of the API's Docker image.

## Tests

```
uv run pytest
```

Unit and API contract tests run without needing Ollama. Tests marked
`integration` (none yet) are excluded by default and require a live Ollama
instance.

## Docker

```
docker compose up --build
```

By default the container points at Ollama running on your host machine via
`host.docker.internal`. See the commented-out `ollama` service in
`docker-compose.yml` for a fully self-contained stack.

## Configuration

All settings are optional and documented in `.env.example` (`RAG_*` env vars):
Ollama connection, embedding model, chunking, retriever `k`, upload limits,
and CrewAI tracing.

## Project layout

```
app/
├── main.py          # FastAPI app factory, lifespan, exception handlers
├── core/             # config (pydantic-settings), logging
├── api/routes/        # documents, query, health endpoints
├── rag/               # ingestion, retrieval, embeddings, document registry
├── agents/             # Ollama LLM, CrewAI tool/agent/task/crew wiring
└── models/schemas.py    # request/response models
tests/                    # unit + API contract tests (mocked LLM/retriever)
streamlit_app.py            # chat-style frontend, calls the API over HTTP
jupyter_main.ipynb          # original prototype notebook
```
