import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api.routes import documents, health, query
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.exceptions import (
    CollectionNotFoundError,
    IngestionError,
    OllamaUnavailableError,
    UploadTooLargeError,
)
from app.rag.embeddings import get_embedding_model

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(settings.log_level)
    logger.info("Warming up embedding model (%s)...", settings.embedding_model)
    get_embedding_model()
    logger.info("Startup complete.")
    yield


def create_app() -> FastAPI:
    app = FastAPI(title="Agentic RAG", lifespan=lifespan)

    app.include_router(health.router)
    app.include_router(documents.router)
    app.include_router(query.router)

    @app.exception_handler(CollectionNotFoundError)
    async def _not_found(request: Request, exc: CollectionNotFoundError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.exception_handler(IngestionError)
    async def _ingestion_error(request: Request, exc: IngestionError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.exception_handler(UploadTooLargeError)
    async def _upload_too_large(request: Request, exc: UploadTooLargeError) -> JSONResponse:
        return JSONResponse(status_code=413, content={"detail": str(exc)})

    @app.exception_handler(OllamaUnavailableError)
    async def _ollama_unavailable(request: Request, exc: OllamaUnavailableError) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.exception_handler(asyncio.TimeoutError)
    async def _timeout(request: Request, exc: asyncio.TimeoutError) -> JSONResponse:
        return JSONResponse(status_code=504, content={"detail": "The query timed out."})

    return app


app = create_app()
