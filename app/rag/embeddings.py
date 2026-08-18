from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings

from app.core.config import get_settings


@lru_cache
def get_embedding_model() -> HuggingFaceEmbeddings:
    """Loading a sentence-transformers model is expensive, so it's built once
    and reused for every ingestion/query rather than per-request."""
    settings = get_settings()
    return HuggingFaceEmbeddings(model_name=settings.embedding_model)
