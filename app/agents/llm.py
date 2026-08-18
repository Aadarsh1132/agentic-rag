from functools import lru_cache

from crewai import LLM

from app.core.config import get_settings


@lru_cache
def get_llm() -> LLM:
    settings = get_settings()
    return LLM(model=settings.ollama_model, base_url=settings.ollama_base_url)
