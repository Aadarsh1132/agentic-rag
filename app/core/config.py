import os
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="RAG_", extra="ignore")

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "ollama/llama3.2"

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    chroma_persist_dir: str = "./company_db"
    default_collection: str = "default"

    chunk_size: int = 800
    chunk_overlap: int = 150
    retriever_k: int = 3

    upload_dir: str = "./data/uploads"
    max_upload_mb: int = 50

    crewai_tracing_enabled: bool = False

    log_level: str = "INFO"

    # Two sequential local-LLM passes (analyst, then verifier) take longer than
    # a single-agent crew did — local llama3.2 tool-calling rounds can each take
    # 30-150s, so this needs real headroom.
    crew_timeout_seconds: int = 600


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    # crewai reads this env var directly (unprefixed) to decide whether to prompt
    # interactively about tracing; set it explicitly so a TTY-less service never hangs.
    os.environ.setdefault(
        "CREWAI_TRACING_ENABLED", "true" if settings.crewai_tracing_enabled else "false"
    )
    return settings
