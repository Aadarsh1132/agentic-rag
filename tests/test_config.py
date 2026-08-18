from app.core.config import Settings


def test_defaults_have_no_surprises():
    settings = Settings(_env_file=None)
    assert settings.ollama_model == "ollama/llama3.2"
    assert settings.chunk_size == 800
    assert settings.chunk_overlap == 150
    assert settings.crewai_tracing_enabled is False


def test_env_vars_override_defaults(monkeypatch):
    monkeypatch.setenv("RAG_CHUNK_SIZE", "500")
    monkeypatch.setenv("RAG_OLLAMA_MODEL", "ollama/mistral")

    settings = Settings(_env_file=None)

    assert settings.chunk_size == 500
    assert settings.ollama_model == "ollama/mistral"
