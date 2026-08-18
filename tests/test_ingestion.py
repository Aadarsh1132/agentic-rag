import pytest
from langchain_core.documents import Document

from app.core.config import Settings
from app.exceptions import CollectionNotFoundError, IngestionError
from app.rag import ingestion, retrieval


class FakePyPDFLoader:
    """Stands in for langchain's PyPDFLoader so tests don't need a real PDF binary."""

    def __init__(self, path):
        self.path = path

    def load(self):
        return [
            Document(page_content="Revenue grew 15% year over year. " * 30, metadata={"page": 0}),
            Document(page_content="Key risks include currency fluctuation. " * 30, metadata={"page": 1}),
        ]


class EmptyPyPDFLoader:
    def __init__(self, path):
        pass

    def load(self):
        return []


class BrokenPyPDFLoader:
    def __init__(self, path):
        pass

    def load(self):
        raise ValueError("corrupt pdf")


@pytest.fixture
def isolated_settings(tmp_path, monkeypatch):
    settings = Settings(chroma_persist_dir=str(tmp_path / "chroma"), _env_file=None)
    monkeypatch.setattr(ingestion, "get_settings", lambda: settings)
    monkeypatch.setattr(retrieval, "get_settings", lambda: settings)
    return settings


def test_ingest_pdf_creates_collection_and_chunks(isolated_settings, tmp_path, monkeypatch):
    monkeypatch.setattr(ingestion, "PyPDFLoader", FakePyPDFLoader)
    fake_pdf = tmp_path / "sample.pdf"
    fake_pdf.write_bytes(b"%PDF-1.4 fake")

    result = ingestion.ingest_pdf(fake_pdf, "test_collection")

    assert result.collection_name == "test_collection"
    assert result.page_count == 2
    assert result.chunk_count > 0
    assert "test_collection" in retrieval.list_collections()


def test_ingest_pdf_raises_on_load_failure(isolated_settings, tmp_path, monkeypatch):
    monkeypatch.setattr(ingestion, "PyPDFLoader", BrokenPyPDFLoader)
    fake_pdf = tmp_path / "broken.pdf"
    fake_pdf.write_bytes(b"junk")

    with pytest.raises(IngestionError):
        ingestion.ingest_pdf(fake_pdf, "broken")


def test_ingest_pdf_raises_on_empty_document(isolated_settings, tmp_path, monkeypatch):
    monkeypatch.setattr(ingestion, "PyPDFLoader", EmptyPyPDFLoader)
    fake_pdf = tmp_path / "empty.pdf"
    fake_pdf.write_bytes(b"junk")

    with pytest.raises(IngestionError):
        ingestion.ingest_pdf(fake_pdf, "empty")


def test_get_retriever_raises_for_unknown_collection(isolated_settings):
    with pytest.raises(CollectionNotFoundError):
        retrieval.get_retriever("never_ingested")
