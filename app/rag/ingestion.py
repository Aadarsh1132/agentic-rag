from dataclasses import dataclass
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import get_settings
from app.exceptions import IngestionError
from app.rag.retrieval import get_vectorstore


@dataclass
class IngestResult:
    collection_name: str
    filename: str
    page_count: int
    chunk_count: int


def ingest_pdf(file_path: Path, collection_name: str, filename: str | None = None) -> IngestResult:
    settings = get_settings()

    try:
        documents = PyPDFLoader(str(file_path)).load()
    except Exception as exc:
        raise IngestionError(f"Failed to read PDF '{file_path.name}': {exc}") from exc

    if not documents:
        raise IngestionError(f"'{file_path.name}' contains no extractable text.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    chunks = splitter.split_documents(documents)

    if not chunks:
        raise IngestionError(f"'{file_path.name}' produced no usable chunks.")

    vectorstore = get_vectorstore(collection_name)
    vectorstore.add_documents(chunks)

    return IngestResult(
        collection_name=collection_name,
        filename=filename or file_path.name,
        page_count=len(documents),
        chunk_count=len(chunks),
    )
