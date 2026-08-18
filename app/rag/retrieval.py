import chromadb
from langchain_chroma import Chroma
from langchain_core.vectorstores import VectorStoreRetriever

from app.core.config import get_settings
from app.exceptions import CollectionNotFoundError
from app.rag.embeddings import get_embedding_model


def _chroma_client() -> chromadb.ClientAPI:
    settings = get_settings()
    return chromadb.PersistentClient(path=settings.chroma_persist_dir)


def list_collections() -> list[str]:
    return [c.name for c in _chroma_client().list_collections()]


def collection_exists(collection_name: str) -> bool:
    return collection_name in list_collections()


def get_vectorstore(collection_name: str) -> Chroma:
    settings = get_settings()
    return Chroma(
        collection_name=collection_name,
        embedding_function=get_embedding_model(),
        persist_directory=settings.chroma_persist_dir,
    )


def get_retriever(collection_name: str) -> VectorStoreRetriever:
    if not collection_exists(collection_name):
        raise CollectionNotFoundError(
            f"No documents have been ingested into collection '{collection_name}' yet."
        )
    settings = get_settings()
    vectorstore = get_vectorstore(collection_name)
    return vectorstore.as_retriever(search_kwargs={"k": settings.retriever_k})
