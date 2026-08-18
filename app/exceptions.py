class RAGServiceError(Exception):
    """Base class for application errors that map to a specific HTTP status."""


class IngestionError(RAGServiceError):
    """Raised when a document fails to load, split, or embed."""


class UploadTooLargeError(RAGServiceError):
    """Raised when an uploaded file exceeds the configured size limit."""


class CollectionNotFoundError(RAGServiceError):
    """Raised when a query targets a collection that hasn't been ingested."""


class OllamaUnavailableError(RAGServiceError):
    """Raised when the configured Ollama instance can't be reached."""
