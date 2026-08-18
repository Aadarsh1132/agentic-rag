from pydantic import BaseModel, Field


class IngestResponse(BaseModel):
    collection: str
    filename: str
    page_count: int
    chunk_count: int


class DocumentRecord(BaseModel):
    collection: str
    filename: str
    page_count: int
    chunk_count: int
    ingested_at: str


class DocumentListResponse(BaseModel):
    documents: list[DocumentRecord]


class QueryRequest(BaseModel):
    question: str | None = Field(
        default=None,
        description="Question to ask. If omitted, runs the default full-report analysis.",
    )
    collection: str | None = Field(
        default=None, description="Collection to query. Defaults to the default collection."
    )


class QueryResponse(BaseModel):
    answer: str
    sources: list[str]
    collection: str


class ErrorResponse(BaseModel):
    detail: str
