from pathlib import Path

from fastapi import APIRouter, File, Form, UploadFile

from app.api.deps import SettingsDep
from app.exceptions import IngestionError, UploadTooLargeError
from app.models.schemas import DocumentListResponse, DocumentRecord, IngestResponse
from app.rag.ingestion import ingest_pdf
from app.rag.registry import list_ingested_documents, record_ingestion

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("", response_model=IngestResponse)
async def upload_document(
    settings: SettingsDep,
    file: UploadFile = File(...),
    collection: str | None = Form(None),
) -> IngestResponse:
    filename = file.filename or "upload.pdf"
    if not filename.lower().endswith(".pdf"):
        raise IngestionError(f"'{filename}' is not a PDF.")

    collection_name = collection or settings.default_collection
    safe_name = Path(filename).name

    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest_path = upload_dir / safe_name

    max_bytes = settings.max_upload_mb * 1024 * 1024
    size = 0
    with dest_path.open("wb") as out:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > max_bytes:
                dest_path.unlink(missing_ok=True)
                raise UploadTooLargeError(
                    f"'{safe_name}' exceeds the {settings.max_upload_mb}MB upload limit."
                )
            out.write(chunk)

    result = ingest_pdf(dest_path, collection_name, filename=safe_name)
    record_ingestion(
        result.collection_name, result.filename, result.page_count, result.chunk_count
    )

    return IngestResponse(
        collection=result.collection_name,
        filename=result.filename,
        page_count=result.page_count,
        chunk_count=result.chunk_count,
    )


@router.get("", response_model=DocumentListResponse)
async def list_documents() -> DocumentListResponse:
    records = [DocumentRecord(**doc) for doc in list_ingested_documents()]
    return DocumentListResponse(documents=records)
