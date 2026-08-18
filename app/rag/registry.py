"""Lightweight JSON-backed record of what's been ingested, so GET /documents has
something to list. Chroma itself only stores chunks, not per-upload metadata like
filename/page count, so this is a small side table rather than a full DB."""

import json
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock

from app.core.config import get_settings

_lock = Lock()


def _registry_path() -> Path:
    return Path(get_settings().chroma_persist_dir) / "registry.json"


def _read() -> list[dict]:
    path = _registry_path()
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def record_ingestion(collection_name: str, filename: str, page_count: int, chunk_count: int) -> None:
    path = _registry_path()
    with _lock:
        entries = _read()
        entries.append(
            {
                "collection": collection_name,
                "filename": filename,
                "page_count": page_count,
                "chunk_count": chunk_count,
                "ingested_at": datetime.now(UTC).isoformat(),
            }
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(entries, indent=2), encoding="utf-8")


def list_ingested_documents() -> list[dict]:
    return _read()
