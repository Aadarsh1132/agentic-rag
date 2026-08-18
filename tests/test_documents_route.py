def test_rejects_non_pdf_upload(client):
    response = client.post(
        "/documents",
        files={"file": ("notes.txt", b"just text", "text/plain")},
    )
    assert response.status_code == 422


def test_list_documents_returns_records(client, monkeypatch):
    monkeypatch.setattr(
        "app.api.routes.documents.list_ingested_documents",
        lambda: [
            {
                "collection": "annual_report",
                "filename": "report.pdf",
                "page_count": 10,
                "chunk_count": 42,
                "ingested_at": "2026-01-01T00:00:00+00:00",
            }
        ],
    )

    response = client.get("/documents")

    assert response.status_code == 200
    body = response.json()
    assert body["documents"][0]["filename"] == "report.pdf"
