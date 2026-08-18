from app.agents.crew import QueryResult
from app.exceptions import CollectionNotFoundError


async def fake_run_query(collection_name, question=None):
    return QueryResult(answer="42% revenue growth", sources=["chunk 1", "chunk 2"])


async def fake_run_query_missing_collection(collection_name, question=None):
    raise CollectionNotFoundError(f"No documents ingested into '{collection_name}'")


def test_query_returns_answer_and_sources(client, monkeypatch):
    monkeypatch.setattr("app.api.routes.query.run_query", fake_run_query)

    response = client.post("/query", json={"question": "How much revenue?"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "42% revenue growth"
    assert body["sources"] == ["chunk 1", "chunk 2"]


def test_query_missing_collection_returns_404(client, monkeypatch):
    monkeypatch.setattr("app.api.routes.query.run_query", fake_run_query_missing_collection)

    response = client.post("/query", json={"question": "x", "collection": "missing"})

    assert response.status_code == 404


def test_query_defaults_question_to_none(client, monkeypatch):
    captured = {}

    async def capturing_run_query(collection_name, question=None):
        captured["collection"] = collection_name
        captured["question"] = question
        return QueryResult(answer="ok", sources=[])

    monkeypatch.setattr("app.api.routes.query.run_query", capturing_run_query)

    response = client.post("/query", json={})

    assert response.status_code == 200
    assert captured["question"] is None
