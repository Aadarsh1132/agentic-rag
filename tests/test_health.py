import httpx


class FakeResponse:
    def raise_for_status(self):
        pass


class FakeAsyncClient:
    def __init__(self, *args, **kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def get(self, url):
        return FakeResponse()


class UnreachableAsyncClient(FakeAsyncClient):
    async def get(self, url):
        raise httpx.ConnectError("connection refused")


def test_health_is_always_ok(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ready_when_ollama_reachable(client, monkeypatch):
    monkeypatch.setattr("app.api.routes.health.httpx.AsyncClient", FakeAsyncClient)
    response = client.get("/health/ready")
    assert response.status_code == 200


def test_not_ready_when_ollama_unreachable(client, monkeypatch):
    monkeypatch.setattr("app.api.routes.health.httpx.AsyncClient", UnreachableAsyncClient)
    response = client.get("/health/ready")
    assert response.status_code == 503
