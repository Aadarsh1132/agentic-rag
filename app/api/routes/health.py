import httpx
from fastapi import APIRouter

from app.api.deps import SettingsDep
from app.exceptions import OllamaUnavailableError

router = APIRouter(tags=["health"])


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/health/ready")
async def readiness(settings: SettingsDep) -> dict[str, str]:
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            response = await client.get(f"{settings.ollama_base_url}/api/tags")
            response.raise_for_status()
    except httpx.HTTPError as exc:
        raise OllamaUnavailableError(
            f"Ollama at {settings.ollama_base_url} is not reachable: {exc}"
        ) from exc

    return {"status": "ready"}
