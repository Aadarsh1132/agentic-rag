from fastapi import APIRouter

from app.agents.crew import run_query
from app.api.deps import SettingsDep
from app.models.schemas import QueryRequest, QueryResponse

router = APIRouter(tags=["query"])


@router.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest, settings: SettingsDep) -> QueryResponse:
    collection_name = request.collection or settings.default_collection
    result = await run_query(collection_name, request.question)
    return QueryResponse(
        answer=result.answer,
        sources=result.sources,
        collection=collection_name,
    )
