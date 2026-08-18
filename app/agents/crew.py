import asyncio
import logging
from dataclasses import dataclass

from crewai import Crew

from app.agents.financial_analyst import build_agent, build_task
from app.agents.llm import get_llm
from app.agents.tools import build_search_tool
from app.agents.verifier import build_verification_task, build_verifier_agent
from app.core.config import get_settings
from app.rag.retrieval import get_retriever

logger = logging.getLogger(__name__)


@dataclass
class QueryResult:
    answer: str
    sources: list[str]


async def run_query(collection_name: str, question: str | None = None) -> QueryResult:
    """Builds a fresh tool/agent/task/crew scoped to this collection and question,
    then runs it. Raises CollectionNotFoundError (via get_retriever) if nothing
    has been ingested, and asyncio.TimeoutError if the crew runs too long.

    If this is later found to block the event loop under concurrent load, swap
    `await crew.kickoff_async()` below for `await asyncio.to_thread(crew.kickoff)`
    — everything else here stays the same.
    """
    settings = get_settings()
    retriever = get_retriever(collection_name)
    tool = build_search_tool(retriever)

    agent = build_agent(get_llm(), tool)
    task = build_task(agent, question)

    verifier = build_verifier_agent(get_llm(), tool)
    verification_task = build_verification_task(verifier, task)

    crew = Crew(
        agents=[agent, verifier],
        tasks=[task, verification_task],
        verbose=True,
    )

    logger.info("Running crew for collection=%s question=%r", collection_name, question)
    crew_output = await asyncio.wait_for(
        crew.kickoff_async(), timeout=settings.crew_timeout_seconds
    )

    source_docs = retriever.invoke(question or "company financial performance overview")

    return QueryResult(
        answer=str(crew_output),
        sources=[doc.page_content for doc in source_docs],
    )
