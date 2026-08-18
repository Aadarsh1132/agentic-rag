from typing import Any

from crewai.tools import BaseTool
from pydantic import Field


class DocumentSearchTool(BaseTool):
    """Search a specific ingested document's collection for relevant sections.

    Built per-request via `build_search_tool()` so the retriever it wraps is
    scoped to whichever collection the caller asked about, instead of a single
    hardcoded global retriever."""

    name: str = "Document Search"
    description: str = (
        "Search the ingested document and return the most relevant sections "
        "related to the user's query."
    )
    retriever: Any = Field(exclude=True)

    def _run(self, query: str) -> str:
        docs = self.retriever.invoke(query)
        if not docs:
            return "No relevant information found"
        return "\n\n".join(doc.page_content for doc in docs)


def build_search_tool(retriever: Any) -> DocumentSearchTool:
    return DocumentSearchTool(retriever=retriever)
