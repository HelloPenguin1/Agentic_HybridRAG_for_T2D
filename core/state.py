# Define the data structure that flows through the Langgraph workflow
from typing import Any, Literal

from typing_extensions import TypedDict


class GraphState(TypedDict):
    question: str

    router_choice: Literal["graph", "vector", "both", "real_time"]
    router_reasoning: str

    web_search_used: bool | None  # True when evidence gate triggered web search

    generated_cypher: str | None

    vector_result: str | None

    # for citation, context, and reranking
    vector_docs: list[Any] | None  # list of LangChain Document objects
    graph_raw_cntx: list[dict[str, Any]] | None  # raw Neo4j result records
    web_docs: list[dict] | None  # [{url, title, content}] from Tavily
    web_result: str | None  # formatted web evidence string for synthesizer

    evidence: list[dict] | None

    final_answer: str

    hallucination_score: Literal["faithful", "hallucinated"] | None
    audit_feedback: str | None  # Stores diagnostic feedback for the Refiner

    # Traceability: structured citation map from Citation Agent
    citations: (
        list[dict] | None
    )  # [{"id": "V1", "source_type": "vector", "label": "..."}]
