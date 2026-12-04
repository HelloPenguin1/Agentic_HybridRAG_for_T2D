Soham Datta

# Agentic GraphRAG for Type 2 Diabetes Nursing Management

An adaptive retrieval-augmented generation system for Type 2 Diabetes nursing questions. The current workflow is defined in [`workflows/adapter_full.py`](workflows/adapter_full.py) and combines a DrugBank-derived Neo4j graph with ADA and clinical-guideline content in Qdrant.

## Technologies

| Area | Current implementation |
| --- | --- |
| Workflow orchestration | LangGraph `StateGraph` |
| LLM gateway | Groq through `langchain-groq` |
| LLMs | `openai/gpt-oss-20b` for routing, Cypher generation, graph QA, and citation work; `openai/gpt-oss-120b` for answer synthesis, refinement, and grounding checks |
| Embeddings | Hugging Face `abhinand/MedEmbed-base-v0.1`, CPU inference with normalized embeddings |
| Vector retrieval | Qdrant + BM25 through LangChain's `EnsembleRetriever` |
| Graph retrieval | Neo4j + LangChain `GraphCypherQAChain` |
| PDF ingestion | LlamaParse + LangChain Markdown and recursive text splitters |
| Service and UI | FastAPI/Uvicorn and Streamlit |

## Final Architecture: `adapter_full.py`

`adapter_full.py` is the proposed final workflow. It maintains a shared `GraphState` containing the question, route choice, retrieved graph and vector evidence, generated answer, grounding result, and structured citations.

```mermaid
flowchart TD
    start([START]) --> router[Router]

    router -->|graph| graph_retriever[Graph Retriever]
    router -->|vector| vector_retriever[Vector Retriever]
    router -->|both| graph_retriever
    router -->|both| vector_retriever

    graph_retriever -->|records returned| synth[Synthesizer]
    graph_retriever -->|no records: fallback| vector_retriever
    vector_retriever --> synth

    synth --> grader[Hallucination Grader]
    grader -->|faithful| citations[Citation Formatter]
    grader -->|hallucinated| refiner[Refiner]
    refiner --> citations
    citations --> finish([END])
```

The router returns `graph`, `vector`, or `both`. Graph retrieval produces a Cypher query and raw Neo4j records; if it does not return usable records, the fallback path uses vector retrieval. The vector retriever returns the highest-ranked local documents for synthesis.

## Node Definitions

| Node | Implementation | Responsibility |
| --- | --- | --- |
| Router | `nodes/router.py` | Uses structured LLM output to choose graph, vector, or both retrieval and records the reasoning. |
| Graph Retriever | `nodes/graph_retriever_chain.py` | Builds a `GraphCypherQAChain`, converts the question to Cypher, queries Neo4j, and returns raw records plus the generated Cypher. |
| Vector Retriever | `nodes/vector_retriever.py` | Combines Qdrant similarity retrieval and local BM25 retrieval using 0.7/0.3 ensemble weights; it keeps the first five fused results. Qdrant uses `k=10` with a 0.8 score threshold and BM25 uses `k=10`. |
| Synthesizer | `nodes/synthesizer.py` | Builds ID-tagged evidence from the retrieved documents and graph records, then generates the answer. |
| Hallucination Grader | `nodes/hallucinaton_checker.py` | Grades whether the draft is grounded in the retrieved evidence and stores diagnostic feedback. |
| Refiner | `nodes/refiner_node.py` | Rewrites an ungrounded draft using the grader feedback and the same evidence set. |
| Citation Formatter | `nodes/citation_agent.py` | Deterministically resolves inline evidence IDs, assigns numbered references, and produces structured citation metadata. |

## Data Ingestion Pipeline

### Clinical documents to the vector store

The vector ingestion implementation is in `1_vectordb_ingestion/`.

1. `MedicalDataLoader` parses PDF documents with LlamaParse configured for Markdown output and medical-document layout preservation.
2. `MarkdownHeaderTextSplitter` partitions parsed text by `#`, `##`, and `###` headers, preserving chapter and section metadata.
3. `RecursiveCharacterTextSplitter` creates 1,000-character chunks with 200-character overlap.
4. Each chunk is enriched with page number, source filename, source path, and available section hierarchy, then written as JSON under `1_vectordb_ingestion/processed_chunks/`.
5. At retrieval time, those JSON chunks supply the BM25 corpus while their embedded counterparts are read from the configured Qdrant collection, `ada_model_medembed_base_v0.1`.

### DrugBank data to the graph

The graph ingestion implementation is in `3_drugbank_graphdb_ingestion/`.

1. `DrugBankDiabetesParser` parses the DrugBank XML export with namespace-aware XML queries.
2. It retains diabetes-related drugs by the `A10` ATC-code prefix and extracts medication details, ATC codes, categories, targets, marketed products, food interactions, and drug-drug interactions.
3. The parsed records are serialized to `graph_data.json`.
4. `DiabetesGraphLoader` creates Neo4j uniqueness constraints and loads the records in six stages: medications, classifications, targets, products, food interactions, and drug interactions.

## Databases and Knowledge Schema

| Database | Purpose | Configuration |
| --- | --- | --- |
| Qdrant | Dense retrieval over processed guideline chunks | `QDRANT_URL`, `QDRANT_API_KEY`, and collection `ada_model_medembed_base_v0.1` |
| Neo4j | Structured pharmaceutical knowledge | `NEO4J_URI`, `NEO4J_USER` or `NEO4J_USERNAME`, `NEO4J_PASSWORD`, and optional `NEO4J_DATABASE` |

The Neo4j loader models the following entities and relationships:

| Entity | Relationships created by ingestion |
| --- | --- |
| `Drug` | `ACTS_ON` → `Target`; `BELONGS_TO` → `Category`; `HAS_ATC_CODE` → `ATC`; `MARKETED_AS` → `Product`; `HAS_DIETARY_RULE` → `FoodInteraction`; `INTERACTS_WITH` → `Drug` |
| `Target` | Receives `ACTS_ON`; the relationship stores pharmacological `action`. |
| `ATC`, `Category`, `Product`, `FoodInteraction` | Classify, describe, or provide product and dietary context for a drug. |

`Drug` nodes include DrugBank ID, name, description, indication, toxicity, mechanism of action, half-life, clearance, and available dosages. Drug-drug interaction edges include their clinical description.

## Configuration

Create a `.env` file with the credentials required by the configured services:

```env
GROQ_API_KEY=...
QDRANT_URL=...
QDRANT_API_KEY=...
NEO4J_URI=...
NEO4J_USER=...
NEO4J_PASSWORD=...
# Optional; defaults to neo4j
NEO4J_DATABASE=neo4j
LLAMA_CLOUD_API_KEY=...
```

Install dependencies with a Python 3.11+ environment using `uv sync` or `pip install -r requirements.txt`. The workflow object is exported as `workflow` from `workflows.adapter_full`.
