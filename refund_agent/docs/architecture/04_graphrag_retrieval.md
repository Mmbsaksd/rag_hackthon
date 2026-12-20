# 04 — GraphRAG Retrieval Architecture

![GraphRAG Retrieval Architecture](images/04_graphrag_retrieval.svg)

- **Mermaid source:** [04_graphrag_retrieval.mmd](diagrams/04_graphrag_retrieval.mmd)

## Purpose

Explain the dual-path hybrid retrieval pipeline implemented in `ontology/graph.py` and `rag/retrieval.py` that combines entity-driven Neo4j graph traversal with native Neo4j hybrid vector + BM25 search via Reciprocal Rank Fusion (RRF).

## Step-by-Step Explanation

### Path A — Graph Retrieval (`ontology/graph.py`, weight = `0.6`)
1. `GraphRetriever._get_relevant_documents()` receives the combined search query string built in `orchestrator/workflow.py:retrieve_context()`.
2. `extract_query_entities()` calls the configured LLM with `with_structured_output(QueryEntities)` to extract products, order IDs, policy topics, or defect terms.
3. `_escape_lucene()` escapes Lucene special characters and joins terms with ` OR `.
4. Fixed, parameterized, read-only Cypher queries `db.index.fulltext.queryNodes($index_name, $search_query)` on `refund_entity_fulltext_index` (excluding `:Document` seeds, capped at `top_k=5`).
5. Performs bounded k-hop traversal `MATCH path = (node)-[*1..{safe_hops}]-(neighbor)` (`graph_hops=2`, clamped to `1..3`).
6. Returns LangChain `Document` objects containing:
   - Graph relationship fact summaries (`metadata.retrieval_source="graph"`, `chunk_id=""`), and
   - Linked `:Document` chunks with `policy_id`, `section`, `chunk_id`, `source_document`, and `page_number`.

### Path B — Hybrid Vector Retrieval (`rag/ingestion.py` + `rag/retrieval.py`, weight = `0.4`)
1. `build_hybrid_vector_store()` attaches `Neo4jVector.from_existing_graph(..., search_type="hybrid")` to `:Document` nodes.
2. Converts the query into a normalized vector via `get_embeddings()` (`sentence-transformers/all-MiniLM-L6-v2`).
3. Executes semantic vector similarity search against `refund_policy_vector_index` combined with BM25 full-text keyword search against `refund_policy_keyword_index`, returning `k = settings.top_k` (`5`) documents.

### Fusion & Formatting (`rag/retrieval.py`)
1. `build_ensemble_retriever()` instantiates `EnsembleRetriever(retrievers=[graph_retriever, vector_retriever], weights=[0.6, 0.4])` (configurable via `GRAPH_WEIGHT` and `VECTOR_WEIGHT` in `config.py` / `.env`).
2. `EnsembleRetriever` fuses both ranked lists using **Reciprocal Rank Fusion (RRF)**.
3. `_documents_to_results()` separates graph relationship facts (`chunk_id == ""`) from policy chunks and deduplicates policy chunks by `chunk_id`.
4. `format_combined_context()` produces a single structured prompt block containing `[Retrieved Policy Chunks]` and `[Related Ontology Facts]`.

## Relevant Python Files

- [ontology/graph.py](../../ontology/graph.py)
- [rag/retrieval.py](../../rag/retrieval.py)
- [rag/ingestion.py](../../rag/ingestion.py)
- [config.py](../../config.py)
- [processing/schemas.py](../../processing/schemas.py)

## Important Classes and Functions

- `ontology/graph.py`: `extract_query_entities()`, `_escape_lucene()`, `GraphRetriever`
- `rag/ingestion.py`: `get_embeddings()`, `build_hybrid_vector_store()`
- `rag/retrieval.py`: `_get_ensemble_retriever_class()`, `build_ensemble_retriever()`, `_documents_to_results()`, `format_combined_context()`, `retrieve_context()`

## Data Flow

`search_query` → `[GraphRetriever (0.6), Neo4jVector hybrid (0.4)]` → `EnsembleRetriever` (RRF) → deduplicated `policy_chunks` + `graph_results.relationships` → `combined_context` string (and `errors` list if Neo4j/retrieval raises).

## Actual Implementation Status

- **Implemented:** Custom `GraphRetriever(BaseRetriever)` with fixed parameterized Cypher, `Neo4jVector` hybrid (`vector` + `BM25`) setup, `EnsembleRetriever` RRF with `config.py` weights (`0.6` / `0.4`), deduplication, and context formatting.
- **Verified offline:** `GraphRetriever` query generation and `Document` conversion, `EnsembleRetriever` `[0.6, 0.4]` wiring, and `_documents_to_results()` parsing (`tests/test_refund.py`).
- **Not yet verified live:** Live Neo4j full-text Lucene query scoring, live hybrid search, and live `EnsembleRetriever` RRF ranking.

## Known Limitations

- `retrieve_context()` returns `errors` and an empty context if Neo4j is unreachable (no silent mock fallback).
- `GraphRetriever` makes one extra LLM call per request (`extract_query_entities()`), adding latency.
- `langchain_classic` is not installed in `F:\anaconda`; `_get_ensemble_retriever_class()` falls back to `langchain.retrievers.EnsembleRetriever`.
