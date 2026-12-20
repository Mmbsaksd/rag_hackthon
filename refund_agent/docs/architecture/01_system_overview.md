# 01 — Overall System Architecture

![System Architecture](images/01_system_overview.svg)

- **Mermaid source:** [01_system_overview.mmd](diagrams/01_system_overview.mmd)

## Purpose

Provide an end-to-end view connecting policy ingestion, the single Neo4j 5.11+ database, hybrid GraphRAG retrieval, the LangGraph decision workflow, deterministic guardrails, and the three refund eligibility outcomes.

## Step-by-Step Explanation

1. **Policy ingestion (admin flow):** A developer or policy admin uploads `.pdf`, `.docx`, or `.txt` files to `POST /ingest`. `rag/ingestion.py` extracts text, splits chunks, enriches metadata, transforms chunks into graph documents via `LLMGraphTransformer`, stores entities and `:Document` nodes in Neo4j, creates the entity full-text index, and builds the `Neo4jVector` hybrid index.
2. **Health monitoring:** `GET /health` queries Neo4j connectivity, `:Document` node count, and index names via `ontology.graph.get_neo4j_health()`.
3. **Live refund request:** A customer or support agent submits text, an image, or both to `POST /refund/decision`.
4. **Input processing & raw guardrail:** `extract_input` validates file type/size/length (`validate_raw_input()`) before calling `extract_customer_input()`.
5. **GraphRAG retrieval:** `retrieve_context` runs `EnsembleRetriever` (RRF) combining `GraphRetriever` (`0.6`) and `Neo4jVector` hybrid search (`0.4`) against the single Neo4j database.
6. **Pre-decision guardrail:** `pre_guardrail` checks extracted data, policy availability, readability, and conflicts (`validate_pre_decision()`). Insufficient or conflicting evidence skips the LLM and routes straight to `final_response`.
7. **Evaluation & post-decision guardrail:** `evaluate_refund` calls `evaluate_refund_decision()` for a structured `RefundDecision`; `post_guardrail` validates schema, IDs, verbatim quotes, and contradictions (`validate_post_decision()`).
8. **Outcome:** `final_response` returns `APPROVED`, `REJECTED`, or `HUMAN_REVIEW_REQUIRED` (no refund or payment is executed).

## Relevant Python Files

- [app.py](../../app.py)
- [config.py](../../config.py)
- [processing/input_extraction.py](../../processing/input_extraction.py)
- [processing/schemas.py](../../processing/schemas.py)
- [rag/ingestion.py](../../rag/ingestion.py)
- [rag/retrieval.py](../../rag/retrieval.py)
- [ontology/graph.py](../../ontology/graph.py)
- [decision/generator.py](../../decision/generator.py)
- [decision/guardrails.py](../../decision/guardrails.py)
- [orchestrator/workflow.py](../../orchestrator/workflow.py)

## Important Classes and Functions

- `app.py`: `health_check()`, `ingest_policies()`, `refund_decision()`
- `rag/ingestion.py`: `ingest_policy_files()`, `build_hybrid_vector_store()`
- `rag/retrieval.py`: `build_ensemble_retriever()`, `retrieve_context()`
- `ontology/graph.py`: `GraphRetriever`, `get_neo4j_graph()`, `get_neo4j_health()`
- `orchestrator/workflow.py`: `RefundState`, `build_workflow()`, `refund_workflow`
- `decision/guardrails.py`: `validate_raw_input()`, `validate_pre_decision()`, `validate_post_decision()`
- `decision/generator.py`: `evaluate_refund_decision()`

## Data Flow

- **Write path:** Policy files → LangChain `Document` chunks → Neo4j graph nodes/relationships + `:Document` properties + embeddings + vector/keyword/entity indexes.
- **Read path:** Multipart form (`query`, `image`) → `InputExtractionResult` → `EnsembleRetriever` `Document` list → combined text context → `RefundDecision` JSON.

## Actual Implementation Status

- **Implemented:** Full FastAPI service, single-database Neo4j ingestion/retrieval design, 6-node LangGraph `StateGraph`, pre-/post-LLM guardrails, structured LLM outputs, and offline evaluation.
- **Verified offline:** Unit tests (`12/12` passed in `tests/test_refund.py`) with mocked LLM/Neo4j/embedding calls.
- **Not yet verified live:** Real Neo4j 5.11+, `langchain-neo4j`, `langchain-experimental`, `langchain-classic`, `sentence-transformers`, `ragas`, and live Gemini/Groq API calls.

## Known Limitations

- No live order-management integration (`data/transactions.json` is static demo data and is not loaded into Neo4j automatically).
- No frontend UI, authentication, or human-review queue persistence.
- `llm_provider` defaults to `google` (`gemini-2.5-flash`) and requires `GOOGLE_API_KEY` (or `GROQ_API_KEY` when `LLM_PROVIDER=groq`).
