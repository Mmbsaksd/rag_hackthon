# Architecture Documentation

Architecture docs, editable Mermaid sources, and rendered SVG diagrams for the **Agentic Refund Eligibility Verification System (Single-Database Neo4j GraphRAG)**.

> Every diagram and explanation reflects the **actual implementation** in `f:\rag_hackthon\refund_agent\`. Recommended future production components are explicitly separated from implemented code.

## Contents

| # | Document | Mermaid Source | Rendered SVG | Focus |
|---|---|---|---|---|
| 01 | [System Overview](01_system_overview.md) | [01_system_overview.mmd](diagrams/01_system_overview.mmd) | [01_system_overview.svg](images/01_system_overview.svg) | End-to-end ingestion and live refund verification |
| 02 | [Ingestion Pipeline](02_ingestion_pipeline.md) | [02_ingestion_pipeline.mmd](diagrams/02_ingestion_pipeline.mmd) | [02_ingestion_pipeline.svg](images/02_ingestion_pipeline.svg) | PDF/DOCX/TXT loading, chunking, `LLMGraphTransformer`, Neo4j indexes |
| 03 | [Neo4j Data Model](03_neo4j_data_model.md) | [03_neo4j_data_model.mmd](diagrams/03_neo4j_data_model.mmd) | [03_neo4j_data_model.svg](images/03_neo4j_data_model.svg) | 10 `ALLOWED_NODES`, 10 `ALLOWED_RELATIONSHIPS`, `:Document` linkage |
| 04 | [GraphRAG Retrieval](04_graphrag_retrieval.md) | [04_graphrag_retrieval.mmd](diagrams/04_graphrag_retrieval.mmd) | [04_graphrag_retrieval.svg](images/04_graphrag_retrieval.svg) | `GraphRetriever` (`0.6`) + `Neo4jVector` hybrid (`0.4`) via `EnsembleRetriever` RRF |
| 05 | [Refund Decision Workflow](05_refund_decision_workflow.md) | [05_refund_decision_workflow.mmd](diagrams/05_refund_decision_workflow.mmd) | [05_refund_decision_workflow.svg](images/05_refund_decision_workflow.svg) | 6-node LangGraph `StateGraph`, guardrails, outcomes |
| 06 | [API Architecture](06_api_architecture.md) | [06_api_architecture.mmd](diagrams/06_api_architecture.mmd) | [06_api_architecture.svg](images/06_api_architecture.svg) | FastAPI endpoints (`GET /health`, `POST /ingest`, `POST /refund/decision`) |
| 07 | [Evaluation Architecture](07_evaluation_architecture.md) | [07_evaluation_architecture.mmd](diagrams/07_evaluation_architecture.mmd) | [07_evaluation_architecture.svg](images/07_evaluation_architecture.svg) | Golden dataset, deterministic metrics, RAGAS `.ascore()`, offline LLM judge |
| 08 | [Deployment Architecture](08_deployment_architecture.md) | [08_deployment_architecture.mmd](diagrams/08_deployment_architecture.mmd) | [08_deployment_architecture.svg](images/08_deployment_architecture.svg) | Implemented local dependencies vs. future production additions |

## Architecture Principles

- **Single database:** One Neo4j 5.11+ instance stores both the knowledge graph and the native vector + BM25 full-text indexes (no ChromaDB, FAISS, or external vector DB).
- **LangChain + Neo4j pattern:** Uses `Neo4jGraph`, `LLMGraphTransformer`, `Neo4jVector.from_existing_graph(..., search_type="hybrid")`, custom `GraphRetriever(BaseRetriever)`, and `EnsembleRetriever` (RRF). Does **not** use `neo4j-graphrag` SDK retrievers or `GraphCypherQAChain`.
- **Single LangGraph workflow:** One 6-node `StateGraph` (`extract_input → retrieve_context → pre_guardrail → evaluate_refund → post_guardrail → final_response`) with deterministic Python guardrails before and after the decision LLM.
- **No payment execution:** Produces eligibility recommendations only (`APPROVED`, `REJECTED`, or `HUMAN_REVIEW_REQUIRED`).
- **Offline evaluation isolation:** RAGAS and LLM-as-a-Judge run exclusively in `evaluation/evaluate.py`, never in the live API path.
