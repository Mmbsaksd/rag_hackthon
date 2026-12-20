# 06 — API Architecture (FastAPI)

![API Architecture](images/06_api_architecture.svg)

- **Mermaid source:** [06_api_architecture.mmd](diagrams/06_api_architecture.mmd)

## Purpose

Document the three HTTP endpoints exposed by `app.py`, their multipart/form inputs, internal module delegation, response schemas, and error handling.

## Step-by-Step Explanation

1. **`GET /health` → `health_check()`:**
   - Calls `ontology.graph.get_neo4j_health()` to test Neo4j connectivity, count `:Document` nodes, and list active indexes.
   - Returns `{"status": "ok" | "degraded", "llm_provider": ..., "neo4j": {...}}`.
2. **`POST /ingest` → `ingest_policies()`:**
   - Accepts `multipart/form-data`: `files` (list of `UploadFile`, required), optional `policy_id`, optional `policy_name`.
   - Validates extensions (`.pdf`, `.docx`, `.txt`) and non-empty payloads (returns HTTP `400` on invalid/empty input).
   - Saves uploaded files into `settings.policies_directory` (`data/refund_policies/`).
   - Calls `rag.ingestion.ingest_policy_files()` and returns `IngestionResponse`. Unhandled exceptions return HTTP `500`.
3. **`POST /refund/decision` → `refund_decision()`:**
   - Accepts `multipart/form-data`: optional `query` (`Form`) and optional `image` (`UploadFile`).
   - Requires at least one non-empty `query` or `image` (returns HTTP `400` otherwise).
   - Invokes `orchestrator.workflow.refund_workflow.invoke({"raw_query": ..., "image_bytes": ..., "image_filename": ...})`.
   - Validates and returns `RefundDecision(**state["final_output"])`. Unhandled exceptions return HTTP `500`.
4. **Swagger UI:** Automatically exposed by FastAPI at `/docs`.

## Relevant Python Files

- [app.py](../../app.py)
- [processing/schemas.py](../../processing/schemas.py)
- [config.py](../../config.py)
- [ontology/graph.py](../../ontology/graph.py)
- [rag/ingestion.py](../../rag/ingestion.py)
- [orchestrator/workflow.py](../../orchestrator/workflow.py)

## Important Classes and Functions

- `app.py`: `lifespan()`, `health_check()`, `ingest_policies()`, `refund_decision()`
- `processing/schemas.py`: `IngestionResponse`, `RefundDecision`, `PolicyReference`

## Data Flow

- `GET /health` → `get_neo4j_health()` → JSON health status.
- `POST /ingest` → disk write → `ingest_policy_files()` → `IngestionResponse` JSON.
- `POST /refund/decision` → `refund_workflow.invoke()` → `RefundDecision` JSON.

## Actual Implementation Status

- **Implemented:** All 3 endpoints with Pydantic response models, HTTP 400 input validation, HTTP 500 exception guards, and lifespan directory setup.
- **Verified offline:** Endpoint routing and TestClient assertions pass in `tests/test_refund.py`.

## Known Limitations

- No authentication, API key header, CORS middleware, or rate limiting.
- No upload filename collision protection (re-uploading the same filename overwrites the file on disk).
- Synchronous `refund_workflow.invoke()` inside an `async def` endpoint (fine for hackathon traffic; consider threadpool offloading for high concurrency).
