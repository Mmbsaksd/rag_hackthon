# 08 — Deployment Architecture

![Deployment Architecture](images/08_deployment_architecture.svg)

- **Mermaid source:** [08_deployment_architecture.mmd](diagrams/08_deployment_architecture.mmd)

## Purpose

Show the runtime dependencies currently required to run the application locally alongside recommended production components clearly marked as **not yet implemented**.

## Step-by-Step Explanation

### Currently Implemented (Local / Hackathon Setup)
1. **Configuration (`.env` / `config.py`):** `pydantic-settings` loads LLM API keys, Neo4j connection details, index names, RRF weights (`GRAPH_WEIGHT=0.6`, `VECTOR_WEIGHT=0.4`), and limits from environment variables or `.env`.
2. **API Server (`app:app`):** FastAPI served locally with Uvicorn (`uvicorn app:app --reload`).
3. **Local Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2` loaded via `HuggingFaceEmbeddings` on CPU inside the Python process (`rag/ingestion.py:get_embeddings()`).
4. **Local Policy Filesystem:** Uploaded `.pdf`/`.docx`/`.txt` files are saved under `data/refund_policies/`.
5. **Single Neo4j 5.11+ Instance:** Docker container (`neo4j:5`) listening on Bolt `7687` (and Browser `7474`), hosting the knowledge graph, native vector index, BM25 full-text index, and entity full-text index.
6. **External LLM Provider:** Google Gemini (`gemini-2.5-flash` default) or Groq (`llama-3.3-70b-versatile` optional) accessed over HTTPS via `config.get_llm()`.
7. **Offline Evaluation Judge:** Optional separate `JUDGE_PROVIDER` / `JUDGE_MODEL` used exclusively by `python -m evaluation.evaluate`.

### Recommended Future Production Components (Not Implemented)
- **Trusted Order Management System (OMS):** Real order/payment/delivery verification replacing demo `data/transactions.json`.
- **Auth & Rate Limiting:** OAuth/API-key authentication and request throttling.
- **Cloud Object Storage:** Durable S3/Blob storage for uploaded policies and customer evidence images.
- **Observability:** Structured JSON logs, OpenTelemetry traces, and Prometheus metrics.
- **Managed HA Database & Secrets:** Neo4j Aura / clustered HA and secret manager (Vault / Key Vault).
- **Human Review Queue UI:** Dedicated queue and case-management workflow for `HUMAN_REVIEW_REQUIRED` outputs.

## Relevant Python Files

- [config.py](../../config.py)
- [app.py](../../app.py)
- [requirements.txt](../../requirements.txt)
- [.env.example](../../.env.example)
- [README.md](../../README.md)

## Important Classes and Functions

- `config.py`: `Settings`, `get_settings()`, `configure_logging()`, `get_llm()`, `get_judge_llm()`
- `ontology/graph.py`: `get_neo4j_graph()`, `get_neo4j_health()`
- `rag/ingestion.py`: `get_embeddings()`

## Data Flow

- Local process loads `.env` → serves HTTP via Uvicorn → reads/writes local policy files → embeds on CPU → queries Neo4j over Bolt (`bolt://localhost:7687`) → calls Gemini/Groq over HTTPS.

## Actual Implementation Status

- **Implemented:** Local Uvicorn/FastAPI deployment, `pydantic-settings` env config, Neo4j 5.11+ Docker instructions in `README.md`, CPU embeddings, and configurable Gemini/Groq providers.
- **Not implemented:** Docker Compose, Kubernetes manifests, CI/CD, auth, cloud storage, HA clustering, OMS integration, or human-review UI.

## Known Limitations

- No `Dockerfile` or `docker-compose.yml` is included in the repository.
- First live run of `sentence-transformers/all-MiniLM-L6-v2` requires downloading model weights from HuggingFace.
- Environment tested here (`F:\anaconda`) does not yet have `langchain-neo4j`, `langchain-experimental`, `langchain-classic`, `langchain-huggingface`, `sentence-transformers`, `langchain-groq`, or `ragas` installed, and no Neo4j container is running locally.
