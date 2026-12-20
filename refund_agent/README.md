# Refund Eligibility Verification System (Single-Database Neo4j GraphRAG)

A minimal, hackathon-ready refund verification backend using **ONE Neo4j 5.11+ database** for both the **knowledge graph** and the **hybrid vector + BM25 index** — following the LangChain + Neo4j GraphRAG pattern (`Neo4jGraph`, `LLMGraphTransformer`, `Neo4jVector.from_existing_graph(..., search_type="hybrid")`, custom `GraphRetriever(BaseRetriever)`, and `EnsembleRetriever` RRF).

> Eligibility decisions only (`APPROVED`, `REJECTED`, `HUMAN_REVIEW_REQUIRED`). Never executes actual refunds. Policy documents in `data/refund_policies/` and `data/transactions.json` are **DEMO DATA**.

## Architecture

See the full architecture docs, Mermaid sources, and rendered SVG diagrams in [docs/architecture/README.md](docs/architecture/README.md).

```text
Ingestion:
  PDF / DOCX / TXT → RecursiveCharacterTextSplitter
    → LLMGraphTransformer (10 allowed nodes / 10 relationships)
    → Neo4jGraph.add_graph_documents(baseEntityLabel=True, include_source=True)
    → Neo4j Full-Text Entity Index + Neo4jVector.from_existing_graph(search_type="hybrid")

Live Refund Decision (LangGraph StateGraph):
  Customer Input (text / image / both)
    → extract_input     (raw input guardrail + Gemini/Groq structured extraction)
    → retrieve_context  (EnsembleRetriever RRF: GraphRetriever 0.6 + Neo4jVector hybrid 0.4)
    → pre_guardrail     (data, policy availability, missing evidence, conflicts, prompt injection)
        ├── passed  → evaluate_refund → post_guardrail → final_response → END
        └── blocked → final_response (HUMAN_REVIEW_REQUIRED) → END

Offline Evaluation:
  evaluation/test_cases.json → Same LangGraph workflow
    → Deterministic metrics (Accuracy, P/R/F1, Confusion Matrix, Recall@5, MRR, Safety)
    → RAGAS collection metrics (Faithfulness, AnswerRelevancy via async .ascore())
    → Offline LLM-as-a-Judge (policy adherence, evidence grounding, reasoning quality)
    → evaluation/evaluation_report.json
```

## Project Structure

```text
refund_agent/
├── app.py                   # FastAPI: GET /health, POST /ingest, POST /refund/decision
├── config.py                # Env settings, Neo4j/RRF weights, LLM & judge factories
├── processing/
│   ├── input_extraction.py  # Text & image extraction (structured output)
│   └── schemas.py           # Pydantic models
├── rag/
│   ├── ingestion.py         # LLMGraphTransformer + Neo4jVector hybrid index builder
│   └── retrieval.py         # EnsembleRetriever (RRF: GraphRetriever + Neo4jVector hybrid)
├── ontology/
│   └── graph.py             # 10 nodes, 10 relationships, Neo4jGraph, custom GraphRetriever
├── decision/
│   ├── generator.py         # Single structured RefundDecision LLM evaluator
│   └── guardrails.py        # Raw input, pre-decision, and post-decision guardrails
├── orchestrator/
│   └── workflow.py          # Single 6-node LangGraph StateGraph
├── data/
│   └── refund_policies/     # Sample DEMO policies (transactions.json preserved)
├── evaluation/
│   ├── test_cases.json      # Golden test cases
│   └── evaluate.py          # RAGAS (.ascore) + deterministic metrics + offline LLM judge
├── tests/
│   └── test_refund.py       # 10 scenario tests + GraphRetriever/Ensemble/RAGAS/API tests
├── requirements.txt
├── .env.example
└── README.md
```

## Quick Start

```powershell
cd f:\rag_hackthon\refund_agent
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Configure `GOOGLE_API_KEY` (or `GROQ_API_KEY` with `LLM_PROVIDER=groq`) and `NEO4J_PASSWORD` in `.env`.

Start **Neo4j 5.11+** (Docker):

```powershell
docker run -d --name refund-neo4j -p 7474:7474 -p 7687:7687 -e NEO4J_AUTH=neo4j/your_password neo4j:5
```

Start FastAPI (Swagger UI at `http://127.0.0.1:8000/docs`):

```powershell
uvicorn app:app --reload
```

Ingest sample policies:

```powershell
curl.exe -X POST "http://127.0.0.1:8000/ingest" `
  -F "files=@data/refund_policies/damaged_products_policy.txt" `
  -F "files=@data/refund_policies/return_window_policy.txt" `
  -F "files=@data/refund_policies/non_refundable_policy.txt" `
  -F "files=@data/refund_policies/delayed_delivery_policy.txt"
```

Run tests and offline evaluation:

```powershell
python -m pytest -v
python -m evaluation.evaluate
python -m evaluation.evaluate --skip-ragas --skip-judge
```
