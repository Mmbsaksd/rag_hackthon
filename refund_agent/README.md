# Refund Eligibility Verification System (GraphRAG)

A minimal, readable hackathon project built with **FastAPI**, **LangChain**, **LangGraph**, **ChromaDB**, and **Neo4j**.

> Decisions are eligibility recommendations only (`APPROVED`, `REJECTED`, or `HUMAN_REVIEW_REQUIRED`). The app never executes actual payments or refunds. Policy files in `data/refund_policies/` and `data/transactions.json` are **DEMO DATA** only.

## How It Works

```text
Customer Input (text / image / both)
  → extract_input       (raw input guardrail + Gemini/Groq structured extraction)
  → retrieve_context    (ChromaDB semantic search + Neo4j ontology lookup)
  → pre_guardrail       (checks data, policy availability, missing evidence, conflicts)
      ├── passed → evaluate_refund → post_guardrail → final_response → END
      └── blocked → final_response (HUMAN_REVIEW_REQUIRED) → END
```

Offline evaluation runs the exact same workflow:

```text
evaluation/test_cases.json → LangGraph Workflow → Deterministic Metrics + LLM-as-a-Judge → evaluation_report.json
```

## Project Structure

```text
refund_agent/
├── app.py                   # FastAPI: /health, /ingest, /refund/decision
├── config.py                # Settings + LLM / judge factories
├── processing/
│   ├── input_extraction.py  # Text & image extraction (structured output)
│   └── schemas.py           # Pydantic models
├── rag/
│   ├── ingestion.py         # PDF/DOCX/TXT chunking, embeddings, ChromaDB + Neo4j write
│   └── retrieval.py         # ChromaDB + Neo4j combined GraphRAG context
├── ontology/
│   └── graph.py             # 5-entity, 5-relationship ontology + Neo4j queries
├── decision/
│   ├── generator.py         # Single structured LLM decision function
│   └── guardrails.py        # Raw input, pre-decision, and post-decision guardrails
├── orchestrator/
│   └── workflow.py          # Single 6-node LangGraph StateGraph
├── data/
│   └── refund_policies/     # Sample DEMO policies (transactions.json preserved)
├── evaluation/
│   ├── test_cases.json      # Golden test cases
│   ├── evaluate.py          # Evaluation runner + deterministic metrics
│   └── llm_judge.py         # Offline 1–5 LLM-as-a-Judge
├── tests/
│   └── test_refund.py       # 7 scenario unit tests + checks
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

Set `GOOGLE_API_KEY` (or `GROQ_API_KEY` with `LLM_PROVIDER=groq`) and `NEO4J_PASSWORD` in `.env`, then start Neo4j:

```powershell
docker run -d --name refund-neo4j -p 7474:7474 -p 7687:7687 -e NEO4J_AUTH=neo4j/your_password neo4j:5
```

Start FastAPI and open Swagger UI at `http://127.0.0.1:8000/docs`:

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

Run tests & offline evaluation:

```powershell
python -m pytest -v
python -m evaluation.evaluate --skip-judge   # deterministic metrics only
python -m evaluation.evaluate                # deterministic metrics + LLM-as-a-Judge
```
