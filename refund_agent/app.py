"""Minimal FastAPI entrypoint for the Neo4j GraphRAG Refund Verification System."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from config import configure_logging, get_settings
from ontology.graph import get_neo4j_health
from orchestrator.workflow import refund_workflow
from processing.schemas import IngestionResponse, RefundDecision
from rag.ingestion import SUPPORTED_EXTENSIONS, ingest_policy_files

configure_logging()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    Path(get_settings().policies_directory).mkdir(parents=True, exist_ok=True)
    logger.info("Refund Verification API started (provider=%s).", get_settings().llm_provider)
    yield


app = FastAPI(
    title="Refund Eligibility Verification API (Neo4j GraphRAG)",
    description=(
        "Single-database Neo4j GraphRAG refund verification using LangChain, LangGraph, "
        "Neo4jVector hybrid search, GraphRetriever, and EnsembleRetriever (RRF). "
        "Returns APPROVED, REJECTED, or HUMAN_REVIEW_REQUIRED only — never executes refunds."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health_check() -> dict:
    """Check API and Neo4j (vector index + knowledge graph) health."""
    neo4j_status = get_neo4j_health()
    return {
        "status": "ok" if neo4j_status["connected"] else "degraded",
        "llm_provider": get_settings().llm_provider,
        "neo4j": neo4j_status,
    }


@app.post("/ingest", response_model=IngestionResponse)
async def ingest_policies(
    files: list[UploadFile] = File(..., description="Policy documents (.pdf, .docx, .txt)"),
    policy_id: str | None = Form(default=None),
    policy_name: str | None = Form(default=None),
) -> IngestionResponse:
    """Upload policy documents and ingest into Neo4j graph + hybrid vector index."""
    policies_dir = Path(get_settings().policies_directory)
    policies_dir.mkdir(parents=True, exist_ok=True)

    saved_paths: list[Path] = []
    for upload in files:
        filename = Path(upload.filename or "").name
        if not filename or Path(filename).suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file '{upload.filename}'. Allowed: {sorted(SUPPORTED_EXTENSIONS)}",
            )
        data = await upload.read()
        if not data:
            raise HTTPException(status_code=400, detail=f"File '{filename}' is empty.")
        dest = policies_dir / filename
        dest.write_bytes(data)
        saved_paths.append(dest)

    try:
        return ingest_policy_files(saved_paths, policy_id=policy_id, policy_name=policy_name)
    except Exception as exc:
        logger.exception("Policy ingestion failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc


@app.post("/refund/decision", response_model=RefundDecision)
async def refund_decision(
    query: str | None = Form(default=None, description="Customer refund request text"),
    image: UploadFile | None = File(default=None, description="Receipt, invoice, or damage photo"),
) -> RefundDecision:
    """Evaluate refund eligibility from text, image, or both via LangGraph."""
    clean_query = query.strip() if query else None
    image_bytes = None
    image_filename = None

    if image is not None:
        image_filename = Path(image.filename or "upload.png").name
        data = await image.read()
        if data:
            image_bytes = data

    if not clean_query and not image_bytes:
        raise HTTPException(status_code=400, detail="Provide 'query' text, an 'image', or both.")

    try:
        state = refund_workflow.invoke(
            {
                "raw_query": clean_query,
                "image_bytes": image_bytes,
                "image_filename": image_filename,
            }
        )
        return RefundDecision(**state["final_output"])
    except Exception as exc:
        logger.exception("Refund verification failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Refund verification failed: {exc}") from exc
