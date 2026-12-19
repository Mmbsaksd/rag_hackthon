"""Minimal FastAPI entrypoint for the Refund Eligibility Verification System."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from config import configure_logging, get_settings
from ontology.graph import check_neo4j_connection
from orchestrator.workflow import refund_workflow
from processing.schemas import IngestionResponse, RefundDecision
from rag.ingestion import SUPPORTED_EXTENSIONS, get_vector_store, ingest_policy_files

configure_logging()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    Path(settings.policies_directory).mkdir(parents=True, exist_ok=True)
    Path(settings.chroma_persist_directory).mkdir(parents=True, exist_ok=True)
    logger.info("Refund Verification API started (provider=%s).", settings.llm_provider)
    yield


app = FastAPI(
    title="Refund Eligibility Verification API",
    description=(
        "GraphRAG refund eligibility verification (APPROVED, REJECTED, or HUMAN_REVIEW_REQUIRED). "
        "Does not execute actual refunds."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health_check() -> dict:
    """Check API, ChromaDB, and Neo4j connectivity."""
    chroma_ok = False
    chroma_count = None
    chroma_error = None
    try:
        chroma_count = get_vector_store()._collection.count()
        chroma_ok = True
    except Exception as exc:
        chroma_error = str(exc)

    neo4j_ok = check_neo4j_connection()
    return {
        "status": "ok" if (chroma_ok and neo4j_ok) else "degraded",
        "llm_provider": get_settings().llm_provider,
        "chromadb": {"connected": chroma_ok, "policy_chunks": chroma_count, "error": chroma_error},
        "neo4j": {"connected": neo4j_ok},
    }


@app.post("/ingest", response_model=IngestionResponse)
async def ingest_policies(
    files: list[UploadFile] = File(..., description="Policy documents (.pdf, .docx, .txt)"),
    policy_id: str | None = Form(default=None),
    policy_name: str | None = Form(default=None),
) -> IngestionResponse:
    """Upload refund policy documents and ingest into ChromaDB and Neo4j."""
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
