"""Simple policy ingestion: PDF/DOCX/TXT -> chunks -> embeddings -> ChromaDB + Neo4j ontology."""

from __future__ import annotations

import hashlib
import logging
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
from docx import Document as DocxDocument
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import get_settings
from ontology.graph import (
    create_neo4j_driver,
    ensure_constraints,
    extract_ontology_from_text,
    store_policy_in_neo4j,
)
from processing.schemas import IngestionResponse

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}

_POLICY_ID_RE = re.compile(r"\b(POL-[A-Z0-9-]+)\b", re.I)
_SECTION_RE = re.compile(
    r"^(?:#{1,3}\s+(.+)|section\s+(?:\d+(?:\.\d+)*\s*)?[:\-]\s*(.+)|section\s*:\s*(.+))$",
    re.I | re.M,
)


@lru_cache(maxsize=1)
def get_embeddings():
    """Initialize and cache HuggingFace Sentence Transformers embeddings."""
    from langchain_huggingface import HuggingFaceEmbeddings

    model_name = get_settings().embedding_model.strip()
    logger.info("Loading embedding model: %s", model_name)
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def get_vector_store(embeddings=None):
    """Return the persistent ChromaDB vector store."""
    from langchain_chroma import Chroma

    settings = get_settings()
    persist_dir = Path(settings.chroma_persist_directory)
    persist_dir.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=settings.chroma_collection_name,
        embedding_function=embeddings or get_embeddings(),
        persist_directory=str(persist_dir),
    )


def load_policy_pages(file_path: Path) -> list[tuple[int | None, str]]:
    """Extract text from PDF, DOCX, or TXT files as (page_number, text) pairs."""
    ext = file_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type '{ext}'. Allowed: {sorted(SUPPORTED_EXTENSIONS)}")

    if ext == ".pdf":
        with fitz.open(str(file_path)) as doc:
            return [
                (idx, txt)
                for idx, page in enumerate(doc, start=1)
                if (txt := page.get_text("text").strip())
            ]

    if ext == ".docx":
        doc = DocxDocument(str(file_path))
        text = "\n".join(p.text.strip() for p in doc.paragraphs if p.text.strip())
        return [(None, text)] if text else []

    text = file_path.read_text(encoding="utf-8", errors="ignore").strip()
    return [(None, text)] if text else []


def _detect_policy_id(text: str, filename: str, explicit_id: str | None = None) -> str:
    if explicit_id and explicit_id.strip():
        return explicit_id.strip().upper()
    match = _POLICY_ID_RE.search(text)
    if match:
        return match.group(1).upper()
    slug = re.sub(r"[^A-Z0-9]+", "-", Path(filename).stem.upper()).strip("-")
    return f"POL-{slug[:32]}" if slug else "POL-GENERAL"


def _detect_section(text: str, default: str = "General") -> str:
    match = _SECTION_RE.search(text)
    if match:
        value = match.group(1) or match.group(2) or match.group(3) or ""
        if value.strip():
            return value.strip()[:120]
    return default


def _chunk_id(source: str, policy_id: str, page_number: int | None, content: str) -> str:
    digest = hashlib.sha1(
        f"{source}|{policy_id}|{page_number}|{content.strip()}".encode("utf-8")
    ).hexdigest()[:12].upper()
    return f"CHUNK-{digest}"


def build_policy_documents(
    file_path: Path,
    policy_id: str | None = None,
    policy_name: str | None = None,
) -> list[Document]:
    """Load, chunk, and attach policy metadata to LangChain Documents."""
    settings = get_settings()
    pages = load_policy_pages(file_path)
    if not pages:
        return []

    source_doc = file_path.name
    full_text = "\n\n".join(text for _, text in pages)
    current_pid = _detect_policy_id(full_text, source_doc, explicit_id=policy_id)
    doc_name = (
        policy_name.strip()
        if policy_name and policy_name.strip()
        else file_path.stem.replace("_", " ").replace("-", " ").title()
    )
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\nPolicy ", "\n\nPOL-", "\n\n## ", "\n\n", "\n", ". ", " "],
    )

    docs: list[Document] = []
    current_section = "General"

    for page_num, page_text in pages:
        for raw_chunk in splitter.split_text(page_text):
            content = raw_chunk.strip()
            if not content:
                continue
            if policy_id and policy_id.strip():
                chunk_pid = policy_id.strip().upper()
            elif _POLICY_ID_RE.search(content):
                chunk_pid = _detect_policy_id(content, source_doc)
                current_pid = chunk_pid
            else:
                chunk_pid = current_pid

            current_section = _detect_section(content, default=current_section)
            meta: dict[str, Any] = {
                "policy_id": chunk_pid,
                "policy_name": doc_name,
                "section": current_section,
                "source_document": source_doc,
                "chunk_id": _chunk_id(source_doc, chunk_pid, page_num, content),
            }
            if page_num is not None:
                meta["page_number"] = int(page_num)

            docs.append(Document(page_content=content, metadata=meta))
    return docs


def ingest_policy_files(
    file_paths: list[Path],
    policy_id: str | None = None,
    policy_name: str | None = None,
    vector_store=None,
    neo4j_driver=None,
    llm=None,
) -> IngestionResponse:
    """Ingest policy documents into ChromaDB and extract ontology entities into Neo4j."""
    settings = get_settings()
    store = vector_store if vector_store is not None else get_vector_store()

    owns_driver = False
    driver = neo4j_driver
    errors: list[str] = []

    if driver is None:
        try:
            driver = create_neo4j_driver()
            owns_driver = True
        except Exception as exc:
            errors.append(f"Neo4j unavailable: {exc}")
            logger.error("Neo4j unavailable during ingestion: %s", exc)

    if driver is not None:
        try:
            ensure_constraints(driver, settings.neo4j_database)
        except Exception as exc:
            errors.append(f"Neo4j constraint setup failed: {exc}")

    docs_processed = 0
    chunks_stored = 0
    entities_stored = 0
    relationships_stored = 0
    policy_ids: set[str] = set()

    try:
        for fp in file_paths:
            docs = build_policy_documents(fp, policy_id=policy_id, policy_name=policy_name)
            if not docs:
                errors.append(f"No readable text found in '{fp.name}'.")
                continue

            unique_docs = {d.metadata["chunk_id"]: d for d in docs}
            batch = list(unique_docs.values())
            store.add_documents(documents=batch, ids=list(unique_docs.keys()))
            docs_processed += 1
            chunks_stored += len(batch)

            for doc in batch:
                meta = doc.metadata
                pid = meta["policy_id"]
                policy_ids.add(pid)
                if driver is None:
                    continue

                extraction = None
                try:
                    extraction = extract_ontology_from_text(doc.page_content, policy_id=pid, llm=llm)
                except Exception as exc:
                    errors.append(f"Ontology extraction failed for {pid}/{meta['chunk_id']}: {exc}")

                try:
                    ent_n, rel_n = store_policy_in_neo4j(
                        driver, settings.neo4j_database, meta, doc.page_content, extraction
                    )
                    entities_stored += ent_n
                    relationships_stored += rel_n
                except Exception as exc:
                    errors.append(f"Neo4j write failed for {pid}/{meta['chunk_id']}: {exc}")

        status = "error" if docs_processed == 0 else ("partial" if errors else "ok")
        return IngestionResponse(
            status=status,
            documents_processed=docs_processed,
            chunks_stored=chunks_stored,
            entities_stored=entities_stored,
            relationships_stored=relationships_stored,
            policy_ids=sorted(policy_ids),
            errors=errors,
        )
    finally:
        if owns_driver and driver is not None:
            driver.close()
