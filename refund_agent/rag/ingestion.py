"""Single-database Neo4j ingestion: PDF/DOCX/TXT -> LLMGraphTransformer -> Neo4j + Hybrid Vector Index."""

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

from config import get_llm, get_settings
from ontology.graph import (
    ALLOWED_NODES,
    ALLOWED_RELATIONSHIPS,
    create_entity_fulltext_index,
    get_neo4j_graph,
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


def get_neo4j_vector_class():
    """Import Neo4jVector (prefer langchain_neo4j, fallback to langchain_community)."""
    try:
        from langchain_neo4j import Neo4jVector
    except ImportError:
        from langchain_community.vectorstores import Neo4jVector
    return Neo4jVector


def build_hybrid_vector_store(embeddings=None):
    """Build or attach Neo4jVector hybrid index (vector + BM25 full-text) on :Document nodes."""
    settings = get_settings()
    Neo4jVector = get_neo4j_vector_class()
    return Neo4jVector.from_existing_graph(
        embedding=embeddings or get_embeddings(),
        url=settings.neo4j_uri,
        username=settings.neo4j_username,
        password=settings.neo4j_password,
        database=settings.neo4j_database,
        index_name=settings.neo4j_vector_index,
        keyword_index_name=settings.neo4j_keyword_index,
        search_type="hybrid",
        node_label=settings.neo4j_doc_label,
        text_node_properties=["text"],
        embedding_node_property="embedding",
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
    """Load, split, and attach policy metadata to LangChain Documents."""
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
            cid = _chunk_id(source_doc, chunk_pid, page_num, content)
            meta: dict[str, Any] = {
                "id": cid,
                "policy_id": chunk_pid,
                "policy_name": doc_name,
                "section": current_section,
                "source_document": source_doc,
                "chunk_id": cid,
            }
            if page_num is not None:
                meta["page_number"] = int(page_num)

            docs.append(Document(page_content=content, metadata=meta))
    return docs


def _ensure_document_metadata(graph, docs: list[Document]) -> None:
    """Persist policy metadata directly on :Document nodes so hybrid vector & graph lookups match."""
    label = get_settings().neo4j_doc_label
    for doc in docs:
        meta = doc.metadata
        graph.query(
            f"MERGE (d:{label} {{id: $id}}) "
            "SET d.text = $text, "
            "    d.chunk_id = $chunk_id, "
            "    d.policy_id = $policy_id, "
            "    d.policy_name = $policy_name, "
            "    d.section = $section, "
            "    d.source_document = $source_document, "
            "    d.page_number = $page_number",
            params={
                "id": meta["chunk_id"],
                "text": doc.page_content,
                "chunk_id": meta["chunk_id"],
                "policy_id": meta["policy_id"],
                "policy_name": meta["policy_name"],
                "section": meta["section"],
                "source_document": meta["source_document"],
                "page_number": meta.get("page_number"),
            },
        )


def ingest_policy_files(
    file_paths: list[Path],
    policy_id: str | None = None,
    policy_name: str | None = None,
    neo4j_graph=None,
    transformer=None,
    embeddings=None,
    build_index: bool = True,
) -> IngestionResponse:
    """Ingest policy documents into Neo4j using LLMGraphTransformer + Neo4jVector hybrid index."""
    graph = neo4j_graph or get_neo4j_graph()
    if transformer is None:
        from langchain_experimental.graph_transformers import LLMGraphTransformer

        graph_transformer = LLMGraphTransformer(
            llm=get_llm(),
            allowed_nodes=list(ALLOWED_NODES),
            allowed_relationships=list(ALLOWED_RELATIONSHIPS),
        )
    else:
        graph_transformer = transformer

    docs_processed = 0
    all_chunks: list[Document] = []
    graph_docs_stored = 0
    policy_ids: set[str] = set()
    errors: list[str] = []

    for fp in file_paths:
        docs = build_policy_documents(fp, policy_id=policy_id, policy_name=policy_name)
        if not docs:
            errors.append(f"No readable text found in '{fp.name}'.")
            continue

        # Deduplicate repeated chunks inside batch using deterministic chunk_id
        unique = {d.metadata["chunk_id"]: d for d in docs}
        batch = list(unique.values())
        docs_processed += 1
        all_chunks.extend(batch)
        policy_ids.update(d.metadata["policy_id"] for d in batch)

        # Ensure :Document nodes exist with metadata required for hybrid retrieval
        _ensure_document_metadata(graph, batch)

        # Notebook pattern: LLMGraphTransformer -> convert_to_graph_documents -> add_graph_documents
        graph_docs = graph_transformer.convert_to_graph_documents(batch)
        graph.add_graph_documents(graph_docs, baseEntityLabel=True, include_source=True)
        graph_docs_stored += len(graph_docs)

    if all_chunks:
        try:
            create_entity_fulltext_index(graph)
        except Exception as exc:
            errors.append(f"Full-text entity index setup failed: {exc}")

        if build_index:
            try:
                build_hybrid_vector_store(embeddings=embeddings)
            except Exception as exc:
                errors.append(f"Neo4jVector hybrid index build failed: {exc}")

    status = "error" if docs_processed == 0 else ("partial" if errors else "ok")
    return IngestionResponse(
        status=status,
        documents_processed=docs_processed,
        chunks_stored=len(all_chunks),
        graph_documents_stored=graph_docs_stored,
        policy_ids=sorted(policy_ids),
        errors=errors,
    )
