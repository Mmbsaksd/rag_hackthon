"""Combined GraphRAG retrieval: ChromaDB semantic search + Neo4j ontology lookup."""

from __future__ import annotations

import logging
from typing import Any

from config import get_settings
from ontology.graph import query_related_graph
from processing.schemas import InputExtractionResult
from rag.ingestion import get_vector_store

logger = logging.getLogger(__name__)


def retrieve_policy_chunks(
    query: str,
    top_k: int | None = None,
    policy_id: str | None = None,
    vector_store=None,
) -> list[dict[str, Any]]:
    """Semantic similarity search against persistent ChromaDB."""
    if not query or not query.strip():
        return []

    k = top_k or get_settings().top_k
    store = vector_store if vector_store is not None else get_vector_store()
    search_filter = {"policy_id": policy_id.strip().upper()} if policy_id else None

    if search_filter:
        results = store.similarity_search_with_score(query.strip(), k=k, filter=search_filter)
    else:
        results = store.similarity_search_with_score(query.strip(), k=k)

    chunks: list[dict[str, Any]] = []
    for doc, distance in results:
        meta = dict(doc.metadata or {})
        chunks.append(
            {
                "policy_id": str(meta.get("policy_id", "")),
                "policy_name": str(meta.get("policy_name", "")),
                "section": str(meta.get("section", "General")),
                "page_number": meta.get("page_number"),
                "source_document": str(meta.get("source_document", "unknown")),
                "chunk_id": str(meta.get("chunk_id", "")),
                "content": doc.page_content,
                "score": float(distance) if distance is not None else None,
            }
        )
    return chunks


def format_combined_context(
    vector_results: list[dict[str, Any]],
    graph_results: dict[str, Any] | None,
) -> str:
    """Merge ChromaDB chunks and Neo4j graph facts into a single context string."""
    parts: list[str] = []

    if vector_results:
        parts.append("### Retrieved Policy Chunks (ChromaDB)")
        for idx, c in enumerate(vector_results, start=1):
            page = f" | page={c['page_number']}" if c.get("page_number") is not None else ""
            parts.append(
                f"[{idx}] policy_id={c.get('policy_id')} | section={c.get('section')} | "
                f"chunk_id={c.get('chunk_id')} | source={c.get('source_document')}{page}\n"
                f"{c.get('content', '').strip()}"
            )
    else:
        parts.append("### Retrieved Policy Chunks (ChromaDB)\nNONE RETRIEVED.")

    relationships = (graph_results or {}).get("relationships") or []
    if relationships:
        parts.append("### Related Ontology Facts (Neo4j)")
        for rel in dict.fromkeys(relationships):
            parts.append(f"- {rel}")

    return "\n\n".join(parts)


def retrieve_context(
    query: str,
    extracted: InputExtractionResult | None,
    vector_store=None,
    neo4j_driver=None,
) -> tuple[list[dict[str, Any]], dict[str, Any], str, list[str]]:
    """Run vector + graph retrieval and return (vector_results, graph_results, context, errors)."""
    errors: list[str] = []
    vector_results: list[dict[str, Any]] = []
    graph_results: dict[str, Any] = {"policies": [], "relationships": []}

    try:
        vector_results = retrieve_policy_chunks(query, vector_store=vector_store)
    except Exception as exc:
        logger.error("ChromaDB retrieval failed: %s", exc)
        errors.append(f"Vector retrieval error: {exc}")

    matched_pids = [c["policy_id"] for c in vector_results if c.get("policy_id")]
    try:
        graph_results = query_related_graph(extracted, policy_ids=matched_pids, driver=neo4j_driver)
    except Exception as exc:
        logger.error("Neo4j retrieval failed: %s", exc)
        errors.append(f"Graph retrieval error: {exc}")

    combined = format_combined_context(vector_results, graph_results)
    return vector_results, graph_results, combined, errors
