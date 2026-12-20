"""Combined GraphRAG retrieval using EnsembleRetriever (GraphRetriever + Neo4jVector hybrid)."""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.documents import Document

from config import get_settings
from ontology.graph import GraphRetriever, get_neo4j_graph
from processing.schemas import InputExtractionResult
from rag.ingestion import build_hybrid_vector_store

logger = logging.getLogger(__name__)


def _get_ensemble_retriever_class():
    try:
        from langchain_classic.retrievers import EnsembleRetriever
    except ImportError:
        from langchain.retrievers import EnsembleRetriever
    return EnsembleRetriever


def build_ensemble_retriever(
    graph_retriever=None,
    vector_retriever=None,
    graph_weight: float | None = None,
    vector_weight: float | None = None,
):
    """Combine GraphRetriever and Neo4j hybrid vector retriever with Reciprocal Rank Fusion."""
    settings = get_settings()
    g_weight = settings.graph_weight if graph_weight is None else graph_weight
    v_weight = settings.vector_weight if vector_weight is None else vector_weight

    if graph_retriever is None:
        graph_retriever = GraphRetriever(
            graph=get_neo4j_graph(),
            hops=settings.graph_hops,
            top_k=settings.top_k,
        )
    if vector_retriever is None:
        hybrid_store = build_hybrid_vector_store()
        vector_retriever = hybrid_store.as_retriever(search_kwargs={"k": settings.top_k})

    EnsembleRetriever = _get_ensemble_retriever_class()
    return EnsembleRetriever(
        retrievers=[graph_retriever, vector_retriever],
        weights=[g_weight, v_weight],
    )


def _documents_to_results(docs: list[Document]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Split EnsembleRetriever Documents into policy chunk dicts and graph relationship facts."""
    policy_chunks: list[dict[str, Any]] = []
    relationships: list[str] = []
    graph_policies: list[dict[str, Any]] = []
    seen_chunks: set[str] = set()

    for doc in docs:
        meta = dict(doc.metadata or {})
        source = str(meta.get("retrieval_source", "vector"))
        cid = str(meta.get("chunk_id", ""))
        pid = str(meta.get("policy_id", ""))

        if source == "graph" and not cid:
            for line in doc.page_content.splitlines():
                if "-> " in line or "]->(" in line:
                    relationships.append(line.lstrip("- ").strip())
            continue

        if cid and cid in seen_chunks:
            continue
        if cid:
            seen_chunks.add(cid)

        chunk_dict = {
            "policy_id": pid,
            "policy_name": str(meta.get("policy_name", "")),
            "section": str(meta.get("section", "General")),
            "page_number": meta.get("page_number"),
            "source_document": str(meta.get("source_document", "unknown")),
            "chunk_id": cid,
            "content": doc.page_content,
            "retrieval_source": source,
            "score": meta.get("score"),
        }
        policy_chunks.append(chunk_dict)
        if source == "graph" and pid:
            graph_policies.append(chunk_dict)

    return policy_chunks, {"policies": graph_policies, "relationships": list(dict.fromkeys(relationships))}


def format_combined_context(
    vector_results: list[dict[str, Any]],
    graph_results: dict[str, Any] | None,
) -> str:
    """Format EnsembleRetriever policy chunks and Neo4j graph facts into one LLM context."""
    parts: list[str] = []

    if vector_results:
        parts.append("### Retrieved Policy Chunks (Neo4j Hybrid + GraphRAG RRF)")
        for idx, c in enumerate(vector_results, start=1):
            page = f" | page={c['page_number']}" if c.get("page_number") is not None else ""
            parts.append(
                f"[{idx}] policy_id={c.get('policy_id')} | section={c.get('section')} | "
                f"chunk_id={c.get('chunk_id')} | source={c.get('source_document')}{page} | "
                f"via={c.get('retrieval_source', 'vector')}\n"
                f"{c.get('content', '').strip()}"
            )
    else:
        parts.append("### Retrieved Policy Chunks (Neo4j Hybrid + GraphRAG RRF)\nNONE RETRIEVED.")

    relationships = (graph_results or {}).get("relationships") or []
    if relationships:
        parts.append("### Related Ontology Facts (Neo4j Graph Traversal)")
        for rel in dict.fromkeys(relationships):
            parts.append(f"- {rel}")

    return "\n\n".join(parts)


def retrieve_context(
    query: str,
    extracted: InputExtractionResult | None = None,
    ensemble_retriever=None,
) -> tuple[list[dict[str, Any]], dict[str, Any], str, list[str]]:
    """Run EnsembleRetriever (GraphRetriever + Neo4jVector hybrid) and return combined context."""
    errors: list[str] = []
    if not query or not query.strip():
        return [], {"policies": [], "relationships": []}, format_combined_context([], {}), errors

    try:
        retriever = ensemble_retriever or build_ensemble_retriever()
        docs = retriever.invoke(query.strip())
        chunks, graph_results = _documents_to_results(docs)
        return chunks, graph_results, format_combined_context(chunks, graph_results), errors
    except Exception as exc:
        logger.error("Neo4j GraphRAG retrieval failed: %s", exc)
        errors.append(f"GraphRAG retrieval error: {exc}")
        return [], {"policies": [], "relationships": []}, format_combined_context([], {}), errors
