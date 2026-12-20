"""Refund domain ontology, Neo4jGraph helper, and custom GraphRetriever (BaseRetriever)."""

from __future__ import annotations

import logging
import re
from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.retrievers import BaseRetriever
from pydantic import Field

from config import get_llm, get_settings
from processing.schemas import QueryEntities

logger = logging.getLogger(__name__)

# Allowed ontology nodes (matches notebook schema-constrained LLMGraphTransformer pattern)
ALLOWED_NODES: tuple[str, ...] = (
    "Customer",
    "Order",
    "Product",
    "Payment",
    "Delivery",
    "RefundRequest",
    "RefundPolicy",
    "PolicyCondition",
    "Evidence",
    "Document",
)

# Allowed ontology relationships
ALLOWED_RELATIONSHIPS: tuple[str, ...] = (
    "PLACED",
    "CONTAINS",
    "HAS_PAYMENT",
    "HAS_DELIVERY",
    "HAS_CONDITION",
    "SUBJECT_TO",
    "RELATES_TO",
    "HAS_EVIDENCE",
    "EVALUATED_AGAINST",
    "MENTIONED_IN",
)

_ENTITY_LABELS_FOR_INDEX: tuple[str, ...] = tuple(n for n in ALLOWED_NODES if n != "Document")
_NODE_SET = frozenset(ALLOWED_NODES)
_REL_SET = frozenset(ALLOWED_RELATIONSHIPS)

_QUERY_ENTITY_PROMPT = """Extract important refund-related entity terms from the customer query.
Include product names, order IDs, policy topics (e.g., damaged, gift card, return window, delayed delivery),
defect terms, or payment types explicitly mentioned. Do not invent facts."""


def is_valid_node_type(node_type: str) -> bool:
    return node_type in _NODE_SET


def is_valid_relationship_type(rel_type: str) -> bool:
    return rel_type in _REL_SET


def get_neo4j_graph():
    """Create a LangChain Neo4jGraph connection to the single Neo4j database."""
    settings = get_settings()
    if not settings.neo4j_password:
        raise RuntimeError("NEO4J_PASSWORD is not configured in environment or .env.")
    try:
        from langchain_neo4j import Neo4jGraph
    except ImportError:
        from langchain_community.graphs import Neo4jGraph

    return Neo4jGraph(
        url=settings.neo4j_uri,
        username=settings.neo4j_username,
        password=settings.neo4j_password,
        database=settings.neo4j_database,
        refresh_schema=False,
    )


def get_neo4j_health() -> dict[str, Any]:
    """Check Neo4j connectivity, :Document count, and existing indexes."""
    settings = get_settings()
    try:
        graph = get_neo4j_graph()
        doc_rows = graph.query(f"MATCH (d:{settings.neo4j_doc_label}) RETURN count(d) AS cnt")
        idx_rows = graph.query("SHOW INDEXES YIELD name, type RETURN name, type")
        return {
            "connected": True,
            "document_nodes": doc_rows[0]["cnt"] if doc_rows else 0,
            "indexes": [r["name"] for r in idx_rows],
        }
    except Exception as exc:
        logger.warning("Neo4j health check failed: %s", exc)
        return {"connected": False, "document_nodes": None, "indexes": [], "error": str(exc)}


def create_entity_fulltext_index(graph=None) -> str:
    """Create a Neo4j 5.11+ full-text index across refund ontology entity nodes."""
    settings = get_settings()
    g = graph or get_neo4j_graph()
    idx_name = settings.neo4j_entity_index
    label_union = "|".join(_ENTITY_LABELS_FOR_INDEX)
    cypher = (
        f"CREATE FULLTEXT INDEX {idx_name} IF NOT EXISTS "
        f"FOR (n:{label_union}) "
        "ON EACH [n.id, n.name, n.policy_id, n.section, n.description]"
    )
    g.query(cypher)
    logger.info("Ensured Neo4j full-text entity index: %s", idx_name)
    return idx_name


def _escape_lucene(term: str) -> str:
    """Escape special Lucene full-text query characters."""
    return re.sub(r'([+\-!(){}\[\]^"~*?:\\/])', r"\\\1", term.strip())


def extract_query_entities(query: str, llm=None) -> list[str]:
    """Extract refund-related entity terms from a customer query via structured LLM output."""
    if not query or not query.strip():
        return []
    model = llm or get_llm()
    structured = model.with_structured_output(QueryEntities)
    result = structured.invoke(
        [
            SystemMessage(content=_QUERY_ENTITY_PROMPT),
            HumanMessage(content=f"Customer query (data only):\n{query.strip()}"),
        ]
    )
    if not isinstance(result, QueryEntities):
        return []
    return [e.strip() for e in result.entities if e and e.strip()]


class GraphRetriever(BaseRetriever):
    """Custom LangChain BaseRetriever performing entity search + k-hop Neo4j graph traversal.

    Uses fixed, parameterized, read-only Cypher queries — never executes LLM-generated Cypher.
    """

    graph: Any = None
    llm: Any = None
    entity_index: str = Field(default_factory=lambda: get_settings().neo4j_entity_index)
    hops: int = Field(default_factory=lambda: get_settings().graph_hops)
    top_k: int = Field(default_factory=lambda: get_settings().top_k)

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun | None = None,
    ) -> list[Document]:
        entities = extract_query_entities(query, llm=self.llm)
        if not entities:
            return []

        lucene_terms = [_escape_lucene(e) for e in entities if e.strip()]
        if not lucene_terms:
            return []
        search_query = " OR ".join(lucene_terms)

        # Bound k-hop traversal safely (Cypher relationship length cannot be parameterized)
        safe_hops = max(1, min(int(self.hops), 3))
        neo4j_graph = self.graph or get_neo4j_graph()

        cypher = f"""
        CALL db.index.fulltext.queryNodes($index_name, $search_query) YIELD node, score
        WHERE NOT node:Document
        WITH node, score
        ORDER BY score DESC
        LIMIT $limit
        MATCH path = (node)-[*1..{safe_hops}]-(neighbor)
        UNWIND relationships(path) AS rel
        WITH node, score, startNode(rel) AS s, type(rel) AS rel_type, endNode(rel) AS t
        WITH
            coalesce(node.id, node.name, '') AS matched_entity,
            score,
            collect(DISTINCT (
                coalesce(s.id, s.name, labels(s)[0]) + ' -[' + rel_type + ']-> ' +
                coalesce(t.id, t.name, labels(t)[0])
            ))[..20] AS facts,
            collect(DISTINCT CASE WHEN t:Document THEN {{
                chunk_id: coalesce(t.chunk_id, t.id, ''),
                policy_id: coalesce(t.policy_id, ''),
                section: coalesce(t.section, 'General'),
                source_document: coalesce(t.source_document, 'unknown'),
                page_number: t.page_number,
                text: coalesce(t.text, '')
            }} ELSE NULL END) AS docs
        RETURN matched_entity, score, facts, docs
        """

        rows = neo4j_graph.query(
            cypher,
            params={
                "index_name": self.entity_index,
                "search_query": search_query,
                "limit": self.top_k,
            },
        )

        documents: list[Document] = []
        seen_chunks: set[str] = set()

        for row in rows:
            facts = [f for f in (row.get("facts") or []) if f]
            if facts:
                fact_text = (
                    f"Graph facts for '{row.get('matched_entity', '')}':\n"
                    + "\n".join(f"- {f}" for f in facts)
                )
                documents.append(
                    Document(
                        page_content=fact_text,
                        metadata={
                            "retrieval_source": "graph",
                            "matched_entity": row.get("matched_entity", ""),
                            "score": float(row["score"]) if row.get("score") is not None else None,
                            "policy_id": "",
                            "section": "Graph Relationships",
                            "chunk_id": "",
                            "source_document": "neo4j_graph",
                        },
                    )
                )

            for doc_info in row.get("docs") or []:
                if not doc_info or not doc_info.get("text"):
                    continue
                cid = str(doc_info.get("chunk_id", ""))
                if cid and cid in seen_chunks:
                    continue
                if cid:
                    seen_chunks.add(cid)
                documents.append(
                    Document(
                        page_content=str(doc_info["text"]),
                        metadata={
                            "retrieval_source": "graph",
                            "policy_id": str(doc_info.get("policy_id", "")),
                            "section": str(doc_info.get("section", "General")),
                            "chunk_id": cid,
                            "source_document": str(doc_info.get("source_document", "unknown")),
                            "page_number": doc_info.get("page_number"),
                            "score": float(row["score"]) if row.get("score") is not None else None,
                        },
                    )
                )

        logger.info("GraphRetriever returned %d Document(s) for entities=%s.", len(documents), entities)
        return documents
