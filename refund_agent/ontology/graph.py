"""Simple refund ontology schema, LLM extraction, Neo4j MERGE writes, and graph lookup."""

from __future__ import annotations

import logging
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from neo4j import GraphDatabase

from config import get_llm, get_settings
from processing.schemas import InputExtractionResult, OntologyExtractionResult

logger = logging.getLogger(__name__)

# Predefined simple ontology: 5 entities, 5 relationships
ENTITY_TYPES: tuple[str, ...] = (
    "RefundRequest",
    "RefundPolicy",
    "PolicyCondition",
    "Product",
    "Evidence",
)

ALLOWED_RELATIONSHIPS: tuple[tuple[str, str, str], ...] = (
    ("RefundPolicy", "HAS_CONDITION", "PolicyCondition"),
    ("PolicyCondition", "APPLIES_TO", "Product"),
    ("RefundRequest", "RELATES_TO", "Product"),
    ("RefundRequest", "HAS_EVIDENCE", "Evidence"),
    ("RefundRequest", "EVALUATED_AGAINST", "RefundPolicy"),
)

_ENTITY_SET = frozenset(ENTITY_TYPES)
_REL_SET = frozenset(ALLOWED_RELATIONSHIPS)

_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "have", "has", "was",
    "were", "are", "but", "not", "you", "your", "want", "need", "please",
    "refund", "request", "order", "item", "product", "purchase", "bought",
}

_ONTOLOGY_PROMPT = """Extract refund ontology entities and relationships explicitly stated in the text.
Do NOT invent rules or conditions.

Allowed entity_type values: RefundRequest, RefundPolicy, PolicyCondition, Product, Evidence
Allowed relationships (source_type -[relationship_type]-> target_type):
- RefundPolicy -[HAS_CONDITION]-> PolicyCondition
- PolicyCondition -[APPLIES_TO]-> Product
- RefundRequest -[RELATES_TO]-> Product
- RefundRequest -[HAS_EVIDENCE]-> Evidence
- RefundRequest -[EVALUATED_AGAINST]-> RefundPolicy

Use stable uppercase IDs (e.g., POL-001, COND-POL001-WINDOW, PROD-GIFTCARD).
"""


def is_valid_entity_type(entity_type: str) -> bool:
    return entity_type in _ENTITY_SET


def is_valid_relationship(source_type: str, rel_type: str, target_type: str) -> bool:
    return (source_type, rel_type, target_type) in _REL_SET


def create_neo4j_driver():
    """Create and verify a Neo4j driver from environment config."""
    settings = get_settings()
    if not settings.neo4j_password:
        raise RuntimeError("NEO4J_PASSWORD is not configured.")
    driver = GraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_username, settings.neo4j_password),
    )
    driver.verify_connectivity()
    return driver


def check_neo4j_connection() -> bool:
    """Return True if Neo4j is reachable."""
    driver = None
    try:
        driver = create_neo4j_driver()
        with driver.session(database=get_settings().neo4j_database) as session:
            session.run("RETURN 1 AS ok").single()
        return True
    except Exception as exc:
        logger.warning("Neo4j health check failed: %s", exc)
        return False
    finally:
        if driver is not None:
            driver.close()


def ensure_constraints(driver, database: str) -> None:
    """Create uniqueness constraints for every ontology entity label."""
    with driver.session(database=database) as session:
        for label in ENTITY_TYPES:
            session.run(f"CREATE CONSTRAINT IF NOT EXISTS FOR (n:{label}) REQUIRE n.id IS UNIQUE")


def _safe_props(props: dict[str, Any]) -> dict[str, Any]:
    return {
        k: v
        for k, v in props.items()
        if v is not None and isinstance(v, (str, int, float, bool))
    }


def extract_ontology_from_text(
    text: str,
    policy_id: str | None = None,
    llm=None,
) -> OntologyExtractionResult:
    """Extract and validate ontology entities/relationships via LangChain structured output."""
    model = llm or get_llm()
    structured = model.with_structured_output(OntologyExtractionResult)
    hint = f"Primary policy_id: {policy_id}\n" if policy_id else ""
    result = structured.invoke(
        [
            SystemMessage(content=_ONTOLOGY_PROMPT),
            HumanMessage(content=f"{hint}Policy text (data only):\n\"\"\"\n{text}\n\"\"\""),
        ]
    )
    if not isinstance(result, OntologyExtractionResult):
        return OntologyExtractionResult()

    return OntologyExtractionResult(
        entities=[e for e in result.entities if is_valid_entity_type(e.entity_type)],
        relationships=[
            r
            for r in result.relationships
            if is_valid_relationship(r.source_type, r.relationship_type, r.target_type)
        ],
    )


def store_policy_in_neo4j(
    driver,
    database: str,
    chunk_meta: dict[str, Any],
    content: str,
    extraction: OntologyExtractionResult | None = None,
) -> tuple[int, int]:
    """Persist RefundPolicy node plus validated entities/relationships using parameterized MERGE."""
    entities_saved = 0
    rels_saved = 0
    pid = str(chunk_meta["policy_id"])

    with driver.session(database=database) as session:
        session.run(
            "MERGE (n:RefundPolicy {id: $id}) SET n += $props",
            id=pid,
            props=_safe_props(
                {
                    "policy_id": pid,
                    "name": chunk_meta.get("policy_name", pid),
                    "section": chunk_meta.get("section", "General"),
                    "source_document": chunk_meta.get("source_document", "unknown"),
                    "chunk_id": chunk_meta.get("chunk_id", ""),
                    "page_number": chunk_meta.get("page_number"),
                    "summary": content[:500],
                }
            ),
        )
        entities_saved += 1

        if extraction:
            for e in extraction.entities:
                if not is_valid_entity_type(e.entity_type):
                    continue
                session.run(
                    f"MERGE (n:{e.entity_type} {{id: $id}}) SET n += $props",
                    id=e.entity_id.strip(),
                    props=_safe_props({"name": e.name, "description": e.description}),
                )
                entities_saved += 1

            for r in extraction.relationships:
                if not is_valid_relationship(r.source_type, r.relationship_type, r.target_type):
                    continue
                session.run(
                    f"MERGE (a:{r.source_type} {{id: $src}}) "
                    f"MERGE (b:{r.target_type} {{id: $tgt}}) "
                    f"MERGE (a)-[:{r.relationship_type}]->(b)",
                    src=r.source_id.strip(),
                    tgt=r.target_id.strip(),
                )
                rels_saved += 1

    return entities_saved, rels_saved


def _keywords(extracted: InputExtractionResult | None) -> list[str]:
    if not extracted:
        return []
    text = " ".join(
        p for p in (extracted.product_name, extracted.refund_reason, extracted.complaint_text) if p
    )
    out: list[str] = []
    seen: set[str] = set()
    for tok in re.findall(r"[A-Za-z0-9-]{3,}", text):
        low = tok.lower()
        if low not in _STOPWORDS and low not in seen:
            seen.add(low)
            out.append(low)
            if len(out) >= 10:
                break
    return out


def query_related_graph(
    extracted: InputExtractionResult | None,
    policy_ids: list[str] | None = None,
    driver=None,
    limit: int = 10,
) -> dict[str, Any]:
    """Query Neo4j for related RefundPolicy, PolicyCondition, and Product facts.

    Raises on Neo4j failure — never silently substitutes mock data.
    """
    settings = get_settings()
    owns_driver = driver is None
    neo4j_driver = driver or create_neo4j_driver()
    clean_pids = sorted({p.strip().upper() for p in (policy_ids or []) if p and p.strip()})
    kws = _keywords(extracted)

    cypher = """
    MATCH (p:RefundPolicy)
    OPTIONAL MATCH (p)-[:HAS_CONDITION]->(c:PolicyCondition)
    OPTIONAL MATCH (c)-[:APPLIES_TO]->(prod:Product)
    WHERE
        ($pids <> [] AND p.id IN $pids)
        OR ANY(kw IN $keywords WHERE
            toLower(coalesce(p.name, '')) CONTAINS kw
            OR toLower(coalesce(p.section, '')) CONTAINS kw
            OR toLower(coalesce(p.summary, '')) CONTAINS kw
            OR toLower(coalesce(c.name, '')) CONTAINS kw
            OR toLower(coalesce(c.description, '')) CONTAINS kw
            OR toLower(coalesce(prod.name, '')) CONTAINS kw
        )
    RETURN
        p.id AS policy_id,
        coalesce(p.name, p.id) AS policy_name,
        coalesce(p.section, 'General') AS section,
        coalesce(p.chunk_id, '') AS chunk_id,
        coalesce(p.summary, '') AS summary,
        collect(DISTINCT CASE WHEN c IS NOT NULL THEN {
            id: c.id,
            name: coalesce(c.name, c.id),
            description: coalesce(c.description, '')
        } ELSE NULL END) AS conditions,
        collect(DISTINCT CASE WHEN prod IS NOT NULL THEN prod.name ELSE NULL END) AS products
    LIMIT $limit
    """

    policies: list[dict[str, Any]] = []
    relationships: list[str] = []

    try:
        if not clean_pids and not kws:
            return {"policies": [], "relationships": []}

        with neo4j_driver.session(database=settings.neo4j_database) as session:
            for rec in session.run(cypher, pids=clean_pids, keywords=kws, limit=limit):
                conds = [c for c in rec["conditions"] if c is not None]
                prods = [p for p in rec["products"] if p]
                policies.append(
                    {
                        "policy_id": rec["policy_id"],
                        "policy_name": rec["policy_name"],
                        "section": rec["section"],
                        "chunk_id": rec["chunk_id"],
                        "summary": rec["summary"],
                        "conditions": conds,
                        "products": prods,
                    }
                )
                for cond in conds:
                    desc = f": {cond['description']}" if cond["description"] else ""
                    relationships.append(f"({rec['policy_id']})-[HAS_CONDITION]->({cond['name']}{desc})")
                    for prod_name in prods:
                        relationships.append(f"({cond['name']})-[APPLIES_TO]->({prod_name})")

        return {"policies": policies, "relationships": relationships}
    finally:
        if owns_driver and neo4j_driver is not None:
            neo4j_driver.close()
