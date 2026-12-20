# 03 — Neo4j Knowledge Graph Data Model

![Neo4j Knowledge Graph Data Model](images/03_neo4j_data_model.svg)

- **Mermaid source:** [03_neo4j_data_model.mmd](diagrams/03_neo4j_data_model.mmd)

## Purpose

Document the actual Neo4j node labels, relationship types, `:Document` properties, and index structures defined in `ontology/graph.py` and `rag/ingestion.py`.

## Step-by-Step Explanation

1. **Ontology node labels (`ALLOWED_NODES`, 10 total):**
   - `Customer`, `Order`, `Product`, `Payment`, `Delivery`, `RefundRequest`, `RefundPolicy`, `PolicyCondition`, `Evidence`, `Document`.
2. **Ontology relationship types (`ALLOWED_RELATIONSHIPS`, 10 total):**
   - `PLACED`, `CONTAINS`, `HAS_PAYMENT`, `HAS_DELIVERY`, `HAS_CONDITION`, `SUBJECT_TO`, `RELATES_TO`, `HAS_EVIDENCE`, `EVALUATED_AGAINST`, `MENTIONED_IN`.
3. **Document chunk nodes (`:Document`):**
   - `_ensure_document_metadata()` merges each chunk on `{id: $id}` (where `id == chunk_id`) with properties `text`, `chunk_id`, `policy_id`, `policy_name`, `section`, `source_document`, and `page_number`.
   - `Neo4jVector.from_existing_graph()` writes vector embeddings onto the `embedding` property of these same `:Document` nodes and creates the native vector index (`refund_policy_vector_index`) and BM25 keyword index (`refund_policy_keyword_index`).
4. **Source references & graph linkage:**
   - `graph.add_graph_documents(graph_docs, baseEntityLabel=True, include_source=True)` stores extracted entities with the `:__Entity__` base label and links them to their source `:Document` nodes.
   - `create_entity_fulltext_index()` creates `refund_entity_fulltext_index` across the 9 non-`Document` labels on `[n.id, n.name, n.policy_id, n.section, n.description]`.
5. **Graph traversal at query time:**
   - `GraphRetriever` searches `refund_entity_fulltext_index` (filtering `WHERE NOT node:Document`), traverses `[*1..hops]` (default `2`, clamped to `1..3`), collects up to `20` distinct relationship fact strings per matched entity, and returns any reached `:Document` nodes with their full metadata.

## Relevant Python Files

- [ontology/graph.py](../../ontology/graph.py)
- [rag/ingestion.py](../../rag/ingestion.py)
- [config.py](../../config.py)

## Important Classes and Functions

- `ontology/graph.py`: `ALLOWED_NODES`, `ALLOWED_RELATIONSHIPS`, `_ENTITY_LABELS_FOR_INDEX`, `is_valid_node_type()`, `is_valid_relationship_type()`, `create_entity_fulltext_index()`, `GraphRetriever`
- `rag/ingestion.py`: `_ensure_document_metadata()`, `build_hybrid_vector_store()`

## Data Flow

- **Entities:** Policy chunk text → `LLMGraphTransformer` → entity nodes linked to `:Document` source nodes.
- **Embeddings:** `:Document.text` → `all-MiniLM-L6-v2` → `:Document.embedding` → `refund_policy_vector_index`.
- **Keywords:** `:Document.text` → `refund_policy_keyword_index`.
- **Entity Lookup:** Entity properties (`id`, `name`, `policy_id`, `section`, `description`) → `refund_entity_fulltext_index`.

## Actual Implementation Status

- **Implemented:** All 10 `ALLOWED_NODES`, all 10 `ALLOWED_RELATIONSHIPS`, `:Document` property merge, `include_source=True`, full-text entity index DDL, and `Neo4jVector` hybrid index configuration.
- **Not invented:** Diagram arrows between domain nodes represent the intended refund semantics of the flat `ALLOWED_RELATIONSHIPS` allow-list; strict `(source, rel, target)` triple constraints are **not** currently passed to `LLMGraphTransformer`.

## Known Limitations

- `data/transactions.json` is preserved demo data, **not** loaded into Neo4j by any current code path.
- `is_valid_node_type()` and `is_valid_relationship_type()` exist in `ontology/graph.py` as helpers but are not called during `ingest_policy_files()` (schema constraint is delegated to `LLMGraphTransformer`).
- Because `include_source=True` uses LangChain's default source-edge naming (`MENTIONS`), live graphs may contain both `MENTIONS` and `MENTIONED_IN` depending on LLM output and LangChain package version.
