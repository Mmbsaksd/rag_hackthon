# 02 — Policy Ingestion Pipeline

![Policy Ingestion Pipeline](images/02_ingestion_pipeline.svg)

- **Mermaid source:** [02_ingestion_pipeline.mmd](diagrams/02_ingestion_pipeline.mmd)

## Purpose

Describe how uploaded `.pdf`, `.docx`, and `.txt` policy files are extracted, chunked, enriched with metadata, converted into knowledge-graph documents via `LLMGraphTransformer`, persisted into Neo4j, and indexed for both hybrid vector search and full-text entity search.

## Step-by-Step Explanation

1. `POST /ingest` (`app.py: ingest_policies()`) checks file extensions against `SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}`, rejects empty files with HTTP 400, and saves uploads under `data/refund_policies/`.
2. `ingest_policy_files()` opens a `Neo4jGraph` via `get_neo4j_graph()` and initializes `LLMGraphTransformer` constrained with `ALLOWED_NODES` and `ALLOWED_RELATIONSHIPS` (lazy-imported only when `transformer is None`).
3. `load_policy_pages()` extracts text per page: PyMuPDF (`fitz`) for PDFs (preserving 1-based `page_number`), `python-docx` for DOCX, and `Path.read_text(encoding="utf-8", errors="ignore")` for TXT.
4. `build_policy_documents()` splits text with `RecursiveCharacterTextSplitter` (`chunk_size=800`, `chunk_overlap=120`), detects `policy_id` (`POL-...` regex or filename fallback) and `section`, and computes deterministic SHA-1 `chunk_id` (`CHUNK-...`).
5. Chunks in each file batch are deduplicated by `chunk_id` before writing.
6. `_ensure_document_metadata()` executes a parameterized `MERGE (d:Document {id: $id})` setting `text`, `chunk_id`, `policy_id`, `policy_name`, `section`, `source_document`, and `page_number`.
7. `graph_transformer.convert_to_graph_documents(batch)` extracts entities/relationships and `graph.add_graph_documents(graph_docs, baseEntityLabel=True, include_source=True)` writes them to Neo4j with links to `:Document` nodes.
8. `create_entity_fulltext_index(graph)` creates `refund_entity_fulltext_index` across the 9 non-`Document` ontology labels.
9. `build_hybrid_vector_store()` calls `Neo4jVector.from_existing_graph(..., search_type="hybrid", node_label="Document", text_node_properties=["text"], embedding_node_property="embedding")` using `HuggingFaceEmbeddings` (`sentence-transformers/all-MiniLM-L6-v2`, CPU, normalized embeddings).
10. Returns `IngestionResponse` with `status` (`"ok"`, `"partial"`, or `"error"`), counts, `policy_ids`, and any `errors`.

## Relevant Python Files

- [app.py](../../app.py)
- [rag/ingestion.py](../../rag/ingestion.py)
- [ontology/graph.py](../../ontology/graph.py)
- [config.py](../../config.py)
- [processing/schemas.py](../../processing/schemas.py)

## Important Classes and Functions

- `rag/ingestion.py`: `get_embeddings()`, `get_neo4j_vector_class()`, `build_hybrid_vector_store()`, `load_policy_pages()`, `build_policy_documents()`, `_ensure_document_metadata()`, `ingest_policy_files()`
- `ontology/graph.py`: `ALLOWED_NODES`, `ALLOWED_RELATIONSHIPS`, `get_neo4j_graph()`, `create_entity_fulltext_index()`
- `processing/schemas.py`: `IngestionResponse`

## Data Flow

`UploadFile` bytes → disk file in `data/refund_policies/` → `(page_number, text)` tuples → LangChain `Document` list (with `id`, `chunk_id`, `policy_id`, `policy_name`, `section`, `source_document`, `page_number`) → Neo4j `:Document` nodes + `GraphDocument` entities/edges → full-text entity index + `Neo4jVector` vector & BM25 indexes → `IngestionResponse`.

## Actual Implementation Status

- **Implemented:** PDF/DOCX/TXT loaders, deterministic `chunk_id` deduplication, metadata persistence on `:Document` nodes, `LLMGraphTransformer`, `add_graph_documents(baseEntityLabel=True, include_source=True)`, entity full-text index creation, and `Neo4jVector.from_existing_graph(..., search_type="hybrid")`.
- **Verified offline:** Metadata extraction, deterministic chunk IDs, lazy `LLMGraphTransformer` import, and mocked ingestion call sequence (`test_neo4j_graph_retriever_ontology_and_ingestion_patterns`).
- **Not yet verified live:** Real embedding generation, `LLMGraphTransformer` API extraction, and live Neo4j index creation.

## Known Limitations

- Ingestion runs synchronously inside the `POST /ingest` request (no background job queue).
- `build_hybrid_vector_store()` requires `langchain-neo4j` (or `langchain-community`), `sentence-transformers`, and Neo4j 5.11+.
- `ALLOWED_NODES` and `ALLOWED_RELATIONSHIPS` are passed as flat lists rather than strict `(source, type, target)` triples.
