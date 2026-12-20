"""Application settings and configurable LLM factories (single Neo4j GraphRAG backend)."""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent

DEFAULT_MODELS: dict[str, str] = {
    "google": "gemini-2.5-flash",
    "groq": "llama-3.3-70b-versatile",
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Primary LLM ("google" default, "groq" optional)
    llm_provider: Literal["google", "gemini", "groq"] = "google"
    llm_model: str = ""
    google_api_key: str = ""
    groq_api_key: str = ""

    # Offline evaluation / judge LLM (never used in live decisions)
    judge_provider: Literal["google", "gemini", "groq"] = "google"
    judge_model: str = ""

    # Embedding model (HuggingFace Sentence Transformers)
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Single Neo4j 5.11+ database (vector index + full-text index + knowledge graph)
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_username: str = "neo4j"
    neo4j_password: str = ""
    neo4j_database: str = "neo4j"
    neo4j_doc_label: str = "Document"
    neo4j_vector_index: str = "refund_policy_vector_index"
    neo4j_keyword_index: str = "refund_policy_keyword_index"
    neo4j_entity_index: str = "refund_entity_fulltext_index"

    # Retrieval weights (EnsembleRetriever Reciprocal Rank Fusion)
    graph_weight: float = 0.6
    vector_weight: float = 0.4
    graph_hops: int = 2
    top_k: int = 5

    # Chunking, paths & input limits
    policies_directory: str = str(BASE_DIR / "data" / "refund_policies")
    chunk_size: int = 800
    chunk_overlap: int = 120
    max_query_length: int = 4000
    max_image_size_mb: int = 5
    log_level: str = "INFO"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def configure_logging() -> None:
    logging.basicConfig(
        level=getattr(logging, get_settings().log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def get_llm(provider: str | None = None, model: str | None = None):
    """Return a configured LangChain chat model (Google Gemini or Groq)."""
    settings = get_settings()
    selected = (provider or settings.llm_provider).strip().lower()
    if selected == "gemini":
        selected = "google"

    if selected == "google":
        if not settings.google_api_key:
            raise ValueError("GOOGLE_API_KEY is not set.")
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=(model or settings.llm_model or DEFAULT_MODELS["google"]).strip(),
            google_api_key=settings.google_api_key,
            temperature=0,
        )

    if selected == "groq":
        if not settings.groq_api_key:
            raise ValueError("GROQ_API_KEY is not set.")
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=(model or settings.llm_model or DEFAULT_MODELS["groq"]).strip(),
            api_key=settings.groq_api_key,
            temperature=0,
        )

    raise ValueError(f"Unsupported LLM provider: {selected!r}. Use 'google' or 'groq'.")


def get_judge_llm():
    """Return the independent LLM used strictly for offline evaluation."""
    settings = get_settings()
    return get_llm(provider=settings.judge_provider, model=settings.judge_model or None)
