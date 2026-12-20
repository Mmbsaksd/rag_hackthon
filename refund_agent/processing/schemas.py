"""Pydantic schemas for extraction, query entities, decisions, guardrails, and evaluation."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

DecisionType = Literal["APPROVED", "REJECTED", "HUMAN_REVIEW_REQUIRED"]


class InputExtractionResult(BaseModel):
    """Structured refund fields extracted from customer text and/or image."""

    order_id: str | None = None
    product_name: str | None = None
    purchase_date: str | None = None
    delivery_date: str | None = None
    refund_amount: float | None = Field(default=None, ge=0.0)
    currency: str | None = None
    refund_reason: str | None = None
    complaint_text: str | None = None
    evidence_description: str | None = None


class QueryEntities(BaseModel):
    """Refund-related entities extracted from a customer query for Neo4j graph lookup."""

    entities: list[str] = Field(
        default_factory=list,
        description="Important entity names such as products, order IDs, policy topics, or defect terms",
    )


class PolicyReference(BaseModel):
    """Reference to an exact retrieved policy chunk and supporting quotation."""

    policy_id: str = Field(..., min_length=1)
    section: str = Field(..., min_length=1)
    chunk_id: str = Field(..., min_length=1)
    quote: str = Field(
        default="",
        description="Short verbatim quotation copied from the retrieved chunk supporting the decision",
    )


class RefundDecision(BaseModel):
    """Structured refund eligibility decision (never executes a refund)."""

    decision: DecisionType
    justification: str = Field(..., min_length=1)
    policy_references: list[PolicyReference] = Field(default_factory=list)
    satisfied_conditions: list[str] = Field(default_factory=list)
    violated_conditions: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    confidence: float = Field(..., ge=0.0, le=1.0)


class GuardrailResult(BaseModel):
    """Result returned by raw-input, pre-decision, or post-decision guardrail checks."""

    passed: bool
    stage: Literal["raw_input", "pre_decision", "post_decision"]
    reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class IngestionResponse(BaseModel):
    status: Literal["ok", "partial", "error"]
    documents_processed: int
    chunks_stored: int
    graph_documents_stored: int
    policy_ids: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class JudgeResult(BaseModel):
    """Offline LLM-as-a-Judge quality evaluation (1–5 scale)."""

    policy_adherence: int = Field(..., ge=1, le=5)
    evidence_grounding: int = Field(..., ge=1, le=5)
    reasoning_quality: int = Field(..., ge=1, le=5)
    overall_score: float = Field(..., ge=1.0, le=5.0)
    explanation: str = Field(..., min_length=1)
