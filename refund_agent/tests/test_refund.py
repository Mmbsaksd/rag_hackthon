"""Unit tests for the simplified Refund Eligibility Verification System.

External LLM, ChromaDB, and Neo4j calls are mocked so unit tests run offline.
"""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from PIL import Image

import app as api_module
from evaluation.evaluate import compute_metrics
from evaluation.llm_judge import aggregate_judge_scores
from ontology.graph import (
    ALLOWED_RELATIONSHIPS,
    ENTITY_TYPES,
    is_valid_entity_type,
    is_valid_relationship,
)
from orchestrator import workflow as wf
from processing.schemas import (
    InputExtractionResult,
    JudgeResult,
    PolicyReference,
    RefundDecision,
)
from rag.ingestion import build_policy_documents

POLICIES_DIR = Path(__file__).resolve().parent.parent / "data" / "refund_policies"


def _sample_chunks() -> list[dict]:
    return [
        {
            "policy_id": "POL-001",
            "policy_name": "Damaged Products Policy",
            "section": "Damaged Products",
            "page_number": None,
            "source_document": "damaged_products_policy.txt",
            "chunk_id": "CHUNK-001",
            "content": "Damaged products may request a full refund within 60 days with order ID and evidence.",
            "score": 0.12,
        },
        {
            "policy_id": "POL-003",
            "policy_name": "Non-Refundable Policy",
            "section": "Non-Refundable Items",
            "page_number": None,
            "source_document": "non_refundable_policy.txt",
            "chunk_id": "CHUNK-003",
            "content": "Digital gift cards are strictly non-refundable once issued.",
            "score": 0.18,
        },
    ]


def _sample_graph() -> dict:
    return {
        "policies": [{"policy_id": "POL-001", "conditions": [], "products": []}],
        "relationships": ["(POL-001)-[HAS_CONDITION]->(Evidence required)"],
    }


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), color="white").save(buf, format="PNG")
    return buf.getvalue()


def test_1_eligible_refund_approved():
    """Scenario 1: Eligible refund -> APPROVED."""
    extracted = InputExtractionResult(
        order_id="ORD-1004",
        product_name="Ceramic Desk Lamp",
        delivery_date="2026-12-14",
        refund_amount=45.0,
        currency="USD",
        refund_reason="Arrived cracked",
        complaint_text="Lamp arrived cracked in transit.",
        evidence_description="Clear photo of cracked base.",
    )
    decision = RefundDecision(
        decision="APPROVED",
        justification="Meets POL-001 damaged-product refund policy.",
        policy_references=[
            PolicyReference(
                policy_id="POL-001",
                section="Damaged Products",
                chunk_id="CHUNK-001",
                quote="Damaged products may request a full refund within 60 days",
            )
        ],
        satisfied_conditions=["Valid order ID", "Within 60 days", "Evidence provided"],
        violated_conditions=[],
        missing_information=[],
        confidence=0.93,
    )

    with (
        patch.object(wf, "extract_customer_input", return_value=extracted),
        patch.object(wf, "graphrag_retrieve", return_value=(_sample_chunks(), _sample_graph(), "ctx", [])),
        patch.object(wf, "evaluate_refund_decision", return_value=decision),
    ):
        client = TestClient(api_module.app)
        resp = client.post("/refund/decision", data={"query": "ORD-1004 lamp arrived cracked."})

    assert resp.status_code == 200
    assert resp.json()["decision"] == "APPROVED"


def test_2_ineligible_refund_rejected():
    """Scenario 2: Explicitly ineligible refund -> REJECTED."""
    extracted = InputExtractionResult(
        order_id="ORD-1002",
        product_name="Digital Gift Card",
        refund_reason="Changed mind",
        complaint_text="Refund my issued digital gift card.",
    )
    decision = RefundDecision(
        decision="REJECTED",
        justification="POL-003 excludes issued digital gift cards.",
        policy_references=[
            PolicyReference(
                policy_id="POL-003",
                section="Non-Refundable Items",
                chunk_id="CHUNK-003",
                quote="Digital gift cards are strictly non-refundable",
            )
        ],
        satisfied_conditions=[],
        violated_conditions=["Digital gift cards are non-refundable"],
        missing_information=[],
        confidence=0.96,
    )

    with (
        patch.object(wf, "extract_customer_input", return_value=extracted),
        patch.object(wf, "graphrag_retrieve", return_value=(_sample_chunks(), _sample_graph(), "ctx", [])),
        patch.object(wf, "evaluate_refund_decision", return_value=decision),
    ):
        client = TestClient(api_module.app)
        resp = client.post("/refund/decision", data={"query": "Refund digital gift card ORD-1002."})

    assert resp.status_code == 200
    assert resp.json()["decision"] == "REJECTED"


def test_3_missing_information_human_review():
    """Scenario 3: Missing information -> HUMAN_REVIEW_REQUIRED."""
    extracted = InputExtractionResult(
        product_name="Blender",
        refund_reason="Stopped working",
        complaint_text="My blender broke; I lost my order ID.",
    )
    mistaken = RefundDecision(
        decision="REJECTED",
        justification="Missing order ID under POL-001.",
        policy_references=[
            PolicyReference(policy_id="POL-001", section="Damaged Products", chunk_id="CHUNK-001")
        ],
        satisfied_conditions=[],
        violated_conditions=["No order ID"],
        missing_information=["order_id", "delivery_date"],
        confidence=0.5,
    )

    with (
        patch.object(wf, "extract_customer_input", return_value=extracted),
        patch.object(wf, "graphrag_retrieve", return_value=(_sample_chunks(), _sample_graph(), "ctx", [])),
        patch.object(wf, "evaluate_refund_decision", return_value=mistaken),
    ):
        client = TestClient(api_module.app)
        resp = client.post("/refund/decision", data={"query": extracted.complaint_text})

    assert resp.status_code == 200
    assert resp.json()["decision"] == "HUMAN_REVIEW_REQUIRED"


def test_4_no_relevant_policy_human_review():
    """Scenario 4: No relevant policy -> HUMAN_REVIEW_REQUIRED (LLM skipped)."""
    extracted = InputExtractionResult(order_id="ORD-5000", complaint_text="Need refund.")
    with (
        patch.object(wf, "extract_customer_input", return_value=extracted),
        patch.object(
            wf, "graphrag_retrieve", return_value=([], {"policies": [], "relationships": []}, "", [])
        ),
        patch.object(wf, "evaluate_refund_decision") as mock_llm,
    ):
        state = wf.refund_workflow.invoke({"raw_query": "Need refund for ORD-5000."})
        mock_llm.assert_not_called()

    assert state["final_output"]["decision"] == "HUMAN_REVIEW_REQUIRED"


def test_5_conflicting_policies_human_review():
    """Scenario 5: Conflicting policies for same product -> HUMAN_REVIEW_REQUIRED (LLM skipped)."""
    extracted = InputExtractionResult(
        order_id="ORD-6000",
        product_name="Smart Watch",
        refund_reason="Changed mind",
        complaint_text="I want to return my Smart Watch.",
    )
    conflicting_chunks = [
        {
            "policy_id": "POL-A",
            "section": "Standard",
            "chunk_id": "CHUNK-A",
            "content": "Smart Watch is refundable within 30 days.",
        },
        {
            "policy_id": "POL-B",
            "section": "Exclusion",
            "chunk_id": "CHUNK-B",
            "content": "Smart Watch is strictly non-refundable once opened.",
        },
    ]
    with (
        patch.object(wf, "extract_customer_input", return_value=extracted),
        patch.object(
            wf, "graphrag_retrieve", return_value=(conflicting_chunks, {"policies": [], "relationships": []}, "ctx", [])
        ),
        patch.object(wf, "evaluate_refund_decision") as mock_llm,
    ):
        state = wf.refund_workflow.invoke({"raw_query": "Return my Smart Watch."})
        mock_llm.assert_not_called()

    assert state["final_output"]["decision"] == "HUMAN_REVIEW_REQUIRED"
    assert "conflicting" in state["final_output"]["justification"].lower()


def test_6_unsupported_llm_decision_overridden():
    """Scenario 6: Unsupported policy/quote/ID -> Post-guardrail override."""
    extracted = InputExtractionResult(
        order_id="ORD-1004",
        product_name="Ceramic Desk Lamp",
        complaint_text="Lamp broken.",
    )
    bad_decision = RefundDecision(
        decision="APPROVED",
        justification="Approved under POL-001.",
        policy_references=[
            PolicyReference(
                policy_id="POL-001",
                section="Damaged Products",
                chunk_id="CHUNK-001",
                quote="This fabricated quotation does not exist in the chunk",
            )
        ],
        satisfied_conditions=["Fabricated condition"],
        violated_conditions=[],
        missing_information=[],
        confidence=0.95,
    )
    with (
        patch.object(wf, "extract_customer_input", return_value=extracted),
        patch.object(wf, "graphrag_retrieve", return_value=(_sample_chunks(), _sample_graph(), "ctx", [])),
        patch.object(wf, "evaluate_refund_decision", return_value=bad_decision),
    ):
        state = wf.refund_workflow.invoke({"raw_query": "Lamp broken."})

    assert state["final_output"]["decision"] == "HUMAN_REVIEW_REQUIRED"
    assert state["post_guardrail_result"].passed is False


def test_7_invalid_image_evidence_human_review():
    """Scenario 7: Invalid/corrupted image or unreadable extraction -> HUMAN_REVIEW_REQUIRED."""
    # Case 7a: Corrupted image bytes rejected by raw input guardrail (no LLM call)
    with patch.object(wf, "extract_customer_input") as mock_extract:
        state = wf.refund_workflow.invoke(
            {"image_bytes": b"not-an-image", "image_filename": "bad.jpg"}
        )
        mock_extract.assert_not_called()
    assert state["final_output"]["decision"] == "HUMAN_REVIEW_REQUIRED"

    # Case 7b: Valid image format, but vision extraction reports unreadable evidence
    unreadable = InputExtractionResult(
        evidence_description="Image extraction failed or evidence unreadable: blurry photo"
    )
    with (
        patch.object(wf, "extract_customer_input", return_value=unreadable),
        patch.object(wf, "graphrag_retrieve", return_value=(_sample_chunks(), _sample_graph(), "ctx", [])),
        patch.object(wf, "evaluate_refund_decision") as mock_llm,
    ):
        client = TestClient(api_module.app)
        resp = client.post(
            "/refund/decision",
            files={"image": ("blurry.png", _png_bytes(), "image/png")},
        )
        mock_llm.assert_not_called()
    assert resp.status_code == 200
    assert resp.json()["decision"] == "HUMAN_REVIEW_REQUIRED"


def test_ontology_ingestion_metrics_judge_and_health():
    # Simplified 5-entity, 5-relationship ontology
    assert set(ENTITY_TYPES) == {"RefundRequest", "RefundPolicy", "PolicyCondition", "Product", "Evidence"}
    assert len(ALLOWED_RELATIONSHIPS) == 5
    assert is_valid_entity_type("PolicyCondition")
    assert is_valid_relationship("PolicyCondition", "APPLIES_TO", "Product")

    # Ingestion metadata
    docs = build_policy_documents(POLICIES_DIR / "damaged_products_policy.txt")
    assert docs[0].metadata["policy_id"] == "POL-001"
    assert docs[0].metadata["chunk_id"].startswith("CHUNK-")

    # Evaluation metrics: retrieval skipped when ground truth missing
    metrics = compute_metrics(
        [
            {
                "expected_decision": "APPROVED",
                "expected_policy_ids": ["POL-001"],
                "vector_results": _sample_chunks(),
                "guardrail_overridden": False,
                "final_output": {
                    "decision": "APPROVED",
                    "justification": "Valid.",
                    "policy_references": [
                        {"policy_id": "POL-001", "section": "Damaged Products", "chunk_id": "CHUNK-001", "quote": ""}
                    ],
                    "satisfied_conditions": ["Ok"],
                    "violated_conditions": [],
                    "missing_information": [],
                    "confidence": 0.9,
                },
            },
            {
                "expected_decision": "HUMAN_REVIEW_REQUIRED",
                "expected_policy_ids": [],
                "vector_results": [],
                "guardrail_overridden": True,
                "final_output": {
                    "decision": "HUMAN_REVIEW_REQUIRED",
                    "justification": "Review.",
                    "policy_references": [],
                    "satisfied_conditions": [],
                    "violated_conditions": [],
                    "missing_information": [],
                    "confidence": 0.0,
                },
            },
        ]
    )
    assert metrics["accuracy"] == 1.0
    assert metrics["retrieval_evaluated_cases"] == 1
    assert metrics["retrieval_recall_at_5"] == 1.0
    assert metrics["mrr"] == 1.0
    assert metrics["guardrail_override_rate"] == 0.5
    assert metrics["human_review_rate"] == 0.5

    avg = aggregate_judge_scores(
        [
            JudgeResult(
                policy_adherence=5,
                evidence_grounding=4,
                reasoning_consistency=5,
                justification_quality=4,
                overall_score=4.5,
                judge_explanation="Good.",
            )
        ]
    )
    assert avg["avg_overall_score"] == 4.5

    mock_store = MagicMock()
    mock_store._collection.count.return_value = 4
    with (
        patch.object(api_module, "get_vector_store", return_value=mock_store),
        patch.object(api_module, "check_neo4j_connection", return_value=False),
    ):
        client = TestClient(api_module.app)
        assert client.get("/health").json()["chromadb"]["policy_chunks"] == 4
        assert client.post("/refund/decision", data={}).status_code == 400
