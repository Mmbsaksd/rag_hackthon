"""Single LangGraph workflow orchestrating the refund eligibility verification pipeline."""

from __future__ import annotations

import logging
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from decision.generator import evaluate_refund_decision
from decision.guardrails import (
    validate_post_decision,
    validate_pre_decision,
    validate_raw_input,
)
from processing.input_extraction import extract_customer_input
from processing.schemas import GuardrailResult, InputExtractionResult, RefundDecision
from rag.retrieval import retrieve_context as graphrag_retrieve

logger = logging.getLogger(__name__)


class RefundState(TypedDict, total=False):
    raw_query: str | None
    image_bytes: bytes | None
    image_filename: str | None
    extracted: InputExtractionResult | None
    vector_results: list[dict[str, Any]]
    graph_results: dict[str, Any]
    combined_context: str
    guardrail_result: GuardrailResult | None
    decision: RefundDecision | dict[str, Any] | None
    post_guardrail_result: GuardrailResult | None
    final_output: dict[str, Any]
    errors: list[str]


def extract_input(state: RefundState) -> dict:
    """Node 1: Validate raw input first, then extract structured refund details."""
    raw_res = validate_raw_input(
        query=state.get("raw_query"),
        image_bytes=state.get("image_bytes"),
        image_filename=state.get("image_filename"),
    )
    errors = list(state.get("errors") or [])
    if not raw_res.passed:
        errors.extend(raw_res.reasons)
        return {"guardrail_result": raw_res, "extracted": None, "errors": errors}

    try:
        extracted = extract_customer_input(
            query=state.get("raw_query"),
            image_bytes=state.get("image_bytes"),
        )
        return {"guardrail_result": raw_res, "extracted": extracted, "errors": errors}
    except Exception as exc:
        logger.exception("Input extraction failed: %s", exc)
        errors.append(f"Input extraction error: {exc}")
        return {
            "guardrail_result": raw_res,
            "extracted": InputExtractionResult(complaint_text=(state.get("raw_query") or "").strip() or None),
            "errors": errors,
        }


def retrieve_context(state: RefundState) -> dict:
    """Node 2: Retrieve policy chunks and ontology facts from Neo4j via EnsembleRetriever."""
    prev_guard = state.get("guardrail_result")
    if prev_guard and not prev_guard.passed:
        return {"vector_results": [], "graph_results": {"policies": [], "relationships": []}, "combined_context": ""}

    extracted = state.get("extracted") or InputExtractionResult()
    query_parts = [
        (state.get("raw_query") or "").strip(),
        extracted.product_name or "",
        extracted.refund_reason or "",
        extracted.evidence_description or "",
    ]
    search_query = " ".join(p for p in query_parts if p).strip()
    if not search_query:
        return {"vector_results": [], "graph_results": {"policies": [], "relationships": []}, "combined_context": ""}

    vec, graph, ctx, ret_errors = graphrag_retrieve(search_query, extracted)
    errors = list(state.get("errors") or []) + ret_errors
    return {
        "vector_results": vec,
        "graph_results": graph,
        "combined_context": ctx,
        "errors": errors,
    }


def pre_guardrail(state: RefundState) -> dict:
    """Node 3: Validate extracted info, policy availability, evidence, and conflicts."""
    prev_guard = state.get("guardrail_result")
    if prev_guard and prev_guard.stage == "raw_input" and not prev_guard.passed:
        return {"guardrail_result": prev_guard}

    prior_warnings = list(prev_guard.warnings) if prev_guard else []
    res = validate_pre_decision(
        extracted=state.get("extracted"),
        vector_results=state.get("vector_results") or [],
        graph_results=state.get("graph_results"),
        prior_warnings=prior_warnings,
    )
    errors = list(state.get("errors") or [])
    if not res.passed:
        errors.extend(res.reasons)
    return {"guardrail_result": res, "errors": errors}


def _route_after_pre_guardrail(
    state: RefundState,
) -> Literal["evaluate_refund", "final_response"]:
    res = state.get("guardrail_result")
    if res and res.passed:
        return "evaluate_refund"
    logger.info("Pre-guardrail blocked decision LLM; routing directly to HUMAN_REVIEW_REQUIRED.")
    return "final_response"


def evaluate_refund(state: RefundState) -> dict:
    """Node 4: Call decision LLM once with combined GraphRAG context."""
    errors = list(state.get("errors") or [])
    extracted = state.get("extracted") or InputExtractionResult()
    raw_input = state.get("raw_query") or extracted.complaint_text or ""
    context = state.get("combined_context") or ""

    try:
        decision = evaluate_refund_decision(extracted, raw_input, context)
        return {"decision": decision, "errors": errors}
    except Exception as exc:
        logger.exception("Decision LLM call failed: %s", exc)
        errors.append(f"Decision LLM error: {exc}")
        return {"decision": None, "errors": errors}


def post_guardrail(state: RefundState) -> dict:
    """Node 5: Validate schema, policy/chunk IDs, supporting quotes, and evidence."""
    pre_res = state.get("guardrail_result")
    warnings = list(pre_res.warnings) if pre_res else []

    validated, post_res = validate_post_decision(
        llm_decision=state.get("decision"),
        extracted=state.get("extracted"),
        vector_results=state.get("vector_results") or [],
        graph_results=state.get("graph_results"),
        prior_warnings=warnings,
    )
    errors = list(state.get("errors") or [])
    if not post_res.passed:
        errors.extend(post_res.reasons)
    return {"decision": validated, "post_guardrail_result": post_res, "errors": errors}


def final_response(state: RefundState) -> dict:
    """Node 6: Emit final structured RefundDecision dict for API or evaluation."""
    dec = state.get("decision")
    if isinstance(dec, RefundDecision):
        return {"final_output": dec.model_dump()}

    guard = state.get("guardrail_result")
    reasons = (guard.reasons if guard and guard.reasons else state.get("errors")) or [
        "Insufficient reliable evidence."
    ]
    safe = RefundDecision(
        decision="HUMAN_REVIEW_REQUIRED",
        justification="Escalated for human review: " + " ".join(reasons),
        policy_references=[],
        satisfied_conditions=[],
        violated_conditions=[],
        missing_information=[],
        confidence=0.0,
    )
    return {"decision": safe, "final_output": safe.model_dump()}


def build_workflow():
    """Compile the single 6-node LangGraph StateGraph."""
    g = StateGraph(RefundState)
    g.add_node("extract_input", extract_input)
    g.add_node("retrieve_context", retrieve_context)
    g.add_node("pre_guardrail", pre_guardrail)
    g.add_node("evaluate_refund", evaluate_refund)
    g.add_node("post_guardrail", post_guardrail)
    g.add_node("final_response", final_response)

    g.add_edge(START, "extract_input")
    g.add_edge("extract_input", "retrieve_context")
    g.add_edge("retrieve_context", "pre_guardrail")
    g.add_conditional_edges(
        "pre_guardrail",
        _route_after_pre_guardrail,
        {
            "evaluate_refund": "evaluate_refund",
            "final_response": "final_response",
        },
    )
    g.add_edge("evaluate_refund", "post_guardrail")
    g.add_edge("post_guardrail", "final_response")
    g.add_edge("final_response", END)
    return g.compile()


refund_workflow = build_workflow()
