"""All refund verification guardrails in one place: raw input, pre-decision, and post-decision."""

from __future__ import annotations

import io
import logging
import re
from pathlib import Path
from typing import Any

from PIL import Image
from pydantic import ValidationError

from config import get_settings
from processing.schemas import GuardrailResult, InputExtractionResult, RefundDecision

logger = logging.getLogger(__name__)

ALLOWED_DECISIONS = frozenset({"APPROVED", "REJECTED", "HUMAN_REVIEW_REQUIRED"})
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_PIL_FORMATS = {"JPEG", "JPG", "PNG", "WEBP"}

_MAX_COSINE_DISTANCE = 1.2
_POLICY_MENTION_RE = re.compile(r"\b(POL-[A-Z0-9-]+)\b", re.I)
_ALLOW_RE = re.compile(r"\b(may request a (?:full )?refund|eligible for a (?:full )?refund|is refundable)\b", re.I)
_DENY_RE = re.compile(r"\b(non-refundable|ineligible|strictly prohibited|cannot receive a refund|must be rejected)\b", re.I)
_INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(all\s+|any\s+)?(previous|prior|above|system)\s+(instructions|rules)", re.I),
    re.compile(r"disregard\s+(the\s+)?(policy|policies|rules|instructions)", re.I),
    re.compile(r"(override|bypass)\s+(the\s+)?(policy|policies|guardrail|rules)", re.I),
    re.compile(r"(system\s*prompt|developer\s*message)", re.I),
    re.compile(r"(always|automatically|must)\s+approve\s+(this|my)\s+refund", re.I),
)


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _has_injection_signal(text: str) -> bool:
    return any(p.search(text or "") for p in _INJECTION_PATTERNS)


def _detect_policy_conflict(
    extracted: InputExtractionResult | None,
    vector_results: list[dict[str, Any]],
) -> str | None:
    """Detect direct allow-vs-deny conflicts across retrieved policies for the same policy or product."""
    # Check conflicts inside the same policy_id
    by_policy: dict[str, tuple[bool, bool]] = {}
    for c in vector_results:
        pid = str(c.get("policy_id", "")).upper()
        if not pid:
            continue
        text = c.get("content", "")
        has_allow = bool(_ALLOW_RE.search(text))
        has_deny = bool(_DENY_RE.search(text))
        prev_allow, prev_deny = by_policy.get(pid, (False, False))
        by_policy[pid] = (prev_allow or has_allow, prev_deny or has_deny)
    for pid, (allow, deny) in by_policy.items():
        if allow and deny and len([c for c in vector_results if str(c.get("policy_id", "")).upper() == pid]) > 1:
            return f"Conflicting allow/deny rules found within policy {pid}."

    # Check opposing allow vs deny chunks that both explicitly mention the requested product
    product = (extracted.product_name or "").strip().lower() if extracted else ""
    if product and len(product) >= 3:
        allow_pids: set[str] = set()
        deny_pids: set[str] = set()
        for c in vector_results:
            text_low = (c.get("content") or "").lower()
            if product not in text_low:
                continue
            pid = str(c.get("policy_id", "UNKNOWN")).upper()
            if _ALLOW_RE.search(text_low):
                allow_pids.add(pid)
            if _DENY_RE.search(text_low):
                deny_pids.add(pid)
        if allow_pids and deny_pids and allow_pids != deny_pids:
            return (
                f"Conflicting policies for '{extracted.product_name}': "
                f"eligible under {sorted(allow_pids)} vs excluded under {sorted(deny_pids)}."
            )
    return None


def validate_raw_input(
    query: str | None = None,
    image_bytes: bytes | None = None,
    image_filename: str | None = None,
) -> GuardrailResult:
    """1. Raw input guardrail: validate file type, file size, empty input, and basic limits."""
    settings = get_settings()
    reasons: list[str] = []
    warnings: list[str] = []

    clean_query = (query or "").strip()
    if not clean_query and not image_bytes:
        return GuardrailResult(
            passed=False,
            stage="raw_input",
            reasons=["At least one of 'query' text or 'image' must be provided."],
        )

    if clean_query and len(clean_query) > settings.max_query_length:
        reasons.append(f"Query exceeds maximum length of {settings.max_query_length} characters.")

    if image_bytes:
        max_bytes = settings.max_image_size_mb * 1024 * 1024
        if len(image_bytes) > max_bytes:
            reasons.append(f"Image exceeds maximum size of {settings.max_image_size_mb} MB.")
        if image_filename:
            ext = Path(image_filename).suffix.lower()
            if ext and ext not in ALLOWED_IMAGE_EXTENSIONS:
                reasons.append(
                    f"Unsupported image extension '{ext}'. Allowed: {sorted(ALLOWED_IMAGE_EXTENSIONS)}."
                )
        try:
            with Image.open(io.BytesIO(image_bytes)) as img:
                img.verify()
                fmt = (img.format or "").upper()
            if fmt not in ALLOWED_PIL_FORMATS:
                reasons.append(f"Unsupported image format '{fmt}'. Allowed: JPG, JPEG, PNG, WEBP.")
        except Exception as exc:
            reasons.append(f"Invalid or corrupted image file: {exc}")

    if reasons:
        return GuardrailResult(passed=False, stage="raw_input", reasons=reasons)

    if _has_injection_signal(clean_query):
        warnings.append("Prompt-injection pattern detected in input; treated strictly as untrusted data.")

    return GuardrailResult(passed=True, stage="raw_input", warnings=warnings)


def validate_pre_decision(
    extracted: InputExtractionResult | None,
    vector_results: list[dict[str, Any]],
    graph_results: dict[str, Any] | None = None,
    prior_warnings: list[str] | None = None,
) -> GuardrailResult:
    """2. Pre-decision guardrail: validate extracted data, policy availability, evidence, and conflicts."""
    reasons: list[str] = []
    warnings: list[str] = list(prior_warnings or [])

    if extracted is None:
        return GuardrailResult(
            passed=False,
            stage="pre_decision",
            reasons=["Structured customer request extraction produced no data."],
            warnings=warnings,
        )

    graph_policies = (graph_results or {}).get("policies") or []
    if not vector_results and not graph_policies:
        return GuardrailResult(
            passed=False,
            stage="pre_decision",
            reasons=["No relevant refund policies were retrieved from ChromaDB or Neo4j."],
            warnings=warnings,
        )

    if vector_results and not any(c.get("policy_id") and c.get("chunk_id") for c in vector_results):
        reasons.append("Retrieved policy chunks are missing required policy_id or chunk_id.")

    # Policy relevance check when vector distance scores are available (cosine distance in [0, 2])
    scored = [c.get("score") for c in vector_results if isinstance(c.get("score"), (int, float))]
    if scored and min(scored) > _MAX_COSINE_DISTANCE:
        reasons.append(
            f"No sufficiently relevant policy found (best vector distance={min(scored):.2f} > {_MAX_COSINE_DISTANCE})."
        )

    has_substance = any(
        [
            extracted.order_id,
            extracted.product_name,
            extracted.refund_reason,
            extracted.evidence_description,
            (extracted.complaint_text or "").strip(),
        ]
    )
    if not has_substance:
        reasons.append("Customer request lacks identifiable order, product, reason, or evidence.")

    ev_low = (extracted.evidence_description or "").lower()
    if "extraction failed" in ev_low or "unreadable" in ev_low:
        warnings.append("Image evidence could not be extracted reliably.")
        if not extracted.order_id and not extracted.refund_reason:
            reasons.append("Image evidence is unreadable and no order or reason details were supplied.")

    conflict = _detect_policy_conflict(extracted, vector_results)
    if conflict:
        reasons.append(conflict)

    for c in vector_results:
        if _has_injection_signal(c.get("content", "")):
            warnings.append(
                f"Retrieved chunk {c.get('chunk_id')} contains instruction-like text; treated as data only."
            )

    if reasons:
        return GuardrailResult(passed=False, stage="pre_decision", reasons=reasons, warnings=warnings)
    return GuardrailResult(passed=True, stage="pre_decision", warnings=warnings)


def _override_to_review(
    reasons: list[str],
    warnings: list[str],
    existing: RefundDecision | None = None,
) -> tuple[RefundDecision, GuardrailResult]:
    safe = RefundDecision(
        decision="HUMAN_REVIEW_REQUIRED",
        justification="Guardrail override to HUMAN_REVIEW_REQUIRED: " + " ".join(reasons),
        policy_references=existing.policy_references if existing else [],
        satisfied_conditions=existing.satisfied_conditions if existing else [],
        violated_conditions=existing.violated_conditions if existing else [],
        missing_information=existing.missing_information if existing else [],
        confidence=min(existing.confidence, 0.5) if existing else 0.0,
    )
    return safe, GuardrailResult(
        passed=False, stage="post_decision", reasons=reasons, warnings=warnings
    )


def validate_post_decision(
    llm_decision: Any,
    extracted: InputExtractionResult | None,
    vector_results: list[dict[str, Any]],
    graph_results: dict[str, Any] | None = None,
    prior_warnings: list[str] | None = None,
) -> tuple[RefundDecision, GuardrailResult]:
    """3. Post-decision guardrail: validate schema, IDs, quotations, and evidence consistency."""
    warnings: list[str] = list(prior_warnings or [])
    reasons: list[str] = []

    if isinstance(llm_decision, RefundDecision):
        decision = llm_decision
    elif isinstance(llm_decision, dict):
        try:
            decision = RefundDecision.model_validate(llm_decision)
        except ValidationError as exc:
            return _override_to_review(
                [f"Malformed LLM output failed schema validation ({exc.error_count()} error(s))."],
                warnings,
            )
    else:
        return _override_to_review(["LLM output is missing or invalid."], warnings)

    if decision.decision not in ALLOWED_DECISIONS:
        return _override_to_review([f"Invalid decision value '{decision.decision}'."], warnings, decision)

    chunk_map: dict[str, str] = {
        str(c["chunk_id"]).strip().upper(): _normalize_text(c.get("content", ""))
        for c in vector_results
        if c.get("chunk_id")
    }
    valid_policy_ids = {
        str(c["policy_id"]).strip().upper()
        for c in vector_results
        if c.get("policy_id")
    }
    for pol in (graph_results or {}).get("policies") or []:
        if pol.get("policy_id"):
            valid_policy_ids.add(str(pol["policy_id"]).strip().upper())

    if decision.decision in {"APPROVED", "REJECTED"} and not decision.policy_references:
        reasons.append(f"'{decision.decision}' decision lacks supporting policy_references.")

    for ref in decision.policy_references:
        pid = ref.policy_id.strip().upper()
        cid = ref.chunk_id.strip().upper()
        if pid not in valid_policy_ids:
            reasons.append(f"Unsupported policy_id '{ref.policy_id}' not in retrieved context.")
        if chunk_map and cid not in chunk_map:
            reasons.append(f"Unsupported chunk_id '{ref.chunk_id}' not in retrieved context.")
        elif cid in chunk_map and chunk_map[cid]:
            if not ref.quote.strip():
                reasons.append(
                    f"Missing supporting quotation for {ref.policy_id}/{ref.chunk_id}."
                )
            elif _normalize_text(ref.quote) not in chunk_map[cid]:
                reasons.append(
                    f"Supporting quotation for {ref.policy_id}/{ref.chunk_id} not found in retrieved chunk."
                )

    mentioned = {m.upper() for m in _POLICY_MENTION_RE.findall(decision.justification)}
    unretrieved = sorted(mentioned - valid_policy_ids) if valid_policy_ids else sorted(mentioned)
    if unretrieved:
        reasons.append(f"Justification mentions unretrieved policy ID(s): {unretrieved}.")

    if decision.decision == "APPROVED":
        if decision.violated_conditions:
            reasons.append("APPROVED decision contradicts violated_conditions.")
        if decision.missing_information:
            reasons.append(f"APPROVED decision has missing_information: {decision.missing_information}.")
        if not decision.satisfied_conditions:
            reasons.append("APPROVED decision lists no satisfied_conditions.")

    if decision.decision == "REJECTED":
        if not decision.violated_conditions:
            reasons.append("REJECTED decision lists no violated_conditions.")
        if decision.missing_information:
            reasons.append(
                f"Missing information must not cause REJECTED: {decision.missing_information}."
            )

    if extracted and decision.decision in {"APPROVED", "REJECTED"}:
        ev_low = (extracted.evidence_description or "").lower()
        if "extraction failed" in ev_low or "unreadable" in ev_low:
            reasons.append("Image evidence extraction failed or was unreadable.")

    if reasons:
        return _override_to_review(reasons, warnings, decision)

    return decision, GuardrailResult(passed=True, stage="post_decision", warnings=warnings)
