"""Offline LLM-as-a-Judge evaluator (never used in live refund decisions)."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from config import get_judge_llm
from processing.schemas import JudgeResult

_JUDGE_PROMPT = """You are an offline evaluator auditing a refund eligibility decision.
Score each criterion from 1 (poor) to 5 (excellent):
1. policy_adherence
2. evidence_grounding
3. reasoning_consistency
4. justification_quality
Provide a short `judge_explanation` and the mean as `overall_score`.
"""


def judge_decision(
    customer_request: str,
    expected_decision: str,
    expected_policy_ids: list[str],
    retrieved_context: str,
    generated_output: dict[str, Any],
    llm=None,
) -> JudgeResult:
    """Score one decision across the four quality criteria (1–5)."""
    model = llm or get_judge_llm()
    structured = model.with_structured_output(JudgeResult)
    prompt = (
        f"Customer Request: {customer_request}\n"
        f"Expected Decision: {expected_decision} | Expected Policies: {expected_policy_ids}\n\n"
        f"Retrieved Context:\n{retrieved_context}\n\n"
        f"Generated Output:\n{generated_output}\n"
    )
    res = structured.invoke([SystemMessage(content=_JUDGE_PROMPT), HumanMessage(content=prompt)])
    if not isinstance(res, JudgeResult):
        raise ValueError("Judge LLM returned invalid JudgeResult.")
    mean = (
        res.policy_adherence
        + res.evidence_grounding
        + res.reasoning_consistency
        + res.justification_quality
    ) / 4.0
    return res.model_copy(update={"overall_score": round(mean, 2)})


def aggregate_judge_scores(results: list[JudgeResult]) -> dict[str, float]:
    """Return average scores across evaluated test cases."""
    n = len(results)
    if not n:
        return {
            "evaluated_cases": 0,
            "avg_policy_adherence": 0.0,
            "avg_evidence_grounding": 0.0,
            "avg_reasoning_consistency": 0.0,
            "avg_justification_quality": 0.0,
            "avg_overall_score": 0.0,
        }
    return {
        "evaluated_cases": n,
        "avg_policy_adherence": round(sum(r.policy_adherence for r in results) / n, 4),
        "avg_evidence_grounding": round(sum(r.evidence_grounding for r in results) / n, 4),
        "avg_reasoning_consistency": round(sum(r.reasoning_consistency for r in results) / n, 4),
        "avg_justification_quality": round(sum(r.justification_quality for r in results) / n, 4),
        "avg_overall_score": round(sum(r.overall_score for r in results) / n, 4),
    }
