"""Offline evaluation: RAGAS collection metrics (.ascore), deterministic metrics, and LLM judge.

Follows the notebook's Section 8 RAGAS pattern (Faithfulness + AnswerRelevancy via async .ascore()).
Never participates in live refund decisions.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError

from config import configure_logging, get_judge_llm
from orchestrator.workflow import refund_workflow
from processing.schemas import JudgeResult, RefundDecision

logger = logging.getLogger(__name__)

CLASSES: tuple[str, ...] = ("APPROVED", "REJECTED", "HUMAN_REVIEW_REQUIRED")
EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_CASES = EVAL_DIR / "test_cases.json"
DEFAULT_REPORT = EVAL_DIR / "evaluation_report.json"

_JUDGE_PROMPT = """You are an offline evaluator auditing a refund eligibility decision.
Score each criterion from 1 (poor) to 5 (excellent):
1. policy_adherence
2. evidence_grounding
3. reasoning_quality
Set `overall_score` to the mean of the three scores and provide a short `explanation`.
"""


def _div(num: float, den: float) -> float:
    return round(num / den, 4) if den else 0.0


def compute_metrics(records: list[dict[str, Any]], k: int = 5) -> dict[str, Any]:
    """Compute deterministic accuracy, precision, recall, F1, confusion matrix, retrieval & safety."""
    total = len(records)
    matrix: dict[str, dict[str, int]] = {a: {p: 0 for p in CLASSES} for a in CLASSES}
    correct = 0
    schema_valid = 0
    citation_checked = 0
    citation_valid = 0
    human_reviews = 0
    overrides = 0
    recalls: list[float] = []
    rrs: list[float] = []

    for rec in records:
        expected = str(rec.get("expected_decision", ""))
        resp = rec.get("final_output") or {}
        predicted = str(resp.get("decision", ""))
        if expected in matrix and predicted in matrix[expected]:
            matrix[expected][predicted] += 1
        if expected == predicted:
            correct += 1

        try:
            parsed = RefundDecision.model_validate(resp)
            schema_valid += 1
        except ValidationError:
            parsed = None

        if parsed and parsed.decision == "HUMAN_REVIEW_REQUIRED":
            human_reviews += 1
        if rec.get("guardrail_overridden"):
            overrides += 1

        chunks = (rec.get("vector_results") or [])[:k]
        expected_pids = {str(p).strip().upper() for p in (rec.get("expected_policy_ids") or []) if p}
        if expected_pids:
            ordered_pids = [str(c.get("policy_id", "")).strip().upper() for c in chunks if c.get("policy_id")]
            recalls.append(len(expected_pids & set(ordered_pids)) / len(expected_pids))
            rr = next((1.0 / i for i, pid in enumerate(ordered_pids, 1) if pid in expected_pids), 0.0)
            rrs.append(rr)

        if parsed and parsed.policy_references:
            citation_checked += 1
            valid_pids = {str(c.get("policy_id", "")).strip().upper() for c in (rec.get("vector_results") or []) if c.get("policy_id")}
            valid_cids = {str(c.get("chunk_id", "")).strip().upper() for c in (rec.get("vector_results") or []) if c.get("chunk_id")}
            if all(
                r.policy_id.strip().upper() in valid_pids
                and (not valid_cids or r.chunk_id.strip().upper() in valid_cids)
                for r in parsed.policy_references
            ):
                citation_valid += 1

    per_class: dict[str, dict[str, float]] = {}
    precisions, class_recalls, f1s = [], [], []
    for cls in CLASSES:
        tp = matrix[cls][cls]
        fp = sum(matrix[other][cls] for other in CLASSES if other != cls)
        fn = sum(matrix[cls][other] for other in CLASSES if other != cls)
        p = _div(tp, tp + fp)
        r = _div(tp, tp + fn)
        f1 = _div(2 * p * r, p + r)
        per_class[cls] = {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f1}
        precisions.append(p)
        class_recalls.append(r)
        f1s.append(f1)

    macro_f1 = round(sum(f1s) / len(CLASSES), 4)
    return {
        "total_cases": total,
        "accuracy": _div(correct, total),
        "precision": round(sum(precisions) / len(CLASSES), 4),
        "recall": round(sum(class_recalls) / len(CLASSES), 4),
        "f1_score": macro_f1,
        "macro_f1": macro_f1,
        "per_class": per_class,
        "confusion_matrix": matrix,
        "retrieval_recall_at_5": round(sum(recalls) / len(recalls), 4) if recalls else None,
        "mrr": round(sum(rrs) / len(rrs), 4) if rrs else None,
        "retrieval_evaluated_cases": len(recalls),
        "structured_output_validity": _div(schema_valid, total),
        "policy_citation_validity": _div(citation_valid, citation_checked),
        "human_review_rate": _div(human_reviews, total),
        "guardrail_override_rate": _div(overrides, total),
    }


async def evaluate_with_ragas(
    records: list[dict[str, Any]],
    faithfulness_metric=None,
    relevancy_metric=None,
) -> dict[str, Any]:
    """Notebook Section 8 pattern: RAGAS collection metrics via asynchronous .ascore() calls."""
    if faithfulness_metric is None or relevancy_metric is None:
        from ragas.metrics.collections import AnswerRelevancy, Faithfulness

        from rag.ingestion import get_embeddings

        judge_llm = get_judge_llm()
        embeddings = get_embeddings()
        faithfulness_metric = faithfulness_metric or Faithfulness(llm=judge_llm)
        relevancy_metric = relevancy_metric or AnswerRelevancy(llm=judge_llm, embeddings=embeddings)

    faith_scores: list[float] = []
    rel_scores: list[float] = []
    per_case: list[dict[str, Any]] = []

    for rec in records:
        question = rec.get("customer_request", "")
        resp = rec.get("final_output") or {}
        answer = f"Decision: {resp.get('decision', '')}. Justification: {resp.get('justification', '')}"
        contexts = [c.get("content", "") for c in (rec.get("vector_results") or []) if c.get("content")]

        f_res = await faithfulness_metric.ascore(
            user_input=question,
            response=answer,
            retrieved_contexts=contexts,
        )
        r_res = await relevancy_metric.ascore(
            user_input=question,
            response=answer,
        )
        f_val = float(getattr(f_res, "value", f_res))
        r_val = float(getattr(r_res, "value", r_res))
        faith_scores.append(f_val)
        rel_scores.append(r_val)
        per_case.append(
            {
                "test_id": rec.get("test_id"),
                "faithfulness": round(f_val, 4),
                "answer_relevancy": round(r_val, 4),
            }
        )

    n = len(per_case)
    return {
        "evaluated_cases": n,
        "avg_faithfulness": round(sum(faith_scores) / n, 4) if n else None,
        "avg_answer_relevancy": round(sum(rel_scores) / n, 4) if n else None,
        "per_case": per_case,
    }


def judge_decision(
    customer_request: str,
    expected_decision: str,
    expected_policy_ids: list[str],
    retrieved_context: str,
    generated_output: dict[str, Any],
    llm=None,
) -> JudgeResult:
    """Single offline LLM-as-a-Judge call (policy adherence, evidence grounding, reasoning quality)."""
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
    mean = (res.policy_adherence + res.evidence_grounding + res.reasoning_quality) / 3.0
    return res.model_copy(update={"overall_score": round(mean, 2)})


def aggregate_judge_scores(results: list[JudgeResult]) -> dict[str, float]:
    n = len(results)
    if not n:
        return {
            "evaluated_cases": 0,
            "avg_policy_adherence": 0.0,
            "avg_evidence_grounding": 0.0,
            "avg_reasoning_quality": 0.0,
            "avg_overall_score": 0.0,
        }
    return {
        "evaluated_cases": n,
        "avg_policy_adherence": round(sum(r.policy_adherence for r in results) / n, 4),
        "avg_evidence_grounding": round(sum(r.evidence_grounding for r in results) / n, 4),
        "avg_reasoning_quality": round(sum(r.reasoning_quality for r in results) / n, 4),
        "avg_overall_score": round(sum(r.overall_score for r in results) / n, 4),
    }


def run_evaluation(
    cases_path: Path = DEFAULT_CASES,
    report_path: Path = DEFAULT_REPORT,
    run_judge: bool = True,
    run_ragas: bool = True,
    workflow=None,
    judge_llm=None,
    faithfulness_metric=None,
    relevancy_metric=None,
) -> dict[str, Any]:
    """Run golden test cases through the live LangGraph workflow and generate JSON report."""
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    runner = workflow if workflow is not None else refund_workflow

    records: list[dict[str, Any]] = []
    judge_results: list[JudgeResult] = []
    errors: list[str] = []

    for case in cases:
        tid = case["test_id"]
        query = case["customer_request"]
        state = runner.invoke({"raw_query": query})
        final_out = state.get("final_output") or {}
        guard = state.get("guardrail_result")
        post_guard = state.get("post_guardrail_result")
        overridden = bool(
            (guard is not None and not guard.passed)
            or (post_guard is not None and not post_guard.passed)
        )

        rec: dict[str, Any] = {
            "test_id": tid,
            "customer_request": query,
            "expected_decision": case["expected_decision"],
            "expected_policy_ids": case.get("expected_policy_ids", []),
            "vector_results": state.get("vector_results") or [],
            "final_output": final_out,
            "guardrail_overridden": overridden,
        }

        if run_judge:
            try:
                j_res = judge_decision(
                    customer_request=query,
                    expected_decision=case["expected_decision"],
                    expected_policy_ids=case.get("expected_policy_ids", []),
                    retrieved_context=state.get("combined_context") or "",
                    generated_output=final_out,
                    llm=judge_llm,
                )
                judge_results.append(j_res)
                rec["judge_result"] = j_res.model_dump()
            except Exception as exc:
                errors.append(f"Judge {tid}: {exc}")
                rec["judge_result"] = None

        records.append(rec)

    ragas_summary: dict[str, Any] = {"evaluated_cases": 0, "avg_faithfulness": None, "avg_answer_relevancy": None, "per_case": []}
    if run_ragas:
        try:
            ragas_summary = asyncio.run(
                evaluate_with_ragas(
                    records,
                    faithfulness_metric=faithfulness_metric,
                    relevancy_metric=relevancy_metric,
                )
            )
        except Exception as exc:
            errors.append(f"RAGAS: {exc}")
            logger.warning("RAGAS evaluation failed: %s", exc)

    report = {
        "metrics": compute_metrics(records, k=5),
        "ragas": ragas_summary,
        "llm_judge": aggregate_judge_scores(judge_results),
        "errors": errors,
        "results": records,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description="Evaluate Refund Verification Neo4j GraphRAG workflow.")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--skip-judge", action="store_true")
    parser.add_argument("--skip-ragas", action="store_true")
    args = parser.parse_args()

    report = run_evaluation(
        args.cases,
        args.output,
        run_judge=not args.skip_judge,
        run_ragas=not args.skip_ragas,
    )
    print(json.dumps({"metrics": report["metrics"], "ragas": report["ragas"], "llm_judge": report["llm_judge"]}, indent=2))


if __name__ == "__main__":
    main()
