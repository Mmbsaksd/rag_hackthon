"""Offline evaluation runner and deterministic metrics using the live LangGraph workflow."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from config import configure_logging
from evaluation.llm_judge import aggregate_judge_scores, judge_decision
from orchestrator.workflow import refund_workflow
from processing.schemas import RefundDecision

logger = logging.getLogger(__name__)

CLASSES: tuple[str, ...] = ("APPROVED", "REJECTED", "HUMAN_REVIEW_REQUIRED")
EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_CASES = EVAL_DIR / "test_cases.json"
DEFAULT_REPORT = EVAL_DIR / "evaluation_report.json"


def _div(num: float, den: float) -> float:
    return round(num / den, 4) if den else 0.0


def compute_metrics(records: list[dict[str, Any]], k: int = 5) -> dict[str, Any]:
    """Compute decision, retrieval (when ground-truth exists), and safety metrics."""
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

        # Structured-output validity
        try:
            parsed = RefundDecision.model_validate(resp)
            schema_valid += 1
        except ValidationError:
            parsed = None

        if parsed and parsed.decision == "HUMAN_REVIEW_REQUIRED":
            human_reviews += 1
        if rec.get("guardrail_overridden"):
            overrides += 1

        # Retrieval metrics ONLY when ground-truth expected_policy_ids exist
        vec_chunks = (rec.get("vector_results") or [])[:k]
        expected_pids = {str(p).strip().upper() for p in (rec.get("expected_policy_ids") or []) if p}
        if expected_pids:
            ordered_pids = [str(c.get("policy_id", "")).strip().upper() for c in vec_chunks if c.get("policy_id")]
            recalls.append(len(expected_pids & set(ordered_pids)) / len(expected_pids))
            rr = next((1.0 / i for i, pid in enumerate(ordered_pids, 1) if pid in expected_pids), 0.0)
            rrs.append(rr)

        # Policy citation validity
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


def run_evaluation(
    cases_path: Path = DEFAULT_CASES,
    report_path: Path = DEFAULT_REPORT,
    run_judge: bool = True,
    workflow=None,
    judge_llm=None,
) -> dict[str, Any]:
    """Run golden test cases through the exact LangGraph workflow and save JSON report."""
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    runner = workflow if workflow is not None else refund_workflow

    records: list[dict[str, Any]] = []
    judge_results = []
    judge_errors: list[str] = []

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
                judge_errors.append(f"{tid}: {exc}")
                rec["judge_result"] = None

        records.append(rec)

    report = {
        "metrics": compute_metrics(records, k=5),
        "llm_judge": aggregate_judge_scores(judge_results),
        "judge_errors": judge_errors,
        "results": records,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description="Evaluate Refund Verification LangGraph workflow.")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--skip-judge", action="store_true")
    args = parser.parse_args()
    report = run_evaluation(args.cases, args.output, run_judge=not args.skip_judge)
    print(json.dumps(report["metrics"], indent=2))
    print(json.dumps(report["llm_judge"], indent=2))


if __name__ == "__main__":
    main()
