# 07 — Evaluation Architecture

![Evaluation Architecture](images/07_evaluation_architecture.svg)

- **Mermaid source:** [07_evaluation_architecture.mmd](diagrams/07_evaluation_architecture.mmd)

## Purpose

Explain the offline evaluation pipeline in `evaluation/evaluate.py` — strictly separated from live refund decisions — combining golden test cases, deterministic metrics, RAGAS collection metrics (`Faithfulness`, `AnswerRelevancy`), and a single offline LLM-as-a-Judge.

## Step-by-Step Explanation

1. **Golden dataset (`evaluation/test_cases.json`):** Contains 8 test cases (`TC-001` to `TC-008`) covering `APPROVED`, `REJECTED`, `HUMAN_REVIEW_REQUIRED`, delayed delivery, missing information, and prompt injection.
2. **Workflow execution (`run_evaluation()`):** Invokes the **exact same** `refund_workflow` used by FastAPI (`runner.invoke({"raw_query": query})`) for every test case and tracks `guardrail_overridden`.
3. **Deterministic metrics (`compute_metrics()`):**
   - **Decision metrics:** `accuracy`, `precision`, `recall`, `f1_score`, `macro_f1`, `per_class`, `confusion_matrix`.
   - **Retrieval metrics** (calculated only when `expected_policy_ids` exist): `retrieval_recall_at_5`, `mrr`, `retrieval_evaluated_cases`.
   - **Safety & reliability metrics:** `structured_output_validity`, `policy_citation_validity`, `human_review_rate`, `guardrail_override_rate`.
4. **RAGAS collection metrics (`evaluate_with_ragas()`):**
   - Imports `Faithfulness` and `AnswerRelevancy` from `ragas.metrics.collections`.
   - Runs asynchronous `.ascore()` calls via `asyncio.run(...)` with `user_input`, `response` (`"Decision: ... Justification: ..."`), and `retrieved_contexts`.
   - Averages `avg_faithfulness` and `avg_answer_relevancy` alongside `per_case` scores.
5. **Offline LLM-as-a-Judge (`judge_decision()` + `aggregate_judge_scores()`):**
   - Uses `config.get_judge_llm()` (`JUDGE_PROVIDER` / `JUDGE_MODEL`).
   - Scores `policy_adherence`, `evidence_grounding`, and `reasoning_quality` (`1–5`), recomputes `overall_score` deterministically as the arithmetic mean, and records a short `explanation`.
6. **Report output:** Writes JSON report to `evaluation/evaluation_report.json`.
7. **Live isolation:** Neither `evaluate_with_ragas()` nor `judge_decision()` is ever imported by `app.py` or `orchestrator/workflow.py`.

## Relevant Python Files

- [evaluation/evaluate.py](../../evaluation/evaluate.py)
- [evaluation/test_cases.json](../../evaluation/test_cases.json)
- [processing/schemas.py](../../processing/schemas.py)
- [config.py](../../config.py)
- [orchestrator/workflow.py](../../orchestrator/workflow.py)

## Important Classes and Functions

- `evaluation/evaluate.py`: `compute_metrics()`, `evaluate_with_ragas()`, `judge_decision()`, `aggregate_judge_scores()`, `run_evaluation()`, `main()`
- `processing/schemas.py`: `JudgeResult`, `RefundDecision`
- `config.py`: `get_judge_llm()`

## Data Flow

`test_cases.json` → `refund_workflow.invoke()` → case records → (`compute_metrics()` + `evaluate_with_ragas()` + `judge_decision()`) → `evaluation/evaluation_report.json`.

## Actual Implementation Status

- **Implemented:** Full deterministic metrics suite, async RAGAS collection metrics (`.ascore()`), consolidated offline LLM judge, and CLI flags (`--cases`, `--output`, `--skip-judge`, `--skip-ragas`).
- **Verified offline:** `compute_metrics()`, `aggregate_judge_scores()`, and async `.ascore()` calls tested with mocks in `tests/test_refund.py`.
- **Not yet verified live:** Real `ragas.metrics.collections` execution and live judge LLM scoring.

## Known Limitations

- `ragas` is not installed in `F:\anaconda`.
- All 8 golden test cases are text-only; image-based cases are currently covered in `tests/test_refund.py` (`test_09`, `test_10`).
- `evaluation/evaluate.py` runs sequentially (no parallel async batching across test cases).
