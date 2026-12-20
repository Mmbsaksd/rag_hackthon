# 05 — Refund Decision Workflow (LangGraph)

![Refund Decision Workflow](images/05_refund_decision_workflow.svg)

- **Mermaid source:** [05_refund_decision_workflow.mmd](diagrams/05_refund_decision_workflow.mmd)

## Purpose

Document the single LangGraph `StateGraph` in `orchestrator/workflow.py` that orchestrates raw input validation, extraction, GraphRAG retrieval, pre-decision guardrails, refund evaluation, post-decision guardrails, and final response generation.

## Step-by-Step Explanation

1. **`START → extract_input`:**
   - Runs `validate_raw_input()` first (non-empty query or image, max query length `4000`, max image size `5 MB`, allowed extensions `.jpg`/`.jpeg`/`.png`/`.webp`, Pillow image verification, prompt-injection warning detection).
   - If invalid, skips `extract_customer_input()` and records failure in `guardrail_result`.
   - If valid, calls `extract_customer_input()` (text and/or base64 image multimodal prompt) returning `InputExtractionResult` with null unknown fields.
2. **`extract_input → retrieve_context`:**
   - If `guardrail_result.passed` is `False`, returns empty retrieval results immediately (skips Neo4j).
   - Otherwise joins `raw_query`, `product_name`, `refund_reason`, and `evidence_description` and calls `rag.retrieval.retrieve_context()`.
3. **`retrieve_context → pre_guardrail`:**
   - Preserves any earlier `raw_input` guardrail failure verbatim.
   - Otherwise calls `validate_pre_decision()` checking: non-null extraction, retrieved policy availability, `policy_id`/`chunk_id` presence, non-empty chunk text, substantive customer details, unreadable/failed image extraction, conflicting allow/deny policies (`_detect_policy_conflict()`), and instruction-like text inside retrieved chunks.
4. **Conditional routing (`_route_after_pre_guardrail()`):**
   - If `guardrail_result.passed` is `True` → `evaluate_refund`.
   - If `False` → jumps directly to `final_response` (skips the decision LLM and forces `HUMAN_REVIEW_REQUIRED`).
5. **`evaluate_refund → post_guardrail`:**
   - `evaluate_refund_decision()` calls the configured LLM once with `with_structured_output(RefundDecision)` using XML-delimited `<retrieved_policy_data>` and `<untrusted_customer_data>`.
   - `validate_post_decision()` checks: Pydantic schema, allowed decision enum, non-empty `policy_references` for `APPROVED`/`REJECTED`, `policy_id` and `chunk_id` existence in retrieved context, non-empty verbatim `quote` presence inside the matched chunk, unretrieved `POL-...` mentions in `justification`, condition contradictions, unresolved `missing_information` (never auto-rejects on missing info!), and failed/unreadable image extraction.
   - Any failure overrides the decision to `HUMAN_REVIEW_REQUIRED`.
6. **`post_guardrail → final_response → END`:**
   - Serializes the validated `RefundDecision` into `final_output`. If `decision` is missing/invalid, builds a safe `HUMAN_REVIEW_REQUIRED` `RefundDecision` with `confidence=0.0`.

## Relevant Python Files

- [orchestrator/workflow.py](../../orchestrator/workflow.py)
- [decision/guardrails.py](../../decision/guardrails.py)
- [decision/generator.py](../../decision/generator.py)
- [processing/input_extraction.py](../../processing/input_extraction.py)
- [processing/schemas.py](../../processing/schemas.py)

## Important Classes and Functions

- `orchestrator/workflow.py`: `RefundState`, `extract_input()`, `retrieve_context()`, `pre_guardrail()`, `_route_after_pre_guardrail()`, `evaluate_refund()`, `post_guardrail()`, `final_response()`, `build_workflow()`, `refund_workflow`
- `decision/guardrails.py`: `validate_raw_input()`, `validate_pre_decision()`, `validate_post_decision()`, `_detect_policy_conflict()`
- `decision/generator.py`: `evaluate_refund_decision()`

## Data Flow

`RefundState` flows across all 6 nodes with keys: `raw_query`, `image_bytes`, `image_filename`, `extracted`, `vector_results`, `graph_results`, `combined_context`, `guardrail_result`, `decision`, `post_guardrail_result`, `final_output`, `errors`.

## Actual Implementation Status

- **Implemented & compiled:** Single 6-node `StateGraph` (`refund_workflow`) shared by FastAPI and offline evaluation.
- **Verified offline:** All 10 refund scenarios (`test_01` through `test_10`) pass in `tests/test_refund.py`, confirming LLM-skipping paths, conflict detection, prompt-injection warnings, and quote/ID post-guardrail overrides.

## Known Limitations

- There is no conditional edge directly after `extract_input`; invalid raw inputs pass through `retrieve_context` and `pre_guardrail` (both short-circuit cleanly without calling Neo4j or the decision LLM).
- Prompt-injection detection relies on regex warning heuristics **plus** XML data delimiting and post-guardrail verification — not a dedicated classifier model.
- `confidence` is an indicative LLM score (`0.0–1.0`), not a calibrated probability.
