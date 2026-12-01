"""Router Node for ResearchFlow-AI.

Evaluates retrieval coverage, sub-question failure reasons, LLM call budget, and per-subquestion retry counts
to determine the next graph execution path:
- proceed_to_analysis: Sufficient research papers/chunks retrieved for sub-questions or budget cap met.
- research_alt_source: Triggered when failure cause is 'wrong_topical_angle' or 'sources_too_theoretical' (Semantic Scholar).
- research_broaden: Triggered when failure cause is 'query_too_narrow' (ArXiv query expansion).
- fail_insufficient: All retries exhausted or severe error state.

Enforces budget-aware stopping (MAX_CALL_BUDGET) and per-subquestion max-2 retry cap.
"""

import logging
import os
from typing import Dict, Any, List
from backend.app.state import ResearchState, record_node_metrics

logger = logging.getLogger("researchflow.router")
logging.basicConfig(level=logging.INFO)

ROUTER_MODEL = os.getenv("GROQ_ROUTER_MODEL", "llama-3.1-8b-instant")
DEFAULT_MAX_CALL_BUDGET = int(os.getenv("MAX_CALL_BUDGET", "12"))
MAX_RETRIES_PER_SUBQ = 2


def router_node(state: ResearchState) -> Dict[str, Any]:
    """
    Router Node.
    
    Diagnoses failure reasons from state["analysis"] or state["papers"], checks budget constraints,
    tracks per-subquestion retry counts, and emits a structured routing decision.
    """
    plan = state.get("plan")
    papers = state.get("papers", [])
    errors = state.get("errors", [])
    existing_routing = state.get("routing_decision") or {}
    analysis_dict = state.get("analysis") or {}

    subq_retry_counts = dict(state.get("subq_retry_counts") or {})
    call_count = state.get("call_count", 0)
    max_budget = state.get("max_call_budget") or DEFAULT_MAX_CALL_BUDGET

    alt_source_used = existing_routing.get("alt_source_used", False)
    broaden_used = existing_routing.get("broaden_used", False)
    attempt_count = existing_routing.get("attempt_count", 0) + 1

    if not plan or not plan.get("sub_questions"):
        reason = "No valid plan or sub-questions found in state. Routing to fail_insufficient."
        logger.error(f"[Router Node] {reason}")
        return {
            "routing_decision": {
                "route": "fail_insufficient",
                "reasoning": reason,
                "attempt_count": attempt_count,
                "alt_source_used": alt_source_used,
                "broaden_used": broaden_used,
                "subq_coverage": 0.0,
            },
            "subq_retry_counts": subq_retry_counts,
            "node_metrics": record_node_metrics(state, "router", tokens=0, calls=0),
        }

    sub_questions = plan.get("sub_questions", [])
    total_subqs = len(sub_questions)

    # Track coverage and failing sub-questions
    subqs_with_chunks = set()
    failing_subq_reasons: Dict[str, str] = {}

    for subq in sub_questions:
        subq_id = subq["id"]
        subq_analysis = analysis_dict.get(subq_id, {})
        status = subq_analysis.get("status")
        chunk_count = subq_analysis.get("retrieved_chunk_count", 0)

        if status in ("success", "low_confidence") or chunk_count > 0:
            subqs_with_chunks.add(subq_id)
        elif status == "insufficient_evidence":
            failing_subq_reasons[subq_id] = subq_analysis.get("failure_reason") or "zero_chunks_found"

    # Also check papers list for coverage
    for paper in papers:
        subq_id = paper.get("subq_id")
        content_chunks = paper.get("content_chunks") or []
        if subq_id and (content_chunks or paper.get("abstract")):
            subqs_with_chunks.add(subq_id)

    # Identify sub-questions with no retrieved content as failing
    for subq in sub_questions:
        subq_id = subq["id"]
        if subq_id not in subqs_with_chunks and subq_id not in failing_subq_reasons:
            failing_subq_reasons[subq_id] = "zero_chunks_found"

    covered_count = len(subqs_with_chunks)
    coverage_ratio = covered_count / total_subqs if total_subqs > 0 else 0.0

    logger.info(
        f"[Router Node] Attempt {attempt_count} | Coverage: {covered_count}/{total_subqs} ({coverage_ratio:.1%}). "
        f"Calls: {call_count}/{max_budget} | Failing subqs: {list(failing_subq_reasons.keys())}"
    )

    # --- 1. Budget-Aware Stopping ---
    if call_count >= max_budget and failing_subq_reasons:
        route = "proceed_to_analysis"
        reason = (
            f"Budget limit reached ({call_count}/{max_budget} calls). Overriding retry and proceeding to analysis "
            f"accepting low_confidence / available evidence for sub-questions {list(failing_subq_reasons.keys())}."
        )
        logger.warning(f"[Router Node] BUDGET-AWARE STOPPING: {reason}")
        return {
            "routing_decision": {
                "route": route,
                "reasoning": reason,
                "attempt_count": attempt_count,
                "alt_source_used": alt_source_used,
                "broaden_used": broaden_used,
                "subq_coverage": coverage_ratio,
            },
            "subq_retry_counts": subq_retry_counts,
            "node_metrics": record_node_metrics(state, "router", tokens=0, calls=0),
        }

    # --- 2. Check Per-Subquestion Max-2 Retry Cap ---
    retryable_failing_subqs = []
    for subq_id in failing_subq_reasons:
        current_retries = subq_retry_counts.get(subq_id, 0)
        if current_retries < MAX_RETRIES_PER_SUBQ:
            retryable_failing_subqs.append(subq_id)
        else:
            logger.warning(f"[Router Node] Sub-question '{subq_id}' has reached max {MAX_RETRIES_PER_SUBQ} retries. Blocking loop.")

    # --- 3. Routing Decision Logic ---
    # High coverage AND no retryable failing sub-questions
    if coverage_ratio >= 0.5 and not retryable_failing_subqs:
        route = "proceed_to_analysis"
        reason = (
            f"Sufficient evidence retrieved ({covered_count}/{total_subqs} covered, {coverage_ratio:.1%}). "
            f"Proceeding to parallel analysis fan-out."
        )

    elif not retryable_failing_subqs and failing_subq_reasons:
        route = "proceed_to_analysis"
        reason = (
            f"All failing sub-questions {list(failing_subq_reasons.keys())} reached max retry cap ({MAX_RETRIES_PER_SUBQ}). "
            f"Accepting current evidence and proceeding to analysis."
        )

    # Diagnosed Cause-Driven Strategy Selection for retryable sub-questions
    elif retryable_failing_subqs:
        # Increment retry counts for failing sub-questions
        for target_id in retryable_failing_subqs:
            subq_retry_counts[target_id] = subq_retry_counts.get(target_id, 0) + 1

        primary_reason = failing_subq_reasons.get(retryable_failing_subqs[0], "zero_chunks_found")

        # Cause A: Query too narrow -> Broaden ArXiv queries
        if primary_reason == "query_too_narrow" and not broaden_used:
            route = "research_broaden"
            broaden_used = True
            reason = (
                f"Diagnosed cause '{primary_reason}' for sub-questions {retryable_failing_subqs}. "
                f"broadening ArXiv search query parameters for retrieval."
            )

        # Cause B: Wrong topical angle or sources too theoretical or zero chunks -> Switch to Semantic Scholar
        elif primary_reason in ("wrong_topical_angle", "sources_too_theoretical", "zero_chunks_found") and not alt_source_used:
            route = "research_alt_source"
            alt_source_used = True
            reason = (
                f"Diagnosed cause '{primary_reason}' for sub-questions {retryable_failing_subqs}. "
                f"Switching retrieval to alternative source (Semantic Scholar) for broader coverage."
            )

        # Fallback Strategy if primary strategy already used
        elif not broaden_used:
            route = "research_broaden"
            broaden_used = True
            reason = (
                f"Retrying research for sub-questions {retryable_failing_subqs}. "
                f"Broadening search query parameters."
            )
        elif not alt_source_used:
            route = "research_alt_source"
            alt_source_used = True
            reason = (
                f"Retrying research for sub-questions {retryable_failing_subqs}. "
                f"Switching retrieval to alternative source."
            )
        else:
            route = "fail_insufficient"
            reason = (
                f"Insufficient research evidence after exhausting all retrieval fallbacks for sub-questions {retryable_failing_subqs}."
            )

    else:
        route = "proceed_to_analysis"
        reason = f"Coverage acceptable ({coverage_ratio:.1%}). Proceeding to analysis."

    logger.info(f"[Router Node] Decision: '{route}' | Reason: {reason}")

    routing_decision = {
        "route": route,
        "reasoning": reason,
        "attempt_count": attempt_count,
        "alt_source_used": alt_source_used,
        "broaden_used": broaden_used,
        "subq_coverage": coverage_ratio,
        "failing_subqs": retryable_failing_subqs,
    }

    return {
        "routing_decision": routing_decision,
        "subq_retry_counts": subq_retry_counts,
        "node_metrics": record_node_metrics(state, "router", tokens=0, calls=0),
    }
