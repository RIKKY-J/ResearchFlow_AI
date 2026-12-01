"""Verification tests for Week 4: Reasoned Retries, Budget-Aware Stopping, and Graph Feedback Loops."""

import pytest
from backend.app.nodes.router import router_node
from backend.app.nodes.analysis import analyze_single_subquestion
from backend.app.graph import route_after_merge, route_next_step
from backend.app.services import chroma_store


def test_pathological_retry_terminates_at_max_2():
    """Confirm retry loop terminates after max 2 retries per sub-question."""
    subqs = [{"id": "subq_stubborn", "question": "Stubborn query that never succeeds"}]
    analysis_dict = {
        "subq_stubborn": {
            "status": "insufficient_evidence",
            "failure_reason": "zero_chunks_found",
            "retrieved_chunk_count": 0,
        }
    }
    # State where subq_stubborn has already been retried 2 times
    state = {
        "plan": {"sub_questions": subqs},
        "papers": [],
        "analysis": analysis_dict,
        "subq_retry_counts": {"subq_stubborn": 2},
        "routing_decision": {"alt_source_used": True, "broaden_used": True, "attempt_count": 2},
        "call_count": 4,
        "max_call_budget": 12,
    }

    # Verify Router stops looping for subq_stubborn
    res = router_node(state)
    decision = res["routing_decision"]
    assert decision["route"] == "proceed_to_analysis"
    assert "reached max retry cap" in decision["reasoning"]

    # Verify Graph route_after_merge returns END
    next_node = route_after_merge(state)
    assert next_node == "report"


def test_diagnosed_retry_strategy_selection():
    """Confirm Router selects strategy based on diagnosed cause (query_too_narrow vs wrong_topical_angle)."""
    subqs = [{"id": "subq_narrow", "question": "Specific narrow mathematical formula query"}]

    # 1. Query too narrow -> Should select research_broaden
    state_narrow = {
        "plan": {"sub_questions": subqs},
        "papers": [],
        "analysis": {
            "subq_narrow": {
                "status": "insufficient_evidence",
                "failure_reason": "query_too_narrow",
                "retrieved_chunk_count": 0,
            }
        },
        "subq_retry_counts": {"subq_narrow": 0},
        "routing_decision": {"alt_source_used": False, "broaden_used": False},
    }
    res_narrow = router_node(state_narrow)
    assert res_narrow["routing_decision"]["route"] == "research_broaden"
    assert "broadening ArXiv" in res_narrow["routing_decision"]["reasoning"]

    # 2. Wrong topical angle -> Should select research_alt_source (Semantic Scholar)
    state_angle = {
        "plan": {"sub_questions": subqs},
        "papers": [],
        "analysis": {
            "subq_narrow": {
                "status": "insufficient_evidence",
                "failure_reason": "wrong_topical_angle",
                "retrieved_chunk_count": 0,
            }
        },
        "subq_retry_counts": {"subq_narrow": 0},
        "routing_decision": {"alt_source_used": False, "broaden_used": False},
    }
    res_angle = router_node(state_angle)
    assert res_angle["routing_decision"]["route"] == "research_alt_source"
    assert "alternative source" in res_angle["routing_decision"]["reasoning"]


def test_budget_aware_stopping():
    """Confirm low budget ceiling forces Router and Graph to stop retries."""
    subqs = [{"id": "subq_1", "question": "Q1"}]
    analysis_dict = {
        "subq_1": {
            "status": "insufficient_evidence",
            "failure_reason": "zero_chunks_found",
            "retrieved_chunk_count": 0,
        }
    }
    # State where call_count (12) has reached max_call_budget (12)
    state = {
        "plan": {"sub_questions": subqs},
        "papers": [],
        "analysis": analysis_dict,
        "subq_retry_counts": {"subq_1": 0},
        "call_count": 12,
        "max_call_budget": 12,
    }

    # Router overrides retry and forces proceed_to_analysis
    res = router_node(state)
    decision = res["routing_decision"]
    assert decision["route"] == "proceed_to_analysis"
    assert "Budget limit reached" in decision["reasoning"]

    # Graph route_after_merge terminates loop to END
    next_node = route_after_merge(state)
    assert next_node == "report"
