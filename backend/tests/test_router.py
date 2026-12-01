"""Unit tests for Router Node decision logic and reasoning output."""

import pytest
from backend.app.nodes.router import router_node


def make_state(papers, sub_questions, routing_decision=None, errors=None):
    return {
        "plan": {
            "topic": "test topic",
            "sub_questions": sub_questions,
        },
        "papers": papers,
        "routing_decision": routing_decision,
        "errors": errors or [],
    }


def test_router_proceeds_to_analysis_on_high_coverage():
    subqs = [
        {"id": "subq_1", "question": "Q1"},
        {"id": "subq_2", "question": "Q2"},
    ]
    papers = [
        {"paper_id": "arxiv:1111.1111", "subq_id": "subq_1", "content_chunks": ["chunk 1"]},
        {"paper_id": "arxiv:2222.2222", "subq_id": "subq_2", "content_chunks": ["chunk 2"]},
    ]
    state = make_state(papers, subqs)
    res = router_node(state)
    decision = res["routing_decision"]

    assert decision["route"] == "proceed_to_analysis"
    assert "Sufficient evidence retrieved" in decision["reasoning"]
    assert decision["subq_coverage"] == 1.0


def test_router_switches_to_alt_source_on_low_coverage():
    subqs = [
        {"id": "subq_1", "question": "Q1"},
        {"id": "subq_2", "question": "Q2"},
        {"id": "subq_3", "question": "Q3"},
    ]
    papers = []  # 0 papers retrieved initially
    state = make_state(papers, subqs)
    res = router_node(state)
    decision = res["routing_decision"]

    assert decision["route"] == "research_alt_source"
    assert decision["alt_source_used"] is True
    assert "Switching retrieval to alternative source" in decision["reasoning"]


def test_router_broadens_search_after_alt_source():
    subqs = [
        {"id": "subq_1", "question": "Q1"},
        {"id": "subq_2", "question": "Q2"},
    ]
    papers = []
    initial_routing = {"alt_source_used": True, "broaden_used": False, "attempt_count": 1}
    state = make_state(papers, subqs, routing_decision=initial_routing)
    res = router_node(state)
    decision = res["routing_decision"]

    assert decision["route"] == "research_broaden"
    assert decision["broaden_used"] is True
    assert "Broadening search query parameters" in decision["reasoning"]


def test_router_fails_insufficient_when_fallbacks_exhausted():
    subqs = [
        {"id": "subq_1", "question": "Q1"},
        {"id": "subq_2", "question": "Q2"},
    ]
    papers = []
    exhausted_routing = {"alt_source_used": True, "broaden_used": True, "attempt_count": 2}
    state = make_state(papers, subqs, routing_decision=exhausted_routing)
    res = router_node(state)
    decision = res["routing_decision"]

    assert decision["route"] == "fail_insufficient"
    assert "Insufficient research evidence after exhausting all retrieval fallbacks" in decision["reasoning"]
