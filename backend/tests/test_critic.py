"""Unit tests for Critic Node quality auditing and confidence-mismatch detection."""

import pytest
from backend.app.nodes.critic import critic_node
from backend.app.graph import route_after_critic


def test_critic_catches_confidence_mismatch():
    """Verify Critic catches prose overstating certainty for low_confidence finding."""
    # Report contains overconfident prose 'definitively proves'
    report = {
        "title": "Overconfident Draft Report",
        "executive_summary": "This research definitively proves flawless 100% computational efficiency.",
        "key_findings": ["1. Conclusively demonstrates optimal performance."],
        "unverified_citations": [],
    }
    # Underlying analysis has low_confidence status
    analysis_dict = {
        "subq_1": {
            "status": "low_confidence",
            "low_confidence": True,
            "citations": ["arxiv:2506.06962v3"],
        }
    }
    state = {
        "report": report,
        "analysis": analysis_dict,
        "cross_subq_conflicts": [],
        "critic_retry_count": 0,
        "call_count": 0,
        "token_count": 0,
    }

    res = critic_node(state)
    review = res["critic_review"]

    assert review["status"] == "revise"
    assert len(review["confidence_mismatches"]) > 0
    assert res["critic_retry_count"] == 1

    # Verify Graph route_after_critic routes back to 'report'
    state["critic_review"] = review
    state["critic_retry_count"] = res["critic_retry_count"]
    next_node = route_after_critic(state)
    assert next_node == "report"


def test_critic_max_1_retry_fallback_to_ship_with_flags():
    """Verify Critic falls back to 'ship_with_flags' after max 1 revision attempt."""
    report = {
        "title": "Draft Report",
        "executive_summary": "Conclusively proves results.",
        "key_findings": ["Findings"],
        "unverified_citations": ["arxiv:phantom99"],
    }
    analysis_dict = {"subq_1": {"status": "low_confidence", "low_confidence": True}}

    # State where critic_retry_count is already 1
    state = {
        "report": report,
        "analysis": analysis_dict,
        "cross_subq_conflicts": [],
        "critic_retry_count": 1,
        "call_count": 0,
        "token_count": 0,
    }

    res = critic_node(state)
    review = res["critic_review"]

    assert review["status"] == "ship_with_flags"

    # Verify Graph route_after_critic completes to END
    state["critic_review"] = review
    next_node = route_after_critic(state)
    assert next_node == "__end__"
