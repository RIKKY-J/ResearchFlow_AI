"""Unit tests for Merge Node cross-subquestion contradiction detection and attribution."""

import pytest
from backend.app.nodes.merge import merge_node, build_merge_prompt


def test_merge_prompt_builder():
    analysis_dict = {
        "subq_1": {"question": "Q1", "answer": "A1 [arxiv:1111]", "citations": ["arxiv:1111"]},
        "subq_2": {"question": "Q2", "answer": "A2 [arxiv:2222]", "citations": ["arxiv:2222"]},
    }
    prompt = build_merge_prompt(analysis_dict)
    assert "subq_1" in prompt
    assert "subq_2" in prompt
    assert "CROSS-SUBQUESTION CONTRADICTIONS" in prompt


def test_merge_detects_cross_subq_conflicts(monkeypatch):
    # Mock LLM to return a cross-subquestion conflict between subq_1 and subq_2
    def mock_merge_llm(prompt):
        import json
        return json.dumps({
            "cross_subq_conflicts": [
                {
                    "subq_a": "subq_1",
                    "subq_b": "subq_2",
                    "conflict_summary": "Subq 1 states complexity is linear O(N) while Subq 2 states complexity is quadratic O(N^2).",
                    "evidence_a": "Self-attention runs in linear O(N) time [arxiv:1111]",
                    "evidence_b": "Self-attention requires quadratic O(N^2) memory [arxiv:2222]",
                }
            ],
            "merged_summary": "Identified contradiction between subq_1 and subq_2 computational complexity claims."
        }), 40

    monkeypatch.setattr("backend.app.nodes.merge.call_merge_llm", mock_merge_llm)

    state = {
        "analysis": {
            "subq_1": {"question": "Q1", "answer": "Linear complexity O(N)", "citations": ["arxiv:1111"]},
            "subq_2": {"question": "Q2", "answer": "Quadratic complexity O(N^2)", "citations": ["arxiv:2222"]},
        },
        "cross_subq_conflicts": [],
        "call_count": 0,
        "token_count": 0,
    }

    result = merge_node(state)
    conflicts = result["cross_subq_conflicts"]

    assert len(conflicts) == 1
    assert conflicts[0]["subq_a"] == "subq_1"
    assert conflicts[0]["subq_b"] == "subq_2"
    assert "linear O(N)" in conflicts[0]["conflict_summary"]
    assert "quadratic O(N^2)" in conflicts[0]["conflict_summary"]
