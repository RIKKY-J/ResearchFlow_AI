"""Unit tests for Report Agent Node and Citation-Integrity Guardrail."""

import pytest
from backend.app.nodes.report import report_node, extract_cited_paper_ids


def test_extract_cited_paper_ids_helper():
    text = "The model uses [arxiv:2312.12345v1] and [s2:paper999] for evaluation."
    pids = extract_cited_paper_ids(text)
    assert pids == {"arxiv:2312.12345v1", "s2:paper999"}


def test_report_node_synthesizes_all_required_sections():
    state = {
        "topic": "Retrieval Augmented Generation",
        "plan": {"sub_questions": [{"id": "subq_1", "question": "Q1"}]},
        "analysis": {
            "subq_1": {
                "subq_id": "subq_1",
                "question": "Q1",
                "answer": "Answer 1 [arxiv:2506.06962v3]",
                "citations": ["arxiv:2506.06962v3"],
                "status": "success",
            }
        },
        "cross_subq_conflicts": [],
        "call_count": 0,
        "token_count": 0,
    }

    res = report_node(state)
    report = res["report"]

    assert report["title"] is not None
    assert report["executive_summary"] != ""
    assert len(report["key_findings"]) > 0
    assert report["methodology_comparison"] != ""
    assert report["disagreements_in_literature"] != ""
    assert len(report["research_gaps"]) > 0
    assert len(report["future_directions"]) > 0


def test_report_citation_guardrail_flags_unverified_citations(monkeypatch):
    # Mock call_report_llm to inject a phantom paper_id 'arxiv:9999.9999' not present in state["analysis"]
    def mock_report_llm(prompt):
        import json
        return json.dumps({
            "title": "Report with Phantom Citation",
            "executive_summary": "Summary with phantom citation [arxiv:9999.9999].",
            "key_findings": ["Finding with verified [arxiv:2506.06962v3] and phantom [arxiv:9999.9999]."],
            "methodology_comparison": "Methodology.",
            "disagreements_in_literature": "Disagreements.",
            "research_gaps": ["Gap 1"],
            "future_directions": ["Direction 1"]
        }), 50

    monkeypatch.setattr("backend.app.nodes.report.call_report_llm", mock_report_llm)

    state = {
        "topic": "Test Topic",
        "analysis": {
            "subq_1": {
                "citations": ["arxiv:2506.06962v3"],
                "status": "success",
            }
        },
        "cross_subq_conflicts": [],
        "call_count": 0,
        "token_count": 0,
    }

    res = report_node(state)
    report = res["report"]

    assert "arxiv:9999.9999" in report["unverified_citations"]
    assert any("unverified citation" in flag.lower() for flag in report["confidence_flags"])
