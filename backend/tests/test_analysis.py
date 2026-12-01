"""Unit and integration tests for Analysis Node, Parallel Fan-Out, and Citation Membership Guardrail."""

import pytest
import unittest.mock as mock

from backend.app.nodes.analysis import analyze_single_subquestion, analysis_node, extract_cited_paper_ids
from backend.app.schemas.analysis import SubQuestionAnalysis
from backend.app.services import chroma_store


def test_extract_cited_paper_ids():
    text = "According to [arxiv:2312.12345v1] and [s2:paper999], attention mechanisms improve performance. [arxiv:2312.12345v1]"
    pids = extract_cited_paper_ids(text)
    assert pids == ["arxiv:2312.12345v1", "s2:paper999"]


def test_insufficient_evidence_when_0_chunks_found(monkeypatch):
    # Mock embed_query and chroma_store.query to return 0 chunks
    monkeypatch.setattr("backend.app.nodes.analysis.embed_query", lambda text: [0.1] * 384)
    monkeypatch.setattr(
        chroma_store,
        "query",
        lambda q, n_results=5, where=None: {"documents": [[]], "metadatas": [[]]},
    )

    subq = {"id": "subq_1", "question": "What is the computational complexity of transformer self-attention?"}
    state = {"plan": {"sub_questions": [subq]}, "papers": [], "analysis": {}, "call_count": 0}

    res, tokens = analyze_single_subquestion(subq, state)

    assert res.status == "insufficient_evidence"
    assert res.retrieved_chunk_count == 0
    assert "insufficient_evidence" in res.answer
    assert tokens == 0  # 0 LLM calls/tokens consumed


def test_citation_guardrail_catches_invalid_citations(monkeypatch):
    # Mock embed_query and ChromaDB query to return a valid chunk from paper 'arxiv:1111.1111'
    monkeypatch.setattr("backend.app.nodes.analysis.embed_query", lambda text: [0.1] * 384)
    monkeypatch.setattr(
        chroma_store,
        "query",
        lambda q, n_results=5, where=None: {
            "documents": [["Transformer self-attention scales quadratically."]],
            "metadatas": [[{"paper_id": "arxiv:1111.1111"}]],
        },
    )

    # Mock call_analysis_llm to hallucinate invalid paper_id 'arxiv:9999.9999' on both primary and retry calls
    def mock_llm(prompt):
        import json
        hallucinated_json = json.dumps({
            "answer": "Self-attention complexity is quadratic [arxiv:9999.9999].",
            "citations": ["arxiv:9999.9999"],
            "contradictions": []
        })
        return hallucinated_json, 50

    monkeypatch.setattr("backend.app.nodes.analysis.call_analysis_llm", mock_llm)

    subq = {"id": "subq_1", "question": "What is transformer complexity?"}
    state = {"plan": {"sub_questions": [subq]}, "papers": [], "analysis": {}, "call_count": 0}

    res, tokens = analyze_single_subquestion(subq, state)

    assert res.low_confidence is True
    assert res.status == "low_confidence"
    assert "arxiv:9999.9999" not in res.citations  # Invalid citation stripped from verified list


def test_analysis_node_end_to_end_fan_out(monkeypatch):
    # Mock embed_query and ChromaDB query to return valid chunk
    monkeypatch.setattr("backend.app.nodes.analysis.embed_query", lambda text: [0.1] * 384)
    monkeypatch.setattr(
        chroma_store,
        "query",
        lambda q, n_results=5, where=None: {
            "documents": [["Chunk content for subquestion"]],
            "metadatas": [[{"paper_id": "arxiv:2506.06962v3"}]],
        },
    )

    subqs = [
        {"id": "subq_1", "question": "What are theoretical mechanisms?"},
        {"id": "subq_2", "question": "What are empirical benchmarks?"},
    ]
    state = {
        "plan": {"topic": "test topic", "sub_questions": subqs},
        "papers": [],
        "analysis": {},
        "call_count": 0,
        "token_count": 0,
    }

    result_state = analysis_node(state)

    assert "subq_1" in result_state["analysis"]
    assert "subq_2" in result_state["analysis"]
    assert result_state["analysis"]["subq_1"]["subq_id"] == "subq_1"
    assert result_state["analysis"]["subq_2"]["subq_id"] == "subq_2"
    assert result_state["call_count"] == 2


def test_analysis_filters_chroma_by_task_id(monkeypatch):
    captured_wheres = []
    monkeypatch.setattr("backend.app.nodes.analysis.embed_query", lambda text: [0.1] * 384)

    def mock_query(q, n_results=5, where=None):
        captured_wheres.append(where)
        return {
            "documents": [["Task-isolated chunk"]],
            "metadatas": [[{"paper_id": "arxiv:1234.5678", "task_id": where.get("task_id")}]],
        }

    monkeypatch.setattr(chroma_store, "query", mock_query)

    subq = {"id": "subq_1", "question": "How does isolation work?"}
    state = {
        "task_id": "task_isolated_99",
        "plan": {"sub_questions": [subq]},
        "papers": [],
        "analysis": {},
        "call_count": 0,
    }

    res, _ = analyze_single_subquestion(subq, state)
    assert captured_wheres == [{"task_id": "task_isolated_99"}]
    assert res.status == "success"

    # Verify default task_id fallback when absent from state
    captured_wheres.clear()
    state_no_task = {"plan": {"sub_questions": [subq]}, "papers": [], "analysis": {}, "call_count": 0}
    analyze_single_subquestion(subq, state_no_task)
    assert captured_wheres == [{"task_id": "default"}]


def test_analysis_bm25_fallback_when_embeddings_unavailable(monkeypatch):
    # Simulate fastembed unavailable -> embed_query returns []
    monkeypatch.setattr("backend.app.nodes.analysis.embed_query", lambda text: [])

    # Ensure chroma_store.query is NOT called in BM25 fallback mode
    def fail_if_called(*args, **kwargs):
        raise AssertionError("chroma_store.query should not be called when embed_query returns []")

    monkeypatch.setattr(chroma_store, "query", fail_if_called)

    subq = {"id": "subq_1", "question": "How does sparse attention reduce memory?"}
    state = {
        "plan": {"sub_questions": [subq]},
        "papers": [
            {
                "paper_id": "arxiv:1111.0001",
                "content_chunks": [
                    "Unrelated paper about protein folding and molecular dynamics.",
                    "Sparse attention reduces memory usage from quadratic to linear complexity.",
                ],
            }
        ],
        "analysis": {},
        "call_count": 0,
    }

    res, _ = analyze_single_subquestion(subq, state)
    assert res.status == "success"
    assert res.retrieved_chunk_count == 2
    assert "arxiv:1111.0001" in res.citations
