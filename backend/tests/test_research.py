import pytest
from backend.app.nodes.research import research_node
import requests_mock
from backend.app.services.pdf_parser import parse_pdf_from_url, PDFParseError

def make_state(sub_questions):
    return {
        "plan": {"topic": "test", "sub_questions": sub_questions},
        "papers": [],
        "errors": [],
        "call_count": 0,
    }

def test_zero_results_logged_not_fatal():
    state = make_state([{"id": "subq_1", "search_queries": ["asdkjaslkdjalksdj_nonsense_query_xyz"], "max_papers_per_query": 3}])
    result = research_node(state)
    assert any("0 results" in e for e in result["errors"])

def test_dedup_by_arxiv_id():
    state = make_state([{"id": "subq_1", "search_queries": ["transformer attention", "transformer attention"], "max_papers_per_query": 2}])
    result = research_node(state)
    ids = [p["paper_id"] for p in result["papers"]]
    assert len(ids) == len(set(ids))

def test_no_llm_calls():
    state = make_state([{"id": "subq_1", "search_queries": ["retrieval augmented generation"], "max_papers_per_query": 2}])
    result = research_node(state)
    assert result["call_count"] == state["call_count"]
    
def test_corrupted_pdf_raises():
    with requests_mock.Mocker() as m:
        m.get("https://fake.test/broken.pdf", content=b"not a real pdf, just garbage bytes")
        with pytest.raises(PDFParseError):
            parse_pdf_from_url("https://fake.test/broken.pdf")


def test_targeted_retry_fetches_only_failing_subqs_with_max_results_3(monkeypatch):
    arxiv_calls = []
    s2_calls = []
    upsert_calls = []

    def mock_arxiv(query, max_results=2):
        arxiv_calls.append((query, max_results))
        return [
            {
                "paper_id": f"arxiv:test_{len(arxiv_calls)}",
                "title": "Test Paper",
                "authors": ["Author A"],
                "abstract": "Detailed empirical study on transformers.",
                "published_year": 2024,
                "url": "https://arxiv.org/abs/2401.00001",
                "pdf_url": None,
                "source": "arxiv",
            }
        ]

    def mock_s2(query, max_results=5):
        s2_calls.append((query, max_results))
        return [
            {
                "paper_id": f"s2:test_{len(s2_calls)}",
                "title": "S2 Paper",
                "authors": ["Author B"],
                "abstract": "Semantic scholar empirical benchmark.",
                "published_year": 2024,
                "url": "https://semanticscholar.org/paper/1",
                "pdf_url": None,
                "source": "semantic_scholar",
            }
        ]

    monkeypatch.setattr("backend.app.nodes.research.search_arxiv", mock_arxiv)
    monkeypatch.setattr("backend.app.nodes.research.search_semantic_scholar", mock_s2)
    monkeypatch.setattr("backend.app.nodes.research.embed_chunks", lambda chunks: [[0.1] * 384 for _ in chunks])
    monkeypatch.setattr(
        "backend.app.nodes.research.chroma_store.upsert_chunks",
        lambda paper_id, chunks, embeddings, subq_id=None, task_id="default": upsert_calls.append(
            {"paper_id": paper_id, "subq_id": subq_id, "task_id": task_id}
        ),
    )

    subqs = [
        {"id": "subq_1", "search_queries": ["query one"], "max_papers_per_query": 3},
        {"id": "subq_2", "search_queries": ["very specific narrow query two"], "max_papers_per_query": 3},
    ]

    # 1. Broaden retry targeting only subq_2
    state_broaden = {
        "task_id": "task_retry_1",
        "plan": {"topic": "test", "sub_questions": subqs},
        "papers": [],
        "errors": [],
        "call_count": 0,
        "routing_decision": {"route": "research_broaden", "failing_subqs": ["subq_2"]},
    }
    res_broaden = research_node(state_broaden)
    assert len(arxiv_calls) == 1
    assert arxiv_calls[0][1] == 3
    assert arxiv_calls[0][0] == "very specific narrow"
    assert res_broaden["papers"][0]["subq_id"] == "subq_2"
    assert upsert_calls[0]["task_id"] == "task_retry_1"

    # 2. Alt source retry targeting only subq_1
    arxiv_calls.clear()
    upsert_calls.clear()
    state_s2 = {
        "task_id": "task_retry_2",
        "plan": {"topic": "test", "sub_questions": subqs},
        "papers": [],
        "errors": [],
        "call_count": 0,
        "routing_decision": {"route": "research_alt_source", "failing_subqs": ["subq_1"]},
    }
    res_s2 = research_node(state_s2)
    assert len(arxiv_calls) == 0
    assert len(s2_calls) == 1
    assert s2_calls[0] == ("query one", 3)
    assert res_s2["papers"][0]["subq_id"] == "subq_1"
    assert upsert_calls[0]["task_id"] == "task_retry_2"