import requests_mock
import pytest
from backend.app.services.semantic_scholar_client import search_semantic_scholar, SemanticScholarClientError

def test_s2_retries_then_raises_on_persistent_429():
    with requests_mock.Mocker() as m:
        m.get("https://api.semanticscholar.org/graph/v1/paper/search", status_code=429)
        with pytest.raises(SemanticScholarClientError):
            search_semantic_scholar("test query", max_results=3)

def test_s2_returns_results_on_success():
    with requests_mock.Mocker() as m:
        m.get(
            "https://api.semanticscholar.org/graph/v1/paper/search",
            json={"data": [{
                "paperId": "abc123",
                "title": "Test Paper",
                "authors": [{"name": "A. Author"}],
                "abstract": "An abstract.",
                "year": 2023,
                "url": "https://example.com",
                "openAccessPdf": {"url": "https://example.com/paper.pdf"},
            }]},
        )
        results = search_semantic_scholar("test query", max_results=3)
        assert len(results) == 1
        assert results[0]["paper_id"] == "s2:abc123"