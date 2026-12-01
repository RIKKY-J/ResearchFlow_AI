# ArXiv API Client Service
"""ArXiv API client with fast page sizing and low latency."""
import time
import logging
from typing import List, Dict, Any
import arxiv

logger = logging.getLogger(__name__)

ARXIV_RATE_LIMIT_SECONDS = 0.5


class ArxivClientError(Exception):
    """Raised on network/API failure."""
    pass


def search_arxiv(query: str, max_results: int = 2) -> List[Dict[str, Any]]:
    """
    Query ArXiv for a single search string.
    Returns [] on zero results.
    """
    try:
        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.Relevance,
        )
        client = arxiv.Client(page_size=max_results, delay_seconds=0.5)
        results = []
        for r in client.results(search):
            results.append({
                "paper_id": f"arxiv:{r.get_short_id()}",
                "title": r.title.strip(),
                "authors": [a.name for a in r.authors],
                "abstract": r.summary.strip().replace("\n", " "),
                "published_year": r.published.year if r.published else None,
                "url": r.entry_id,
                "pdf_url": r.pdf_url,
                "source": "arxiv",
            })
            if len(results) >= max_results:
                break
        time.sleep(ARXIV_RATE_LIMIT_SECONDS)
        return results
    except Exception as e:
        raise ArxivClientError(f"ArXiv query failed for '{query}': {e}") from e


def search_arxiv_multi(queries: List[str], max_results_per_query: int = 2) -> List[Dict[str, Any]]:
    """Run multiple search queries."""
    all_results = []
    for q in queries:
        all_results.extend(search_arxiv(q, max_results=max_results_per_query))
    return all_results
