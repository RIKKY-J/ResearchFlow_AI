# Semantic Scholar API Client Service
"""Semantic Scholar client. Built now, wired into Router's alt_source path in a later week."""
import os
import time
import logging
from typing import List, Dict, Any
import requests

logger = logging.getLogger(__name__)

BASE_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
S2_API_KEY = os.getenv("S2_API_KEY")  # optional
MAX_RETRIES = 3
BACKOFF_BASE_SECONDS = 2.0


class SemanticScholarClientError(Exception):
    pass


def search_semantic_scholar(query: str, max_results: int = 5) -> List[Dict[str, Any]]:
    headers = {"x-api-key": S2_API_KEY} if S2_API_KEY else {}
    params = {
        "query": query,
        "limit": max_results,
        "fields": "title,abstract,authors,externalIds,url,year,openAccessPdf",
    }

    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.get(BASE_URL, params=params, headers=headers, timeout=10)
            if resp.status_code == 429:
                wait = BACKOFF_BASE_SECONDS * (2 ** attempt)
                logger.warning(f"S2 rate-limited, backing off {wait}s (attempt {attempt+1})")
                time.sleep(wait)
                continue
            resp.raise_for_status()
            data = resp.json().get("data", [])
            return [
                {
                    "paper_id": f"s2:{p.get('paperId')}",
                    "title": (p.get("title") or "").strip(),
                    "authors": [a.get("name") for a in p.get("authors", [])],
                    "abstract": (p.get("abstract") or "").strip(),
                    "published_year": p.get("year"),
                    "url": p.get("url"),
                    "pdf_url": (p.get("openAccessPdf") or {}).get("url"),
                    "source": "semantic_scholar",
                }
                for p in data
            ]
        except requests.RequestException as e:
            if attempt == MAX_RETRIES - 1:
                raise SemanticScholarClientError(f"S2 query failed for '{query}': {e}") from e
            time.sleep(BACKOFF_BASE_SECONDS * (2 ** attempt))

    raise SemanticScholarClientError(f"S2 query exhausted retries (rate-limited) for '{query}'")