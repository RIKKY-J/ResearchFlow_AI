# Retrieval Evaluation Script (Precision@K)
"""
Precision@5 eval: default chunking (500/50) vs variant (300/0), plus a naive BM25 baseline.
Run standalone: python -m backend.eval.retrieval_eval
"""
import json
import logging
from typing import List, Dict, Any
from rank_bm25 import BM25Okapi

from backend.app.services.arxiv_client import search_arxiv
from backend.app.services.pdf_parser import parse_pdf_from_url
from backend.app.services.embeddings import chunk_text, embed_chunks, embed_query
from backend.app.services import chroma_store

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

GOLD_PATH = "backend/eval/retrieval_gold.json"
CONFIGS = [
    {"name": "500_50", "chunk_size": 500, "overlap": 50},
    {"name": "300_0", "chunk_size": 300, "overlap": 0},
]


def load_gold() -> List[Dict[str, Any]]:
    with open(GOLD_PATH) as f:
        return json.load(f)


def build_index_for_config(gold: List[Dict[str, Any]], chunk_size: int, overlap: int):
    """Rebuilds Chroma collection fresh for this config so results aren't contaminated by other configs."""
    chroma_store.reset_collection()
    seen_paper_ids = {g["expected_paper_id"] for g in gold}
    all_chunks_flat = []  # for BM25 baseline (paper_id, chunk_text) pairs
    for paper_id in seen_paper_ids:
        # NOTE: assumes gold papers are re-fetchable by ArXiv ID; adjust if you cache raw text instead
        short_id = paper_id.replace("arxiv:", "")
        try:
            results = search_arxiv(f"id:{short_id}", max_results=1)
            if not results:
                logger.warning(f"could not refetch {paper_id} for eval")
                continue
            text = parse_pdf_from_url(results[0]["pdf_url"])
        except Exception as e:
            logger.warning(f"skipping {paper_id}: {e}")
            continue

        chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
        embeddings = embed_chunks(chunks)
        chroma_store.upsert_chunks(paper_id, chunks, embeddings)
        all_chunks_flat.extend([(paper_id, c) for c in chunks])

    return all_chunks_flat


def precision_at_5_dense(gold: List[Dict[str, Any]]) -> float:
    hits = 0
    for item in gold:
        q_emb = embed_query(item["question"])
        result = chroma_store.query(q_emb, n_results=5)
        retrieved_ids = [m["paper_id"] for m in result["metadatas"][0]]
        if item["expected_paper_id"] in retrieved_ids:
            hits += 1
    return hits / len(gold)


def precision_at_5_bm25(gold: List[Dict[str, Any]], flat_chunks: List[tuple]) -> float:
    corpus = [c for _, c in flat_chunks]
    tokenized = [c.lower().split() for c in corpus]
    bm25 = BM25Okapi(tokenized)
    hits = 0
    for item in gold:
        scores = bm25.get_scores(item["question"].lower().split())
        top5_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:5]
        retrieved_ids = [flat_chunks[i][0] for i in top5_idx]
        if item["expected_paper_id"] in retrieved_ids:
            hits += 1
    return hits / len(gold)


def run_eval():
    gold = load_gold()
    report = {}

    for cfg in CONFIGS:
        logger.info(f"Building index for config: {cfg['name']}")
        flat_chunks = build_index_for_config(gold, cfg["chunk_size"], cfg["overlap"])
        dense_p5 = precision_at_5_dense(gold)
        bm25_p5 = precision_at_5_bm25(gold, flat_chunks) if flat_chunks else None
        report[cfg["name"]] = {"dense_precision@5": dense_p5, "bm25_precision@5": bm25_p5}
        logger.info(f"{cfg['name']}: dense={dense_p5:.3f} bm25={bm25_p5}")

    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run_eval()
