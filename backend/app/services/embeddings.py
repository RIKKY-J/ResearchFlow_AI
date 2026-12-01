# Embedding Model Service
"""Chunking + lightweight ONNX embedding generation via fastembed with BM25 lexical fallback."""
import os
import logging
import threading
from typing import List, Dict, Any, Tuple
import tiktoken

logger = logging.getLogger(__name__)

EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "BAAI/bge-small-en-v1.5")
_encoder = tiktoken.get_encoding("cl100k_base")
_model = None
_model_load_failed = False
_model_lock = threading.Lock()


def get_model():
    """Lazily load and cache the ONNX fastembed TextEmbedding model, or return None if unavailable."""
    global _model, _model_load_failed
    if _model is not None or _model_load_failed:
        return _model
    with _model_lock:
        if _model is not None or _model_load_failed:
            return _model
        try:
            from fastembed import TextEmbedding

            _model = TextEmbedding(model_name=EMBEDDING_MODEL_NAME)
            logger.info(f"Loaded fastembed TextEmbedding model: {EMBEDDING_MODEL_NAME}")
        except Exception as e:
            logger.warning(
                f"Could not load fastembed model ({e}). Falling back to BM25Okapi lexical scoring."
            )
            _model_load_failed = True
            _model = None
    return _model


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    """Token-based sliding-window chunking."""
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    tokens = _encoder.encode(text)
    chunks = []
    start = 0
    while start < len(tokens):
        end = start + chunk_size
        chunk_tokens = tokens[start:end]
        chunks.append(_encoder.decode(chunk_tokens))
        if end >= len(tokens):
            break
        start = end - overlap
    return chunks


def embed_chunks(chunks: List[str]) -> List[List[float]]:
    """Embed document chunks via fastembed, returning [] if dense embeddings are unavailable."""
    if not chunks:
        return []
    model = get_model()
    if model is None:
        return []
    return [vec.tolist() for vec in model.embed(chunks)]


def embed_query(text: str) -> List[float]:
    """Embed a query string via fastembed, returning [] if dense embeddings are unavailable."""
    if not text:
        return []
    model = get_model()
    if model is None:
        return []
    if hasattr(model, "query_embed"):
        return next(iter(model.query_embed(text))).tolist()
    return next(iter(model.embed([text]))).tolist()


def bm25_search_chunks(
    query: str, papers: List[Dict[str, Any]], top_k: int = 5
) -> List[Tuple[str, str]]:
    """Rank paper chunks with BM25Okapi lexical scoring when dense embeddings are unavailable."""
    flat_chunks: List[Tuple[str, str]] = []
    for paper in papers or []:
        paper_id = paper.get("paper_id")
        if not paper_id:
            continue
        chunks = paper.get("content_chunks") or []
        if not chunks and paper.get("abstract"):
            chunks = [paper["abstract"]]
        for chunk in chunks:
            if chunk:
                flat_chunks.append((paper_id, chunk))

    if not flat_chunks:
        return []

    from rank_bm25 import BM25Okapi

    tokenized_corpus = [chunk.lower().split() for _, chunk in flat_chunks]
    bm25 = BM25Okapi(tokenized_corpus)
    tokenized_query = query.lower().split()
    if not tokenized_query:
        return flat_chunks[:top_k]

    scores = bm25.get_scores(tokenized_query)
    ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
    return [flat_chunks[i] for i in ranked_indices]
