# ChromaDB Vector Store Service
"""Persistent ChromaDB wrapper with automatic error recovery and clean HNSW reset."""
import os
import logging
import threading
from typing import List, Dict, Any
import chromadb

logger = logging.getLogger(__name__)

CHROMA_PATH = os.getenv("CHROMA_PATH", "backend/data/chroma")
COLLECTION_NAME = "paper_chunks"

_client = None
_client_lock = threading.Lock()


def get_client(force_new: bool = False):
    global _client
    with _client_lock:
        if _client is None or force_new:
            os.makedirs(CHROMA_PATH, exist_ok=True)
            _client = chromadb.PersistentClient(path=CHROMA_PATH)
        return _client


def get_collection(force_new: bool = False):
    client = get_client(force_new=force_new)
    try:
        return client.get_or_create_collection(name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"})
    except Exception as e:
        logger.warning(f"[chroma_store] Collection access error: {e}. Re-initializing collection...")
        return reset_collection()


def upsert_chunks(
    paper_id: str,
    chunks: List[str],
    embeddings: List[List[float]],
    subq_id: str = None,
    task_id: str = "default",
):
    if not chunks or not embeddings:
        return
    effective_task_id = task_id or "default"
    ids = [f"{effective_task_id}::{paper_id}::chunk_{i}" for i in range(len(chunks))]
    metadatas = [
        {
            "paper_id": paper_id,
            "chunk_index": i,
            "subq_id": subq_id or "",
            "task_id": effective_task_id,
        }
        for i in range(len(chunks))
    ]

    try:
        collection = get_collection()
        collection.upsert(ids=ids, embeddings=embeddings, documents=chunks, metadatas=metadatas)
    except Exception as e:
        logger.error(f"[chroma_store] Upsert error: {e}. Resetting collection and retrying...")
        try:
            collection = reset_collection()
            collection.upsert(ids=ids, embeddings=embeddings, documents=chunks, metadatas=metadatas)
        except Exception as retry_err:
            logger.error(f"[chroma_store] Retry upsert failed: {retry_err}")


def _empty_query_result() -> Dict[str, Any]:
    return {"documents": [[]], "metadatas": [[]], "distances": [[]]}


def query(query_embedding: List[float], n_results: int = 5, where: Dict[str, Any] = None):
    if not query_embedding:
        return _empty_query_result()
    try:
        collection = get_collection()
        total_count = collection.count()
        if total_count == 0:
            return _empty_query_result()
        if where:
            matched_count = len(collection.get(where=where, include=[]).get("ids", []))
            if matched_count == 0:
                return _empty_query_result()
            effective_n = min(n_results, matched_count)
        else:
            effective_n = min(n_results, total_count)
        return collection.query(query_embeddings=[query_embedding], n_results=effective_n, where=where)
    except Exception as e:
        logger.error(f"[chroma_store] Query error: {e}. Resetting collection...")
        collection = reset_collection()
        try:
            total_count = collection.count()
            if total_count == 0:
                return _empty_query_result()
            return collection.query(query_embeddings=[query_embedding], n_results=min(n_results, total_count), where=where)
        except Exception:
            return _empty_query_result()


def reset_collection():
    """Wipe and rebuild collection on index compaction errors."""
    client = get_client(force_new=True)
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    return client.get_or_create_collection(name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"})
