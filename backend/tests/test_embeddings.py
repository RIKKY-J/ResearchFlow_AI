"""Unit tests for embeddings service (fastembed + BM25 fallback) and ChromaDB task isolation."""

from backend.app.services import embeddings, chroma_store


def test_embeddings_unavailable_returns_empty_without_hash_fallback(monkeypatch):
    monkeypatch.setattr(embeddings, "get_model", lambda: None)

    assert embeddings.embed_chunks(["chunk one", "chunk two"]) == []
    assert embeddings.embed_query("test query") == []


def test_bm25_search_chunks_ranks_relevant_chunk_first():
    papers = [
        {
            "paper_id": "arxiv:1111.1111",
            "content_chunks": [
                "Protein folding simulation with molecular dynamics.",
                "ONNX runtime fastembed reduces memory below 150 MB.",
            ],
        },
        {
            "paper_id": "arxiv:2222.2222",
            "abstract": "Graph neural networks on citation networks.",
        },
    ]

    hits = embeddings.bm25_search_chunks("ONNX fastembed memory", papers, top_k=2)
    assert len(hits) == 2
    assert hits[0][0] == "arxiv:1111.1111"
    assert "fastembed" in hits[0][1]


def test_chroma_store_isolates_chunks_by_task_id(tmp_path, monkeypatch):
    monkeypatch.setattr(chroma_store, "CHROMA_PATH", str(tmp_path / "chroma"))
    monkeypatch.setattr(chroma_store, "_client", None)
    chroma_store.reset_collection()

    vec_a = [1.0, 0.0, 0.0]
    vec_b = [0.0, 1.0, 0.0]

    chroma_store.upsert_chunks("arxiv:shared_paper", ["Task A chunk"], [vec_a], subq_id="subq_1", task_id="task_A")
    chroma_store.upsert_chunks("arxiv:shared_paper", ["Task B chunk"], [vec_b], subq_id="subq_1", task_id="task_B")

    res_a = chroma_store.query(vec_a, n_results=5, where={"task_id": "task_A"})
    res_b = chroma_store.query(vec_a, n_results=5, where={"task_id": "task_B"})
    res_missing = chroma_store.query(vec_a, n_results=5, where={"task_id": "task_missing"})

    assert res_a["documents"][0] == ["Task A chunk"]
    assert res_a["metadatas"][0][0]["task_id"] == "task_A"
    assert res_b["documents"][0] == ["Task B chunk"]
    assert res_b["metadatas"][0][0]["task_id"] == "task_B"
    assert res_missing["documents"][0] == []
