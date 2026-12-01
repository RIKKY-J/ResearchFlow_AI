"""
Research Agent node. Zero LLM calls by design — pure retrieval/parsing/embedding.
Populates state["papers"] matching backend/app/schemas/research.py::Paper.
Handles both ArXiv search and Semantic Scholar fallback based on state["routing_decision"].
Non-fatal failures (0-result queries, unparseable PDFs) go to state["errors"], never raised.
"""
import logging
from typing import Dict, Any, List
from backend.app.state import ResearchState, record_node_metrics
from backend.app.schemas.research import Paper
from backend.app.services.arxiv_client import search_arxiv, ArxivClientError
from backend.app.services.semantic_scholar_client import search_semantic_scholar, SemanticScholarClientError
from backend.app.services.pdf_parser import parse_pdf_from_url, PDFParseError
from backend.app.services.embeddings import chunk_text, embed_chunks
from backend.app.services import chroma_store

logger = logging.getLogger(__name__)

CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
MAX_TOTAL_PAPERS = 4  # Fast execution cap


def research_node(state: ResearchState) -> Dict[str, Any]:
    plan = state.get("plan")
    if not plan or not plan.get("sub_questions"):
        return {"errors": state.get("errors", []) + ["research_node: no plan/sub_questions in state"]}

    errors: List[str] = list(state.get("errors", []))
    existing_papers = list(state.get("papers", []))
    existing_paper_ids = {p.get("paper_id") for p in existing_papers}
    task_id = state.get("task_id") or "default"

    routing = state.get("routing_decision") or {}
    route = routing.get("route")

    # Determine retrieval mode
    use_s2 = (route == "research_alt_source")
    is_broaden = (route == "research_broaden")
    failing_subqs = set(routing.get("failing_subqs") or [])
    target_subqs = (
        [sq for sq in plan["sub_questions"] if sq["id"] in failing_subqs]
        if failing_subqs
        else plan["sub_questions"]
    )
    max_results = 3 if (is_broaden or use_s2) else 1

    logger.info(
        f"[research_node] Running retrieval | Mode: {'SemanticScholar' if use_s2 else ('ArXiv-Broadened' if is_broaden else 'ArXiv-Standard')} "
        f"| SubQs: {len(target_subqs)} | max_results={max_results}"
    )

    papers_by_id: Dict[str, Dict[str, Any]] = {}

    for subq in target_subqs:
        if len(papers_by_id) >= MAX_TOTAL_PAPERS:
            break

        subq_id = subq["id"]
        search_queries = subq["search_queries"][:2]  # Max 2 queries per subquestion

        for query in search_queries:
            if len(papers_by_id) >= MAX_TOTAL_PAPERS:
                break

            effective_query = " ".join(query.split()[:3]) if is_broaden and len(query.split()) > 3 else query

            results = []
            if use_s2:
                try:
                    results = search_semantic_scholar(effective_query, max_results=max_results)
                except SemanticScholarClientError as e:
                    errors.append(f"[research_node] S2 query failed | subq={subq_id} query='{effective_query}' | {e}")
                    continue
            else:
                try:
                    results = search_arxiv(effective_query, max_results=max_results)
                except ArxivClientError as e:
                    errors.append(f"[research_node] ArXiv query failed | subq={subq_id} query='{effective_query}' | {e}")
                    continue

            if not results:
                errors.append(f"[research_node] 0 results | subq={subq_id} query='{effective_query}'")
                continue

            for raw_paper in results:
                paper_id = raw_paper["paper_id"]
                if paper_id in existing_paper_ids:
                    continue

                if paper_id in papers_by_id:
                    papers_by_id[paper_id]["subq_id"] = papers_by_id[paper_id]["subq_id"] or subq_id
                    continue

                raw_paper["subq_id"] = subq_id
                raw_paper["content_chunks"] = None
                papers_by_id[paper_id] = raw_paper

    # --- Fast PDF parse + chunk + embed + store ---
    processed_papers = []
    for paper_id, paper in papers_by_id.items():
        pdf_url = paper.get("pdf_url")
        chunks = []

        if pdf_url:
            try:
                full_text = parse_pdf_from_url(pdf_url, max_pages=3)
                chunks = chunk_text(full_text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
            except PDFParseError as e:
                logger.info(f"[research_node] Fast fallback to abstract for {paper_id}: {e}")

        if not chunks:
            abstract = paper.get("abstract", "")
            if abstract:
                chunks = chunk_text(abstract, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)

        if chunks:
            embeddings = embed_chunks(chunks)
            if embeddings:
                chroma_store.upsert_chunks(
                    paper_id,
                    chunks,
                    embeddings,
                    subq_id=paper.get("subq_id"),
                    task_id=task_id,
                )
            paper["content_chunks"] = chunks

        processed_papers.append(paper)

    validated_papers = []
    for p in processed_papers:
        try:
            validated_papers.append(Paper(**p).model_dump())
        except Exception as e:
            errors.append(f"[research_node] Paper schema validation failed | paper={p.get('paper_id')} | {e}")

    return {
        "papers": existing_papers + validated_papers,
        "errors": errors,
        "call_count": state.get("call_count", 0),
        "node_metrics": record_node_metrics(state, "research", tokens=0, calls=0),
    }
