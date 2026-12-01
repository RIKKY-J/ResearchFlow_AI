"""Interactive helper: search ArXiv, parse, chunk, print numbered chunks so you can pick
the correct chunk_id/text to hand-write a gold Q&A pair against. Not part of the pipeline —
a one-off authoring tool."""
from backend.app.services.arxiv_client import search_arxiv
from backend.app.services.pdf_parser import parse_pdf_from_url
from backend.app.services.embeddings import chunk_text

def inspect(query: str, max_results: int = 3):
    results = search_arxiv(query, max_results=max_results)
    for r in results:
        print(f"\n=== {r['paper_id']} — {r['title']} ===")
        try:
            text = parse_pdf_from_url(r["pdf_url"])
            chunks = chunk_text(text, 500, 50)
            for i, c in enumerate(chunks[:5]):  # preview first 5 chunks
                print(f"--chunk {i}--\n{c[:300]}...\n")
        except Exception as e:
            print(f"parse failed: {e}")

if __name__ == "__main__":
    inspect("retrieval augmented generation hallucination")