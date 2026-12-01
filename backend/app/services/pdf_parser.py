# PDF Parsing & Text Chunking Service
"""PDF text extraction via pdfplumber with fast page capping and strict timeouts."""
import io
import logging
import requests
import pdfplumber

logger = logging.getLogger(__name__)

MAX_PDF_BYTES = 10 * 1024 * 1024  # 10 MB safety cap
CONNECT_TIMEOUT = 3
READ_TIMEOUT = 4
MAX_PAGES_TO_PARSE = 5  # Parse first 5 pages (intro, abstract, methodology) for 10x speedup


class PDFParseError(Exception):
    pass


def parse_pdf_from_url(pdf_url: str, max_bytes: int = MAX_PDF_BYTES, max_pages: int = MAX_PAGES_TO_PARSE) -> str:
    try:
        resp = requests.get(
            pdf_url,
            timeout=(CONNECT_TIMEOUT, READ_TIMEOUT),
            stream=True,
        )
        resp.raise_for_status()

        buf = io.BytesIO()
        downloaded = 0
        for chunk in resp.iter_content(chunk_size=16384):
            downloaded += len(chunk)
            if downloaded > max_bytes:
                break
            buf.write(chunk)

        buf.seek(0)
        return _extract_text(buf, max_pages=max_pages)

    except requests.RequestException as e:
        raise PDFParseError(f"Failed to download PDF from {pdf_url}: {e}") from e


def _extract_text(pdf_bytes: io.BytesIO, max_pages: int = MAX_PAGES_TO_PARSE) -> str:
    try:
        text_parts = []
        with pdfplumber.open(pdf_bytes) as pdf:
            for page in pdf.pages[:max_pages]:
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)
        full_text = "\n".join(text_parts).strip()
        if not full_text:
            raise PDFParseError("PDF parsed but contained no extractable text.")
        return full_text
    except PDFParseError:
        raise
    except Exception as e:
        raise PDFParseError(f"pdfplumber failed to parse PDF: {e}") from e