"""Pydantic schemas for Research Agent input, output, and paper metadata."""

from typing import List, Optional
from pydantic import BaseModel, Field


class Paper(BaseModel):
    """Represents an academic paper retrieved from ArXiv or Semantic Scholar."""

    paper_id: str = Field(
        ...,
        description="Unique identifier for the paper, e.g., 'arxiv:2312.12345'",
    )
    title: str = Field(
        ...,
        description="Title of the paper",
    )
    authors: List[str] = Field(
        default_factory=list,
        description="List of author names",
    )
    abstract: str = Field(
        ...,
        description="Paper summary/abstract text",
    )
    published_year: Optional[int] = Field(
        default=None,
        description="Publication year",
    )
    url: str = Field(
        ...,
        description="URL link to paper page or entry",
    )
    pdf_url: Optional[str] = Field(
        default=None,
        description="Direct URL link to paper PDF document",
    )
    source: str = Field(
        default="arxiv",
        description="Data source, e.g., 'arxiv' or 'semantic_scholar'",
    )
    subq_id: Optional[str] = Field(
        default=None,
        description="Sub-question ID that triggered retrieval of this paper",
    )
    content_chunks: Optional[List[str]] = Field(
        default=None,
        description="Extracted and split text content chunks from the paper",
    )
