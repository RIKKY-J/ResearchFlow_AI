"""Pydantic schemas for Sub-Question Analysis output."""

from typing import List, Optional
from pydantic import BaseModel, Field


class SubQuestionAnalysis(BaseModel):
    """Result of analyzing a single sub-question against retrieved paper chunks."""

    subq_id: str = Field(
        ...,
        description="Unique identifier of the sub-question analyzed (e.g. 'subq_1')",
    )
    question: str = Field(
        ...,
        description="The sub-question text",
    )
    answer: str = Field(
        ...,
        description="Synthesized answer or insufficient evidence message",
    )
    citations: List[str] = Field(
        default_factory=list,
        description="List of verified paper IDs cited in the answer (e.g. ['arxiv:2506.06962v3'])",
    )
    contradictions: List[str] = Field(
        default_factory=list,
        description="Internal contradictions or discrepancies identified within evidence for this sub-question",
    )
    status: str = Field(
        default="success",
        description="Status of analysis: 'success', 'insufficient_evidence', 'low_confidence', or 'error'",
    )
    failure_reason: Optional[str] = Field(
        default=None,
        description="Diagnosed failure cause e.g. 'zero_chunks_found', 'query_too_narrow', 'wrong_topical_angle', 'sources_too_theoretical'",
    )
    low_confidence: bool = Field(
        default=False,
        description="True if citation membership guardrail flagged invalid citations after retry",
    )
    retrieved_chunk_count: int = Field(
        default=0,
        description="Number of vector chunks retrieved from ChromaDB for this sub-question",
    )
