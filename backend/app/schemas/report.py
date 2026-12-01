"""Pydantic schemas for Report Agent output."""

from typing import List, Optional
from pydantic import BaseModel, Field


class ResearchReport(BaseModel):
    """Publication-grade academic research report synthesized by Report Agent."""

    title: str = Field(
        ...,
        description="Title of the research report",
    )
    executive_summary: str = Field(
        ...,
        description="High-level executive summary synthesizing key takeaways",
    )
    key_findings: List[str] = Field(
        default_factory=list,
        description="Logically ordered key findings across all sub-questions",
    )
    methodology_comparison: str = Field(
        default="",
        description="Comparative analysis of methodologies across literature",
    )
    disagreements_in_literature: str = Field(
        default="",
        description="Explicit section highlighting literature contradictions and trade-offs",
    )
    research_gaps: List[str] = Field(
        default_factory=list,
        description="Identified open research gaps and unaddressed questions",
    )
    future_directions: List[str] = Field(
        default_factory=list,
        description="Promising future research directions",
    )
    unverified_citations: List[str] = Field(
        default_factory=list,
        description="Paper IDs flagged by Report Citation-Integrity Guardrail not present in verified analysis",
    )
    citations: List[str] = Field(
        default_factory=list,
        description="List of verified paper IDs cited in the report",
    )
    confidence_flags: List[str] = Field(
        default_factory=list,
        description="Visible warnings for low-confidence or insufficient-evidence sub-questions",
    )
