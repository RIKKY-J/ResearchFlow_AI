"""Pydantic schemas for Merge Agent cross-subquestion reconciliation and conflict detection."""

from typing import List, Optional
from pydantic import BaseModel, Field


class CrossSubQuestionConflict(BaseModel):
    """Represents a contradiction or inconsistency identified across different sub-questions."""

    subq_a: str = Field(
        ...,
        description="First sub-question ID involved in conflict (e.g. 'subq_1')",
    )
    subq_b: str = Field(
        ...,
        description="Second sub-question ID involved in conflict (e.g. 'subq_2')",
    )
    conflict_summary: str = Field(
        ...,
        description="Explicit description of the contradiction or discrepancy",
    )
    evidence_a: str = Field(
        default="",
        description="Claim or citation evidence snippet from sub-question A",
    )
    evidence_b: str = Field(
        default="",
        description="Claim or citation evidence snippet from sub-question B",
    )


class MergeResult(BaseModel):
    """Output container for Merge/Reconcile agent."""

    cross_subq_conflicts: List[CrossSubQuestionConflict] = Field(
        default_factory=list,
        description="List of detected contradictions across sub-questions",
    )
    needs_retry_subqs: List[str] = Field(
        default_factory=list,
        description="List of sub-question IDs requiring a strategic research retry",
    )
    merged_summary: str = Field(
        default="",
        description="High-level synthesis across all sub-question evidence",
    )
