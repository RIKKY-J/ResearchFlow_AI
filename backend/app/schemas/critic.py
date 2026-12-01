"""Pydantic schemas for Critic Node review output."""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field


class CriticReview(BaseModel):
    """Quality review produced by Critic Node auditing draft report against evidence."""

    status: str = Field(
        ...,
        description="Critic decision: 'ship', 'revise', or 'ship_with_flags'",
    )
    feedback: str = Field(
        ...,
        description="Detailed review feedback explaining decision",
    )
    confidence_mismatches: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="List of detected confidence mismatches where prose overstates underlying evidence certainty",
    )
    flagged_sections: List[str] = Field(
        default_factory=list,
        description="List of report sections flagged for quality or grounding issues",
    )
