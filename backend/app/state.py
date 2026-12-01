"""Shared Application State definition for ResearchFlow-AI.

This schema models the full LangGraph state for v2 architecture, tracking research topic,
planner output, fetched papers, routing decisions, parallel sub-question analyses,
cross-question conflicts, LLM budget metrics (call & token count), critic reviews, and final reports.
"""

from typing import TypedDict, List, Dict, Any, Optional


class ResearchState(TypedDict, total=False):
    """LangGraph TypedDict state carrying data through the research workflow nodes."""

    task_id: str
    """Unique identifier for the research task/session."""

    topic: str
    """The main user-provided research topic or query."""

    plan: Optional[Dict[str, Any]]
    """The generated plan, containing sub-questions and search queries."""

    papers: List[Dict[str, Any]]
    """List of retrieved paper objects with metadata and content snippets."""

    routing_decision: Optional[Dict[str, Any]]
    """Routing decision metadata determined by the Router node."""

    analysis: Dict[str, Any]
    """Sub-question analysis mapping keyed by sub-question ID or text."""

    cross_subq_conflicts: List[Dict[str, Any]]
    """Detected conflicts or inconsistencies across sub-question findings."""

    subq_retry_counts: Dict[str, int]
    """Retry count map per sub-question ID (max 2 retries per sub-question)."""

    call_count: int
    """Total LLM API calls executed across the graph execution."""

    token_count: int
    """Total estimated or reported LLM tokens consumed."""

    max_call_budget: int
    """Maximum allowed LLM calls before budget-aware stopping is enforced."""

    critic_retry_count: int
    """Revision attempt count for Report Agent driven by Critic Feedback (max 1 retry)."""

    errors: List[str]
    """List of error messages accumulated during node execution."""

    critic_review: Optional[Dict[str, Any]]
    """Feedback and quality assessment produced by the Critic node."""

    report: Optional[Dict[str, Any]]
    """Final synthesized research report artifact."""

    node_metrics: Dict[str, Dict[str, int]]
    """Per-node telemetry mapping node name -> {'tokens': int, 'calls': int}."""


def record_node_metrics(
    state: ResearchState,
    node_name: str,
    tokens: int = 0,
    calls: int = 0,
) -> Dict[str, Dict[str, int]]:
    """Return an updated copy of state['node_metrics'] accumulating tokens and calls for node_name."""
    metrics: Dict[str, Dict[str, int]] = {
        k: dict(v) for k, v in (state.get("node_metrics") or {}).items()
    }
    existing = metrics.get(node_name, {"tokens": 0, "calls": 0})
    metrics[node_name] = {
        "tokens": existing.get("tokens", 0) + tokens,
        "calls": existing.get("calls", 0) + calls,
    }
    return metrics
