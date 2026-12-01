"""LangGraph workflow definition for ResearchFlow-AI.

Registers Planner, Research, Router, Analysis, Merge, Report, and Critic nodes.
Configures conditional routing loops:
- Planner -> Research -> Router -> (Conditional Route) -> Analysis -> Merge -> (Conditional Retry Loop) -> Router OR Report
- Report -> Critic -> (Conditional Revision Loop max 1 retry) -> Report OR END
"""

import logging
from langgraph.graph import StateGraph, END
from backend.app.state import ResearchState
from backend.app.nodes.planner import planner_node
from backend.app.nodes.router import router_node
from backend.app.nodes.research import research_node
from backend.app.nodes.analysis import analysis_node
from backend.app.nodes.merge import merge_node
from backend.app.nodes.critic import critic_node
from backend.app.nodes.report import report_node

logger = logging.getLogger("researchflow.graph")


def route_next_step(state: ResearchState) -> str:
    """Read router decision from state to determine next graph node."""
    routing = state.get("routing_decision") or {}
    route = routing.get("route", "proceed_to_analysis")

    if route == "proceed_to_analysis":
        return "analysis"
    elif route in ("research_broaden", "research_alt_source"):
        return "research"
    else:
        return "report"


def route_after_merge(state: ResearchState) -> str:
    """
    Decide whether to loop back to router for strategic sub-question retry,
    or proceed to Report synthesis.
    """
    analysis_dict = state.get("analysis") or {}
    retry_counts = state.get("subq_retry_counts") or {}
    call_count = state.get("call_count", 0)
    max_budget = state.get("max_call_budget") or 12

    # 1. Budget-aware stopping check
    if call_count >= max_budget:
        logger.info(f"[Graph Loop] Budget limit reached ({call_count}/{max_budget}). Proceeding to Report.")
        return "report"

    # 2. Check if any sub-questions with insufficient evidence still have retries remaining (< 2 retries)
    subqs_needing_retry = []
    for subq_id, item in analysis_dict.items():
        if item.get("status") == "insufficient_evidence":
            if retry_counts.get(subq_id, 0) < 2:
                subqs_needing_retry.append(subq_id)

    if subqs_needing_retry:
        logger.info(f"[Graph Loop] Sub-questions {subqs_needing_retry} require strategic retry (< 2 retries used). Routing to 'router'.")
        return "router"

    return "report"


def route_after_critic(state: ResearchState) -> str:
    """
    Decide whether to trigger a draft report revision based on Critic review,
    or finalize workflow execution.
    """
    critic_review = state.get("critic_review") or {}
    status = critic_review.get("status", "ship")
    retry_count = state.get("critic_retry_count", 0)

    if status == "revise" and retry_count <= 1:
        logger.info(f"[Graph Loop] Critic requested revision (attempt {retry_count}). Routing back to 'report'.")
        return "report"

    logger.info(f"[Graph Loop] Critic decision '{status}' accepted. Completing research workflow.")
    return END


def create_research_graph():
    """Build and compile the ResearchFlow-AI LangGraph state graph."""
    workflow = StateGraph(ResearchState)

    # Register workflow nodes
    workflow.add_node("planner", planner_node)
    workflow.add_node("research", research_node)
    workflow.add_node("router", router_node)
    workflow.add_node("analysis", analysis_node)
    workflow.add_node("merge", merge_node)
    workflow.add_node("report", report_node)
    workflow.add_node("critic", critic_node)

    # Execution Path: Planner -> Research -> Router -> (Conditional Route)
    workflow.set_entry_point("planner")
    workflow.add_edge("planner", "research")
    workflow.add_edge("research", "router")

    workflow.add_conditional_edges(
        "router",
        route_next_step,
        {
            "analysis": "analysis",
            "research": "research",
            "report": "report",
        },
    )

    # Analysis Fan-Out converges into Merge Node
    workflow.add_edge("analysis", "merge")

    # Conditional Feedback Loop: Merge back to Router OR Report
    workflow.add_conditional_edges(
        "merge",
        route_after_merge,
        {
            "router": "router",
            "report": "report",
        },
    )

    # Report -> Critic
    workflow.add_edge("report", "critic")

    # Critic Revision Loop: Critic back to Report OR END
    workflow.add_conditional_edges(
        "critic",
        route_after_critic,
        {
            "report": "report",
            END: END,
        },
    )

    return workflow.compile()


# Compiled graph instance ready for invocation
research_graph = create_research_graph()
