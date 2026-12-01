"""FastAPI router for ResearchFlow-AI research execution & history endpoints."""

import uuid
import asyncio
import logging
from typing import Dict, Any, Optional
from pydantic import BaseModel, Field
from fastapi import APIRouter, HTTPException, status, BackgroundTasks

from backend.app.schemas.plan import PlanRequest, PlanResponse, PlanObject
from backend.app.graph import research_graph
from backend.app.nodes.planner import planner_node, PlannerValidationError
from backend.app.db.sqlite_store import (
    create_session,
    update_session_status,
    save_completed_session,
    get_session_status,
    get_session_result,
    get_session_history,
)

logger = logging.getLogger("researchflow.routes.research")

router = APIRouter(prefix="/api/research", tags=["Research"])


class StartResearchRequest(BaseModel):
    topic: str = Field(..., description="Research topic or question")
    max_call_budget: Optional[int] = Field(default=12, description="Maximum allowed LLM calls")


class StartResearchResponse(BaseModel):
    task_id: str
    status: str = "started"


def run_graph_background_task(task_id: str, topic: str, max_call_budget: int):
    """Background task running the LangGraph state graph with progressive status updates."""
    logger.info(f"[Task {task_id}] Starting async execution for topic: '{topic}'...")

    initial_state = {
        "task_id": task_id,
        "topic": topic,
        "max_call_budget": max_call_budget,
        "call_count": 0,
        "token_count": 0,
        "node_metrics": {},
        "errors": [],
    }
    current_state: Dict[str, Any] = dict(initial_state)

    try:
        # Stream state updates node by node while accumulating full state
        for event in research_graph.stream(initial_state):
            for node_name, state_update in event.items():
                logger.info(f"[Task {task_id}] Node completed: '{node_name}'")
                if isinstance(state_update, dict):
                    current_state.update(state_update)

                call_count = current_state.get("call_count", 0)
                token_count = current_state.get("token_count", 0)
                routing_decision = current_state.get("routing_decision")
                subq_retry_counts = current_state.get("subq_retry_counts")
                critic_retry_count = current_state.get("critic_retry_count", 0)
                errors = current_state.get("errors", [])
                node_metrics = current_state.get("node_metrics")

                update_session_status(
                    task_id=task_id,
                    current_node=node_name,
                    call_count=call_count,
                    token_count=token_count,
                    routing_decision=routing_decision,
                    subq_retry_counts=subq_retry_counts,
                    critic_retry_count=critic_retry_count,
                    errors=errors,
                    status="running",
                    node_metrics=node_metrics,
                )

        # Capture final state from the single stream pass
        report = current_state.get("report") or {}
        critic_review = current_state.get("critic_review") or {}
        call_count = current_state.get("call_count", 0)
        token_count = current_state.get("token_count", 0)
        node_metrics = current_state.get("node_metrics")

        save_completed_session(
            task_id=task_id,
            topic=topic,
            report=report,
            critic_review=critic_review,
            call_count=call_count,
            token_count=token_count,
            node_metrics=node_metrics,
        )
        logger.info(f"[Task {task_id}] Execution successfully completed and persisted.")

    except Exception as err:
        logger.error(f"[Task {task_id}] Error during background execution: {err}")
        update_session_status(
            task_id=task_id,
            current_node="failed",
            call_count=current_state.get("call_count", 0),
            token_count=current_state.get("token_count", 0),
            routing_decision=current_state.get("routing_decision"),
            subq_retry_counts=current_state.get("subq_retry_counts"),
            critic_retry_count=current_state.get("critic_retry_count", 0),
            errors=list(current_state.get("errors", [])) + [str(err)],
            status="failed",
            node_metrics=current_state.get("node_metrics"),
        )


@router.post("", response_model=StartResearchResponse)
async def start_research(request: StartResearchRequest, background_tasks: BackgroundTasks):
    """Kick off full multi-agent research pipeline asynchronously."""
    task_id = f"task_{uuid.uuid4().hex[:8]}"
    logger.info(f"Received POST /api/research request for topic: '{request.topic}' (task_id: {task_id})")

    create_session(task_id, request.topic, request.max_call_budget or 12)
    background_tasks.add_task(run_graph_background_task, task_id, request.topic, request.max_call_budget or 12)

    return StartResearchResponse(task_id=task_id, status="started")


@router.get("/history")
async def fetch_history():
    """Fetch past research sessions from SQLite database."""
    return get_session_history()


@router.get("/{task_id}/status")
async def fetch_status(task_id: str):
    """Poll current execution status of a research task."""
    status_data = get_session_status(task_id)
    if not status_data:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Task '{task_id}' not found.",
        )
    return status_data


@router.get("/{task_id}")
@router.get("/{task_id}/report")
async def fetch_result(task_id: str):
    """Fetch final research report and critic audit review."""
    result_data = get_session_result(task_id)
    if not result_data:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Task '{task_id}' not found.",
        )
    return result_data


@router.post("/plan", response_model=PlanResponse)
async def generate_plan(request: PlanRequest):
    """Legacy endpoint: Generate a structured research plan only."""
    logger.info(f"Received /plan request for topic: '{request.topic}'")

    initial_state = {
        "topic": request.topic,
        "call_count": 0,
        "token_count": 0,
        "errors": [],
    }

    try:
        final_state = planner_node(initial_state)
        raw_plan = final_state.get("plan")
        plan_obj = PlanObject(**raw_plan) if raw_plan else None

        return PlanResponse(
            success=True,
            topic=request.topic,
            plan=plan_obj,
            call_count=final_state.get("call_count", 0),
            token_count=final_state.get("token_count", 0),
            errors=final_state.get("errors", []),
        )
    except PlannerValidationError as pve:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Plan generation failed validation: {str(pve)}",
        )
    except Exception as ex:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal server error generating plan: {str(ex)}",
        )
