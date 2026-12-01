"""Unit and Integration Tests for ResearchFlow-AI Planner Agent and State Schema."""

import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.state import ResearchState
from backend.app.schemas.plan import PlanObject, SubQuestion, PlanRequest, PlanResponse
from backend.app.nodes.planner import (
    validate_plan,
    is_verbatim_copy,
    planner_node,
    PlannerValidationError,
)

client = TestClient(app)


def test_research_state_schema():
    """Verify ResearchState schema dictionary fields."""
    state: ResearchState = {
        "topic": "Test Topic",
        "plan": None,
        "papers": [],
        "routing_decision": None,
        "analysis": {},
        "cross_subq_conflicts": [],
        "call_count": 0,
        "token_count": 0,
        "errors": [],
        "critic_review": None,
        "report": None,
    }

    assert state["topic"] == "Test Topic"
    assert state["call_count"] == 0
    assert isinstance(state["errors"], list)


def test_verbatim_topic_rejection():
    """Test verbatim topic detection logic."""
    topic = "Impact of RAG on Large Language Model Hallucinations"

    # Exact verbatim match
    assert is_verbatim_copy("Impact of RAG on Large Language Model Hallucinations", topic) is True
    # Case insensitive + punctuation match
    assert is_verbatim_copy("impact of rag on large language model hallucinations!", topic) is True
    # Distinct non-verbatim query
    assert is_verbatim_copy("What are theoretical causes of retrieval errors in RAG?", topic) is False


def test_plan_validation_rules():
    """Test code-level validation rules for sub-question count and verbatim rejection."""
    topic = "Quantum Computing in Drug Discovery"

    # Valid plan object
    valid_plan = PlanObject(
        topic=topic,
        sub_questions=[
            SubQuestion(
                id="subq_1",
                question="What molecular simulation algorithms utilize quantum phase estimation?",
                search_queries=["quantum phase estimation molecular simulation", "quantum chemistry drug discovery"],
                max_papers_per_query=3,
            ),
            SubQuestion(
                id="subq_2",
                question="How do NISQ hardware limitations affect quantum docking accuracy?",
                search_queries=["NISQ quantum docking accuracy", "noisy quantum algorithms molecular"],
                max_papers_per_query=3,
            ),
        ],
    )
    is_valid, msg = validate_plan(valid_plan, topic)
    assert is_valid is True

    # Invalid plan: Too few sub-questions (1)
    too_few_plan = PlanObject(
        topic=topic,
        sub_questions=[
            SubQuestion(
                id="subq_1",
                question="What molecular simulation algorithms utilize quantum phase estimation?",
                search_queries=["quantum drug discovery"],
                max_papers_per_query=3,
            )
        ],
    )
    is_valid, msg = validate_plan(too_few_plan, topic)
    assert is_valid is False
    assert "out of allowed range" in msg

    # Invalid plan: Verbatim copy of main topic
    verbatim_plan = PlanObject(
        topic=topic,
        sub_questions=[
            SubQuestion(
                id="subq_1",
                question="Quantum Computing in Drug Discovery",
                search_queries=["Quantum Computing in Drug Discovery"],
                max_papers_per_query=3,
            ),
            SubQuestion(
                id="subq_2",
                question="How do quantum algorithms speed up lead optimization?",
                search_queries=["quantum lead optimization"],
                max_papers_per_query=3,
            ),
        ],
    )
    is_valid, msg = validate_plan(verbatim_plan, topic)
    assert is_valid is False
    assert "verbatim copy" in msg


def test_planner_node_execution():
    """Test Planner node execution on a sample research topic."""
    initial_state: ResearchState = {
        "topic": "Graph Neural Networks for Protein Structure Prediction",
        "call_count": 0,
        "token_count": 0,
        "errors": [],
    }

    final_state = planner_node(initial_state)

    assert "plan" in final_state
    plan = final_state["plan"]
    assert plan["topic"] == "Graph Neural Networks for Protein Structure Prediction"
    assert 2 <= len(plan["sub_questions"]) <= 6
    assert final_state["call_count"] >= 1
    assert final_state["token_count"] > 0
    assert len(final_state["errors"]) == 0


def test_planner_retry_once_then_hard_fail(monkeypatch):
    """Test that Planner node retries once on validation failure before raising a hard failure exception."""
    topic = "Autonomous Drone Navigation"

    # Mock call_llm to always return invalid verbatim sub-questions
    invalid_json = """
    {
      "topic": "Autonomous Drone Navigation",
      "sub_questions": [
        {
          "id": "subq_1",
          "question": "Autonomous Drone Navigation",
          "search_queries": ["Autonomous Drone Navigation"],
          "max_papers_per_query": 3
        },
        {
          "id": "subq_2",
          "question": "Autonomous Drone Navigation",
          "search_queries": ["Autonomous Drone Navigation"],
          "max_papers_per_query": 3
        }
      ]
    }
    """
    call_counter = {"count": 0}

    def mock_call_llm(prompt):
        call_counter["count"] += 1
        return invalid_json, 100

    monkeypatch.setattr("backend.app.nodes.planner.call_llm", mock_call_llm)

    state: ResearchState = {
        "topic": topic,
        "call_count": 0,
        "token_count": 0,
        "errors": [],
    }

    with pytest.raises(PlannerValidationError) as exc_info:
        planner_node(state)

    assert "Planner Agent failed after 2 attempts" in str(exc_info.value)
    # Exactly 2 attempts (initial attempt + 1 retry)
    assert call_counter["count"] == 2
    assert state["call_count"] == 2
    assert len(state["errors"]) > 0


def test_post_plan_api_endpoint():
    """Test POST /api/research/plan endpoint."""
    payload = {"topic": "Transformer Architectures for Long-Context Reasoning"}
    response = client.post("/api/research/plan", json=payload)

    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["topic"] == "Transformer Architectures for Long-Context Reasoning"
    assert data["plan"] is not None
    assert len(data["plan"]["sub_questions"]) >= 2
    assert data["call_count"] >= 1
