"""Unit tests for research API routes: single-stream execution, telemetry preservation, and direct /plan."""

from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.db import sqlite_store
from backend.app.routes import research as research_routes


client = TestClient(app)


def test_run_graph_background_task_single_stream_preserves_telemetry(monkeypatch):
    """Ensure run_graph_background_task streams once, never calls invoke(), and preserves running telemetry."""
    captured_initial_states = []
    status_updates = []
    completed_saves = []

    def mock_stream(initial_state, *args, **kwargs):
        captured_initial_states.append(initial_state)
        yield {
            "planner": {
                "plan": {"topic": "Test", "sub_questions": []},
                "call_count": 1,
                "token_count": 120,
                "errors": [],
            }
        }
        # Node that omits call_count, token_count, routing_decision, subq_retry_counts
        yield {
            "research": {
                "papers": [{"paper_id": "arxiv:1111.1111"}],
                "errors": [],
            }
        }
        # Node that omits call_count and token_count
        yield {
            "router": {
                "routing_decision": {"route": "proceed_to_analysis", "failing_subqs": []},
                "subq_retry_counts": {"subq_1": 1},
            }
        }
        yield {
            "analysis": {
                "call_count": 3,
                "token_count": 450,
            }
        }
        yield {
            "report": {
                "report": {"title": "Final Report", "citations": ["arxiv:1111.1111"]},
                "call_count": 4,
                "token_count": 700,
            }
        }
        yield {
            "critic": {
                "critic_review": {"status": "ship"},
                "critic_retry_count": 0,
                "call_count": 5,
                "token_count": 820,
            }
        }

    def fail_if_invoke_called(*args, **kwargs):
        raise AssertionError("research_graph.invoke should not be called by run_graph_background_task")

    monkeypatch.setattr(research_routes.research_graph, "stream", mock_stream)
    monkeypatch.setattr(research_routes.research_graph, "invoke", fail_if_invoke_called)
    monkeypatch.setattr(research_routes, "update_session_status", lambda **kw: status_updates.append(kw))
    monkeypatch.setattr(research_routes, "save_completed_session", lambda **kw: completed_saves.append(kw))

    research_routes.run_graph_background_task("task_abc123", "Test Topic", 12)

    assert len(captured_initial_states) == 1
    assert captured_initial_states[0]["task_id"] == "task_abc123"

    # Research update should preserve planner's call_count=1 and token_count=120
    research_update = next(u for u in status_updates if u["current_node"] == "research")
    assert research_update["call_count"] == 1
    assert research_update["token_count"] == 120

    # Analysis update should preserve router's routing_decision and subq_retry_counts
    analysis_update = next(u for u in status_updates if u["current_node"] == "analysis")
    assert analysis_update["routing_decision"]["route"] == "proceed_to_analysis"
    assert analysis_update["subq_retry_counts"] == {"subq_1": 1}
    assert analysis_update["call_count"] == 3
    assert analysis_update["token_count"] == 450

    assert len(completed_saves) == 1
    saved = completed_saves[0]
    assert saved["task_id"] == "task_abc123"
    assert saved["report"]["title"] == "Final Report"
    assert saved["critic_review"]["status"] == "ship"
    assert saved["call_count"] == 5
    assert saved["token_count"] == 820


def test_post_plan_invokes_planner_node_directly(monkeypatch):
    """Ensure POST /api/research/plan calls planner_node directly without invoking the full graph."""
    planner_calls = []

    def mock_planner_node(state):
        planner_calls.append(state)
        return {
            **state,
            "plan": {
                "topic": state["topic"],
                "sub_questions": [
                    {"id": "subq_1", "question": "Q1", "search_queries": ["q1"], "max_papers_per_query": 3},
                    {"id": "subq_2", "question": "Q2", "search_queries": ["q2"], "max_papers_per_query": 3},
                ],
            },
            "call_count": 1,
            "token_count": 50,
            "errors": [],
        }

    def fail_if_graph_called(*args, **kwargs):
        raise AssertionError("research_graph should not be invoked for /api/research/plan")

    monkeypatch.setattr(research_routes, "planner_node", mock_planner_node)
    monkeypatch.setattr(research_routes.research_graph, "invoke", fail_if_graph_called)

    response = client.post("/api/research/plan", json={"topic": "FastEmbed ONNX Deployment"})
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["call_count"] == 1
    assert len(planner_calls) == 1


def test_sqlite_persists_and_api_returns_node_metrics(tmp_path, monkeypatch):
    db_file = tmp_path / "test_history.db"
    monkeypatch.setattr(sqlite_store, "DB_PATH", str(db_file))
    sqlite_store.init_db()

    task_id = "task_metrics_1"
    metrics = {
        "planner": {"tokens": 110, "calls": 1},
        "research": {"tokens": 0, "calls": 0},
        "router": {"tokens": 0, "calls": 0},
        "analysis": {"tokens": 400, "calls": 2},
        "merge": {"tokens": 90, "calls": 1},
        "report": {"tokens": 220, "calls": 1},
        "critic": {"tokens": 80, "calls": 1},
    }

    sqlite_store.create_session(task_id, "Node Metrics Topic", 12)
    sqlite_store.update_session_status(
        task_id=task_id,
        current_node="router",
        call_count=1,
        token_count=110,
        routing_decision={"route": "proceed_to_analysis", "reasoning": "Coverage sufficient"},
        node_metrics={"planner": {"tokens": 110, "calls": 1}, "research": {"tokens": 0, "calls": 0}, "router": {"tokens": 0, "calls": 0}},
    )

    status_resp = client.get(f"/api/research/{task_id}/status")
    assert status_resp.status_code == 200
    assert status_resp.json()["routing_decision"]["reasoning"] == "Coverage sufficient"
    assert status_resp.json()["node_metrics"]["research"] == {"tokens": 0, "calls": 0}

    sqlite_store.save_completed_session(
        task_id=task_id,
        topic="Node Metrics Topic",
        report={"title": "Test", "citations": ["s2:abc123"]},
        critic_review={"status": "ship"},
        call_count=6,
        token_count=900,
        node_metrics=metrics,
    )

    result_resp = client.get(f"/api/research/{task_id}")
    assert result_resp.status_code == 200
    body = result_resp.json()
    assert body["node_metrics"] == metrics
    assert body["node_metrics"]["research"]["tokens"] == 0
    assert body["node_metrics"]["router"]["tokens"] == 0


def test_health_endpoint_returns_ok_and_db_ready(tmp_path, monkeypatch):
    db_file = tmp_path / "health.db"
    monkeypatch.setattr(sqlite_store, "DB_PATH", str(db_file))
    sqlite_store.init_db()

    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "db": "ready"}


def test_render_yaml_is_valid():
    import yaml

    with open("render.yaml", "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    service = data["services"][0]
    assert service["name"] == "researchflow-backend"
    assert service["healthCheckPath"] == "/health"
    env_map = {e["key"]: e for e in service["envVars"]}
    assert env_map["PYTHON_VERSION"]["value"] == "3.11.0"
    assert env_map["PYTHONPATH"]["value"] == "."
    assert env_map["GROQ_MODEL"]["value"] == "llama-3.3-70b-versatile"
    assert env_map["CORS_ORIGINS"]["value"] == "*"
    assert env_map["GROQ_API_KEY"]["sync"] is False


