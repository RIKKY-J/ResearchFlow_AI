"""Unit tests for shared Groq JSON client and per-node metrics tracking."""

from types import SimpleNamespace
import pytest

from backend.app.services import groq_client
from backend.app.nodes.planner import planner_node
from backend.app.nodes.router import router_node
from backend.app.nodes.merge import merge_node
from backend.app.nodes.report import report_node
from backend.app.nodes.critic import critic_node


def test_strip_markdown_fences_and_parse_json():
    raw = '```json\n{"key": "value", "count": 2}\n```'
    assert groq_client.strip_markdown_fences(raw) == '{"key": "value", "count": 2}'
    assert groq_client.parse_json_response(raw) == {"key": "value", "count": 2}


def test_call_json_llm_retries_and_extracts_usage(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_key_123")
    monkeypatch.setattr("backend.app.services.groq_client.time.sleep", lambda _: None)

    attempts = {"count": 0}

    class FakeCompletions:
        def create(self, **kwargs):
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise RuntimeError("transient 503")
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content='```json\n{"ok": true}\n```'))],
                usage=SimpleNamespace(total_tokens=345),
            )

    class FakeGroq:
        def __init__(self, api_key: str):
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr("groq.Groq", FakeGroq)

    content, tokens = groq_client.call_json_llm(
        system_prompt="sys",
        user_prompt="usr",
        model="llama-3.3-70b-versatile",
    )
    assert attempts["count"] == 2
    assert content == '{"ok": true}'
    assert tokens == 345


def test_node_metrics_track_real_per_node_tokens_and_zero_for_research_router():
    state = {"topic": "Sparse Attention Mechanisms", "call_count": 0, "token_count": 0, "errors": []}

    state = planner_node(state)
    assert state["node_metrics"]["planner"]["calls"] == 1
    assert state["node_metrics"]["planner"]["tokens"] > 0

    router_out = router_node({**state, "papers": []})
    state.update(router_out)
    assert state["node_metrics"]["router"] == {"tokens": 0, "calls": 0}

    merge_out = merge_node({
        **state,
        "analysis": {
            "subq_1": {"question": "Q1", "answer": "A1 [arxiv:1111]", "citations": ["arxiv:1111"], "status": "success"}
        },
    })
    state.update(merge_out)
    assert state["node_metrics"]["merge"]["calls"] == 1
    assert state["node_metrics"]["merge"]["tokens"] > 0

    report_out = report_node(state)
    state.update(report_out)
    assert state["node_metrics"]["report"]["calls"] == 1
    assert state["node_metrics"]["report"]["tokens"] > 0

    critic_out = critic_node(state)
    state.update(critic_out)
    assert state["node_metrics"]["critic"]["calls"] == 1
    assert state["node_metrics"]["critic"]["tokens"] > 0
