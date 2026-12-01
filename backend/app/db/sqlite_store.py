"""SQLite session persistence store for ResearchFlow-AI."""

import os
import json
import sqlite3
import logging
from typing import Dict, Any, List, Optional
from datetime import datetime

logger = logging.getLogger("researchflow.db")

DB_PATH = os.getenv("SQLITE_DB_PATH", "backend/data/research_history.db")


def get_connection():
    """Create directory if needed and return SQLite connection."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Initialize SQLite database schema."""
    conn = get_connection()
    try:
        with conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    task_id TEXT PRIMARY KEY,
                    topic TEXT NOT NULL,
                    status TEXT NOT NULL,
                    current_node TEXT NOT NULL,
                    call_count INTEGER DEFAULT 0,
                    max_call_budget INTEGER DEFAULT 12,
                    token_count INTEGER DEFAULT 0,
                    routing_decision_json TEXT,
                    subq_retry_counts_json TEXT,
                    critic_retry_count INTEGER DEFAULT 0,
                    errors_json TEXT,
                    report_json TEXT,
                    critic_review_json TEXT,
                    node_metrics_json TEXT,
                    timestamp TEXT NOT NULL,
                    citation_count INTEGER DEFAULT 0,
                    has_warnings INTEGER DEFAULT 0
                )
            """)
            # Migrate existing DBs created before node_metrics_json was added
            cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(sessions)").fetchall()
            }
            if "node_metrics_json" not in cols:
                conn.execute("ALTER TABLE sessions ADD COLUMN node_metrics_json TEXT")
        logger.info(f"[SQLite Store] Database initialized at '{DB_PATH}'")
    finally:
        conn.close()


def create_session(task_id: str, topic: str, max_budget: int = 12):
    """Create a new research session in SQLite."""
    conn = get_connection()
    timestamp = datetime.utcnow().isoformat() + "Z"
    try:
        with conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO sessions (
                    task_id, topic, status, current_node, call_count, max_call_budget, token_count, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (task_id, topic, "started", "planner", 0, max_budget, 0, timestamp),
            )
    finally:
        conn.close()


def update_session_status(
    task_id: str,
    current_node: str,
    call_count: int,
    token_count: int,
    routing_decision: Optional[Dict[str, Any]] = None,
    subq_retry_counts: Optional[Dict[str, int]] = None,
    critic_retry_count: int = 0,
    errors: Optional[List[str]] = None,
    status: str = "running",
    node_metrics: Optional[Dict[str, Dict[str, int]]] = None,
):
    """Update ongoing session execution state."""
    conn = get_connection()
    try:
        with conn:
            conn.execute(
                """
                UPDATE sessions SET
                    current_node = ?,
                    call_count = ?,
                    token_count = ?,
                    routing_decision_json = ?,
                    subq_retry_counts_json = ?,
                    critic_retry_count = ?,
                    errors_json = ?,
                    status = ?,
                    node_metrics_json = COALESCE(?, node_metrics_json)
                WHERE task_id = ?
                """,
                (
                    current_node,
                    call_count,
                    token_count,
                    json.dumps(routing_decision) if routing_decision else None,
                    json.dumps(subq_retry_counts) if subq_retry_counts else None,
                    critic_retry_count,
                    json.dumps(errors) if errors else None,
                    status,
                    json.dumps(node_metrics) if node_metrics is not None else None,
                    task_id,
                ),
            )
    finally:
        conn.close()


def save_completed_session(
    task_id: str,
    topic: str,
    report: Dict[str, Any],
    critic_review: Dict[str, Any],
    call_count: int,
    token_count: int,
    node_metrics: Optional[Dict[str, Dict[str, int]]] = None,
):
    """Save final report output and critic review into SQLite."""
    conn = get_connection()
    citations = report.get("citations") or []
    unverified = report.get("unverified_citations") or []
    confidence_flags = report.get("confidence_flags") or []
    has_warnings = 1 if (unverified or confidence_flags) else 0

    try:
        with conn:
            conn.execute(
                """
                UPDATE sessions SET
                    status = ?,
                    current_node = ?,
                    call_count = ?,
                    token_count = ?,
                    report_json = ?,
                    critic_review_json = ?,
                    node_metrics_json = COALESCE(?, node_metrics_json),
                    citation_count = ?,
                    has_warnings = ?
                WHERE task_id = ?
                """,
                (
                    "completed",
                    "completed",
                    call_count,
                    token_count,
                    json.dumps(report),
                    json.dumps(critic_review),
                    json.dumps(node_metrics) if node_metrics is not None else None,
                    len(citations),
                    has_warnings,
                    task_id,
                ),
            )
    finally:
        conn.close()


def get_session_status(task_id: str) -> Optional[Dict[str, Any]]:
    """Fetch status for a research task."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT task_id, current_node, call_count, max_call_budget, token_count,
                   routing_decision_json, subq_retry_counts_json, critic_retry_count,
                   errors_json, status, node_metrics_json
            FROM sessions WHERE task_id = ?
            """,
            (task_id,),
        )
        row = cursor.fetchone()
        if not row:
            return None

        return {
            "task_id": row["task_id"],
            "current_node": row["current_node"],
            "call_count": row["call_count"],
            "max_call_budget": row["max_call_budget"],
            "token_count": row["token_count"],
            "routing_decision": json.loads(row["routing_decision_json"]) if row["routing_decision_json"] else None,
            "subq_retry_counts": json.loads(row["subq_retry_counts_json"]) if row["subq_retry_counts_json"] else None,
            "critic_retry_count": row["critic_retry_count"],
            "errors": json.loads(row["errors_json"]) if row["errors_json"] else [],
            "status": row["status"],
            "node_metrics": json.loads(row["node_metrics_json"]) if row["node_metrics_json"] else None,
        }
    finally:
        conn.close()


def get_session_result(task_id: str) -> Optional[Dict[str, Any]]:
    """Fetch final result for a research task."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT task_id, topic, status, report_json, critic_review_json,
                   node_metrics_json, call_count, token_count
            FROM sessions WHERE task_id = ?
            """,
            (task_id,),
        )
        row = cursor.fetchone()
        if not row:
            return None

        report = json.loads(row["report_json"]) if row["report_json"] else None
        critic_review = json.loads(row["critic_review_json"]) if row["critic_review_json"] else None
        node_metrics = json.loads(row["node_metrics_json"]) if row["node_metrics_json"] else None

        return {
            "task_id": row["task_id"],
            "topic": row["topic"],
            "status": row["status"],
            "report": report,
            "critic_review": critic_review,
            "node_metrics": node_metrics,
            "call_count": row["call_count"],
            "token_count": row["token_count"],
        }
    finally:
        conn.close()


def get_session_history() -> List[Dict[str, Any]]:
    """Fetch past research sessions for history panel."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT task_id, topic, timestamp, status, citation_count, has_warnings
            FROM sessions ORDER BY timestamp DESC LIMIT 50
            """
        )
        rows = cursor.fetchall()
        history = []
        for r in rows:
            history.append({
                "task_id": r["task_id"],
                "topic": r["topic"],
                "timestamp": r["timestamp"],
                "status": "Flagged" if r["has_warnings"] else ("Grounded" if r["status"] == "completed" else "Incomplete"),
                "citation_count": r["citation_count"],
                "has_warnings": bool(r["has_warnings"]),
            })
        return history
    finally:
        conn.close()
