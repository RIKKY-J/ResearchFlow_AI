"""Planner Agent Node for ResearchFlow-AI.

Decomposes a main research topic into 3-5 targeted sub-questions, each with academic search queries.
Enforces strict code-level validation (sub-question count, verbatim-topic rejection) with a
retry-once-then-hard-fail mechanism, logging, and budget tracking.
"""

import json
import logging
import os
import re
from difflib import SequenceMatcher
from typing import Dict, Any, Tuple, Optional, List

from backend.app.schemas.plan import PlanObject, SubQuestion
from backend.app.state import ResearchState, record_node_metrics
from backend.app.services.groq_client import call_json_llm, is_groq_configured, parse_json_response

# Configure logger
logger = logging.getLogger("researchflow.planner")
logging.basicConfig(level=logging.INFO)


class PlannerValidationError(Exception):
    """Raised when the Planner Agent's output fails validation after retries."""
    pass


def normalize_text(text: str) -> str:
    """Strip punctuation and lowercase text for comparison."""
    return re.sub(r"[^\w\s]", "", text.lower()).strip()


def is_verbatim_copy(text: str, topic: str) -> bool:
    """Check if a sub-question or search query is a verbatim copy or near-restatement of the main topic."""
    norm_text = normalize_text(text)
    norm_topic = normalize_text(topic)

    if not norm_text or not norm_topic:
        return False

    # Exact normalized match
    if norm_text == norm_topic:
        return True

    # Check sequence matcher ratio for near-exact verbatim restatements (>0.88 similarity)
    ratio = SequenceMatcher(None, norm_text, norm_topic).ratio()
    return ratio > 0.88


def validate_plan(plan: PlanObject, main_topic: str) -> Tuple[bool, str]:
    """Code-level validation for generated plan.

    Validation Rules:
    1. Sub-question count must be between 2 and 6 (inclusive).
    2. Sub-questions and search queries must NOT verbatim restate the main topic.
    """
    sub_qs = plan.sub_questions
    count = len(sub_qs)

    if count < 2 or count > 6:
        return False, f"Sub-question count ({count}) is out of allowed range [2, 6]."

    for i, subq in enumerate(sub_qs, 1):
        if is_verbatim_copy(subq.question, main_topic):
            return False, f"Sub-question {i} ('{subq.question}') is a verbatim copy or near-restatement of the main topic."

        for query in subq.search_queries:
            if is_verbatim_copy(query, main_topic):
                return False, f"Search query ('{query}') under sub-question {i} is a verbatim copy of the main topic."

    return True, "Validation successful."


def build_planner_prompt(topic: str, feedback: Optional[str] = None) -> str:
    """Construct prompt for topic decomposition into sub-questions."""
    system_instructions = (
        "You are the Lead Planner Agent for ResearchFlow-AI, an autonomous academic research system.\n"
        "Your task is to decompose a main research topic into 3 to 5 distinct, logically ordered sub-questions.\n"
        "For each sub-question:\n"
        "1. Provide a unique ID (e.g., 'subq_1', 'subq_2').\n"
        "2. Provide a specific sub-question focusing on a distinct sub-aspect of the topic.\n"
        "3. Provide 2-3 specific academic search queries tailored for ArXiv / Semantic Scholar searching.\n"
        "4. Set max_papers_per_query to 3.\n\n"
        "CRITICAL RULES:\n"
        "- Do NOT simply restate or copy the main research topic verbatim in sub-questions or queries.\n"
        "- Break the main topic down into specific components (e.g. mechanisms, empirical benchmarks, evaluation metrics, mitigation strategies).\n"
        "- Output strictly valid JSON matching this schema:\n"
        "{\n"
        '  "topic": "<main topic>",\n'
        '  "sub_questions": [\n'
        '    {\n'
        '      "id": "subq_1",\n'
        '      "question": "<specific sub-question>",\n'
        '      "search_queries": ["query 1", "query 2"],\n'
        '      "max_papers_per_query": 3\n'
        '    }\n'
        '  ]\n'
        "}\n"
    )

    if feedback:
        system_instructions += f"\nATTENTION: Your previous response was rejected due to validation failure:\n{feedback}\nPlease fix these issues strictly in this attempt.\n"

    system_instructions += f"\nMain Research Topic: {topic}\nJSON Output:"
    return system_instructions


def call_llm(prompt: str) -> Tuple[str, int]:
    """Invoke Groq API via shared client or return fallback JSON if API key is not configured."""
    model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

    # Mock response for testing or offline environment without valid key
    if not is_groq_configured():
        logger.warning("GROQ_API_KEY is not configured or is placeholder. Using standard fallback plan generator.")
        # Extract topic from prompt
        match = re.search(r"Main Research Topic: (.*)\nJSON Output:", prompt)
        topic_str = match.group(1) if match else "Academic Research Topic"
        
        fallback_json = json.dumps({
            "topic": topic_str,
            "sub_questions": [
                {
                    "id": "subq_1",
                    "question": f"What are the core theoretical mechanisms and architectural components relevant to this topic?",
                    "search_queries": ["theoretical mechanisms architecture", "core algorithmic foundations"],
                    "max_papers_per_query": 3
                },
                {
                    "id": "subq_2",
                    "question": f"What empirical benchmarks and quantitative evaluation metrics are used to measure performance?",
                    "search_queries": ["empirical benchmark evaluation", "performance metrics assessment"],
                    "max_papers_per_query": 3
                },
                {
                    "id": "subq_3",
                    "question": f"What are the major open challenges, trade-offs, and future research directions?",
                    "search_queries": ["open challenges limitations", "future research directions"],
                    "max_papers_per_query": 3
                }
            ]
        }, indent=2)
        token_estimate = len(fallback_json.split()) * 2
        return fallback_json, token_estimate

    return call_json_llm(
        system_prompt="You are a research planning assistant that returns only raw JSON.",
        user_prompt=prompt,
        model=model,
        temperature=0.2,
    )


def parse_plan_json(raw_json: str, main_topic: str) -> PlanObject:
    """Parse raw JSON string into PlanObject Pydantic model."""
    data = parse_json_response(raw_json)
    if "topic" not in data:
        data["topic"] = main_topic

    return PlanObject(**data)


def planner_node(state: ResearchState) -> ResearchState:
    """Planner Node for LangGraph pipeline.

    Executes topic decomposition with validation and retry-once-then-hard-fail logic.
    Updates call_count, token_count, plan, and errors in state.
    """
    topic = state.get("topic", "")
    if not topic:
        raise ValueError("Cannot execute Planner node without 'topic' in ResearchState.")

    call_count = state.get("call_count", 0)
    token_count = state.get("token_count", 0)
    node_calls = 0
    node_tokens = 0
    errors = list(state.get("errors", []))

    feedback: Optional[str] = None
    attempt = 0
    max_attempts = 2  # Retry once (total 2 attempts)

    while attempt < max_attempts:
        attempt += 1
        prompt = build_planner_prompt(topic, feedback=feedback)

        logger.info(f"[Planner Agent] Invoking LLM (Attempt {attempt}/{max_attempts}) for topic: '{topic}'")
        try:
            raw_output, tokens_used = call_llm(prompt)
            call_count += 1
            token_count += tokens_used
            node_calls += 1
            node_tokens += tokens_used

            logger.info(f"[Planner Agent] Raw LLM Output (Attempt {attempt}):\n{raw_output}")

            plan_obj = parse_plan_json(raw_output, topic)
            is_valid, err_msg = validate_plan(plan_obj, topic)

            logger.info(f"[Planner Agent] Validation Result (Attempt {attempt}): Valid={is_valid}, Msg='{err_msg}'")

            if is_valid:
                state["plan"] = plan_obj.model_dump()
                state["call_count"] = call_count
                state["token_count"] = token_count
                state["errors"] = errors
                state["node_metrics"] = record_node_metrics(
                    state, "planner", tokens=node_tokens, calls=node_calls
                )
                logger.info(f"[Planner Agent] Successfully generated valid plan with {len(plan_obj.sub_questions)} sub-questions.")
                return state

            # Validation failed
            logger.warning(f"[Planner Agent] Attempt {attempt} validation failure: {err_msg}")
            feedback = err_msg

        except Exception as ex:
            err_detail = f"Attempt {attempt} exception: {str(ex)}"
            logger.error(f"[Planner Agent] {err_detail}")
            feedback = err_detail

    # Hard failure after max_attempts
    error_msg = f"Planner Agent failed after {max_attempts} attempts. Last validation error: {feedback}"
    logger.critical(f"[Planner Agent] HARD FAIL: {error_msg}")
    errors.append(error_msg)
    state["errors"] = errors
    state["call_count"] = call_count
    state["token_count"] = token_count
    state["node_metrics"] = record_node_metrics(
        state, "planner", tokens=node_tokens, calls=node_calls
    )
    raise PlannerValidationError(error_msg)
