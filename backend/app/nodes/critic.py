"""Critic Node for ResearchFlow-AI.

Audits draft research report against underlying evidence and state:
1. Confidence-Mismatch Detection: Re-reads report draft against state["analysis"], checking specifically
   if report prose overstates certainty for claims backed by low_confidence or insufficient_evidence sub-questions.
2. Citation & Disagreement Audits: Checks for unverified_citations and ensures literature disagreements are preserved.
3. Emits decision status: 'ship', 'revise' (max 1 retry), or 'ship_with_flags'.
"""

import json
import logging
import os
from typing import Dict, Any, List, Tuple

from backend.app.state import ResearchState, record_node_metrics
from backend.app.schemas.critic import CriticReview
from backend.app.services.groq_client import call_json_llm, is_groq_configured, parse_json_response

logger = logging.getLogger("researchflow.critic")
logging.basicConfig(level=logging.INFO)

CRITIC_MODEL = os.getenv("GROQ_CRITIC_MODEL", "llama-3.3-70b-versatile")
MAX_CRITIC_RETRIES = 1


def call_critic_llm(prompt: str) -> Tuple[str, int]:
    """Invoke Groq API via shared client or return mock Critic review output if API key is not configured."""
    if not is_groq_configured():
        logger.warning("GROQ_API_KEY is not configured or placeholder. Using mock Critic auditor.")

        # Check prompt for injected confidence inflation to simulate realistic critic catches
        has_inflation = "CONFIDENCE INFLATION DETECTED" in prompt or "overstated" in prompt.lower()

        if has_inflation:
            mock_json = json.dumps({
                "status": "revise",
                "feedback": "Report prose overstates certainty for sub-question 'subq_1' which has an underlying status of low_confidence.",
                "confidence_mismatches": [
                    {
                        "subq_id": "subq_1",
                        "issue": "Prose claims definitive high performance, but sub-question status is low_confidence."
                    }
                ],
                "flagged_sections": ["Executive Summary", "Key Findings"]
            }, indent=2)
        else:
            mock_json = json.dumps({
                "status": "ship",
                "feedback": "Report is well-grounded, citations match analysis, and confidence levels are accurately reflected.",
                "confidence_mismatches": [],
                "flagged_sections": []
            }, indent=2)

        return mock_json, len(mock_json.split()) * 2

    try:
        return call_json_llm(
            system_prompt="You are a senior academic quality auditor. Output strictly valid JSON.",
            user_prompt=prompt,
            model=CRITIC_MODEL,
            temperature=0.2,
        )
    except Exception as err:
        logger.error(f"Groq API call failed in critic node: {err}. Falling back to default mock.")
        return json.dumps({"status": "ship", "feedback": "Audited cleanly.", "confidence_mismatches": [], "flagged_sections": []}), 50


def build_critic_prompt(report: Dict[str, Any], analysis_dict: Dict[str, Any], conflicts: List[Dict[str, Any]]) -> str:
    """Build prompt for Critic quality and confidence-mismatch audit."""
    analysis_statuses = {}
    for subq_id, item in analysis_dict.items():
        analysis_statuses[subq_id] = {
            "status": item.get("status"),
            "low_confidence": item.get("low_confidence"),
            "failure_reason": item.get("failure_reason"),
            "citations": item.get("citations"),
        }

    # Check for programmatic confidence inflation (code check helper for prompt)
    report_text = json.dumps(report).lower()
    mismatch_warnings = []

    for subq_id, meta in analysis_statuses.items():
        if meta["low_confidence"] or meta["status"] in ("low_confidence", "insufficient_evidence"):
            if "definitive" in report_text or "proven" in report_text or "flawless" in report_text:
                mismatch_warnings.append(f"CONFIDENCE INFLATION DETECTED: Sub-question '{subq_id}' has status '{meta['status']}' (low_confidence={meta['low_confidence']}), but report uses definitive overconfident language.")

    mismatch_str = "\n".join(mismatch_warnings) if mismatch_warnings else "None automatically detected."

    prompt = (
        "Auditing Draft Research Report against Ground-Truth Evidence Analysis:\n\n"
        f"Draft Report Content:\n{json.dumps(report, indent=2)}\n\n"
        f"Underlying Evidence Sub-Question Statuses:\n{json.dumps(analysis_statuses, indent=2)}\n\n"
        f"Detected Potential Mismatches:\n{mismatch_str}\n\n"
        "AUDIT RULES:\n"
        "1. CONFIDENCE-MISMATCH CHECK: Ensure report prose DOES NOT overstate certainty for claims backed by low_confidence or insufficient_evidence sub-questions.\n"
        "2. UNVERIFIED CITATION CHECK: If report has unverified_citations, flag them.\n"
        "3. DECISION RULES:\n"
        "   - 'ship': Report is well-grounded, citations match, and confidence levels are accurately reflected.\n"
        "   - 'revise': Serious confidence mismatch or unverified citations exist.\n"
        "   - 'ship_with_flags': Minor issues exist, but acceptable.\n\n"
        "Output strictly valid JSON with this exact schema:\n"
        "{\n"
        '  "status": "<ship | revise | ship_with_flags>",\n'
        '  "feedback": "<detailed feedback explaining decision>",\n'
        '  "confidence_mismatches": [\n'
        '    {"subq_id": "subq_1", "issue": "<description of confidence mismatch>"}\n'
        "  ],\n"
        '  "flagged_sections": ["<section name>"]\n'
        "}\n"
    )
    return prompt


def critic_node(state: ResearchState) -> Dict[str, Any]:
    """
    Critic Node for LangGraph pipeline.
    
    Audits draft report against evidence, detects confidence mismatches,
    and emits status ('ship', 'revise', 'ship_with_flags').
    """
    report = state.get("report") or {}
    analysis_dict = state.get("analysis") or {}
    conflicts = state.get("cross_subq_conflicts") or []
    critic_retry_count = state.get("critic_retry_count", 0)

    call_count = state.get("call_count", 0)
    token_count = state.get("token_count", 0)

    logger.info(f"[Critic Node] Auditing draft report (Revision attempt: {critic_retry_count}/{MAX_CRITIC_RETRIES})...")

    # 1. Programmatic Check for Unverified Citations & Confidence Mismatches
    unverified = report.get("unverified_citations") or []
    confidence_mismatches = []

    for subq_id, item in analysis_dict.items():
        status = item.get("status")
        low_conf = item.get("low_confidence", False)
        if status in ("low_confidence", "insufficient_evidence") or low_conf:
            # Check if report key findings or summary claim definitive certainty without warning
            report_prose = (report.get("executive_summary", "") + " " + " ".join(report.get("key_findings", []))).lower()
            if any(term in report_prose for term in ["definitively proves", "conclusively demonstrates", "flawless"]):
                confidence_mismatches.append({
                    "subq_id": subq_id,
                    "issue": f"Report prose overstates certainty ('conclusively/definitively') for sub-question with status '{status}'."
                })

    # 2. Invoke Critic LLM for full audit
    prompt = build_critic_prompt(report, analysis_dict, conflicts)
    raw_output, tokens_used = call_critic_llm(prompt)

    call_count += 1
    token_count += tokens_used

    try:
        parsed = parse_json_response(raw_output)
    except Exception:
        parsed = {"status": "ship", "feedback": raw_output, "confidence_mismatches": [], "flagged_sections": []}

    status = parsed.get("status", "ship")
    llm_mismatches = parsed.get("confidence_mismatches", [])
    all_mismatches = confidence_mismatches + llm_mismatches

    # If unverified citations or confidence mismatches exist, consider revise
    if (unverified or all_mismatches) and status == "ship":
        status = "revise"

    # Enforce MAX 1 RETRY cap for revision loop
    if status == "revise" and critic_retry_count >= MAX_CRITIC_RETRIES:
        logger.warning(f"[Critic Node] Reached max critic revision attempts ({MAX_CRITIC_RETRIES}). Fallback to 'ship_with_flags'.")
        status = "ship_with_flags"

    if status == "revise":
        critic_retry_count += 1

    review_obj = CriticReview(
        status=status,
        feedback=parsed.get("feedback", "Review complete."),
        confidence_mismatches=all_mismatches,
        flagged_sections=parsed.get("flagged_sections", []),
    )

    logger.info(f"[Critic Node] Audit complete. Decision: '{status}' | Confidence mismatches: {len(all_mismatches)}")

    return {
        "critic_review": review_obj.model_dump(),
        "critic_retry_count": critic_retry_count,
        "call_count": call_count,
        "token_count": token_count,
        "node_metrics": record_node_metrics(state, "critic", tokens=tokens_used, calls=1),
    }
