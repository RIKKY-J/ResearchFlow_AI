"""Report Agent Node for ResearchFlow-AI.

Synthesizes publication-grade research report:
1. Assembles Executive Summary, Key Findings (logically ordered), Methodology Comparison,
   Disagreements in the Literature (incorporating cross-subquestion conflicts), Research Gaps, and Future Directions.
2. Report Citation-Integrity Guardrail: Performs set-comparison against state["analysis"] verified paper IDs,
   flagging unverified_citations if any phantom/mismatched citations exist.
3. Visible Confidence Flags: Prominently preserves warnings for low_confidence or insufficient_evidence sub-questions.
"""

import json
import logging
import os
import re
from typing import Dict, Any, List, Set, Tuple

from backend.app.state import ResearchState, record_node_metrics
from backend.app.schemas.report import ResearchReport
from backend.app.services.groq_client import call_json_llm, is_groq_configured, parse_json_response

logger = logging.getLogger("researchflow.report")
logging.basicConfig(level=logging.INFO)

REPORT_MODEL = os.getenv("GROQ_REPORT_MODEL", "llama-3.3-70b-versatile")


def extract_cited_paper_ids(text: str) -> Set[str]:
    """Extract all paper IDs formatted as [arxiv:...] or [s2:...] from text."""
    matches = re.findall(r"\[(arxiv:[^\s\]]+|s2:[^\s\]]+)\]", text, re.IGNORECASE)
    return {m.lower() for m in matches}


def call_report_llm(prompt: str) -> Tuple[str, int]:
    """Invoke Groq API via shared client or return mock report output if API key is not configured."""
    if not is_groq_configured():
        logger.warning("GROQ_API_KEY is not configured or placeholder. Using mock Report synthesizer.")

        # Extract paper IDs present in prompt for realistic citations
        pids = list(dict.fromkeys(re.findall(r"(?:arxiv|s2):[^\s\]'\",]+", prompt)))
        citation_str = f"[{pids[0]}]" if pids else "[arxiv:mock123]"

        mock_json = json.dumps({
            "title": "Comprehensive Academic Synthesis: Architectural Foundations & Empirical Trade-offs",
            "executive_summary": f"This report synthesizes literature findings across technical sub-aspects {citation_str}. Core theoretical mechanisms demonstrate strong convergence.",
            "key_findings": [
                f"1. Theoretical foundations confirm structural scalability {citation_str}.",
                f"2. Empirical benchmarks show trade-offs under high-noise operational conditions.",
                "3. Optimization strategies improve efficiency across evaluated datasets."
            ],
            "methodology_comparison": "Direct comparison between attention-based kernels and traditional transformer blocks highlights key efficiency advantages.",
            "disagreements_in_literature": "Literature exhibits explicit trade-offs regarding computational complexity bounds between exact linear and quadratic formulations.",
            "research_gaps": [
                "Lack of standardized multi-modal benchmark baselines.",
                "Limited long-context evaluation under real-time constraints."
            ],
            "future_directions": [
                "Exploring hybrid linear attention mechanisms.",
                "Developing hardware-aware quantization routines."
            ]
        }, indent=2)

        return mock_json, len(mock_json.split()) * 2

    try:
        return call_json_llm(
            system_prompt="You are a lead academic report writer. Output strictly valid JSON.",
            user_prompt=prompt,
            model=REPORT_MODEL,
            temperature=0.2,
        )
    except Exception as err:
        logger.error(f"Groq API call failed in report node: {err}. Falling back to default mock.")
        mock_json = json.dumps({
            "title": "Academic Synthesis Report",
            "executive_summary": "Synthesized findings across sub-questions.",
            "key_findings": ["1. Key research finding."],
            "methodology_comparison": "Methodology analysis.",
            "disagreements_in_literature": "Literature disagreements.",
            "research_gaps": ["Research gap."],
            "future_directions": ["Future direction."]
        })
        return mock_json, 100


def build_report_prompt(topic: str, analysis_dict: Dict[str, Any], conflicts: List[Dict[str, Any]], critic_feedback: str = None) -> str:
    """Build prompt for generating structured academic research report."""
    analysis_summaries = []
    for subq_id, item in analysis_dict.items():
        status_str = f" [STATUS: {item.get('status')}]" if item.get("status") != "success" else ""
        analysis_summaries.append(
            f"Sub-Question ID: {subq_id}{status_str}\n"
            f"Question: {item.get('question')}\n"
            f"Answer: {item.get('answer')}\n"
            f"Verified Citations: {item.get('citations')}\n"
        )
    analysis_text = "\n---\n".join(analysis_summaries)

    conflicts_text = json.dumps(conflicts, indent=2) if conflicts else "None identified."

    prompt = (
        f"Synthesize a publication-grade academic research report for the research topic: '{topic}'.\n\n"
        f"Analyzed Evidence across Sub-Questions:\n{analysis_text}\n\n"
        f"Identified Cross-Subquestion Disagreements & Conflicts:\n{conflicts_text}\n\n"
        "REPORT STRUCTURE & CITATION RULES:\n"
        "1. Include all required sections: Title, Executive Summary, Key Findings, Methodology Comparison, Disagreements in the Literature, Research Gaps, Future Directions.\n"
        "2. Order Key Findings logically across topic themes (not raw sub-question order).\n"
        "3. Include an explicit 'Disagreements in the Literature' section detailing the identified trade-offs/conflicts.\n"
        "4. DO NOT obscure or bury low-confidence or insufficient-evidence findings—preserve their uncertainty accurately.\n"
        "5. ONLY cite paper IDs explicitly listed in Verified Citations.\n\n"
        "Output strictly valid JSON with this exact schema:\n"
        "{\n"
        '  "title": "<report title>",\n'
        '  "executive_summary": "<executive summary>",\n'
        '  "key_findings": ["<finding 1>", "<finding 2>"],\n'
        '  "methodology_comparison": "<methodology comparison>",\n'
        '  "disagreements_in_literature": "<disagreements section>",\n'
        '  "research_gaps": ["<gap 1>", "<gap 2>"],\n'
        '  "future_directions": ["<direction 1>", "<direction 2>"]\n'
        "}\n"
    )

    if critic_feedback:
        prompt += f"\nATTENTION CRITIC REVISION FEEDBACK:\nThe Critic requested revisions due to: {critic_feedback}\nCorrect these issues strictly in your draft.\n"

    return prompt


def report_node(state: ResearchState) -> Dict[str, Any]:
    """
    Report Agent Node for LangGraph pipeline.
    
    Synthesizes draft research report and executes Report Citation-Integrity Guardrail.
    """
    topic = state.get("topic", "Academic Research Topic")
    analysis_dict = state.get("analysis") or {}
    conflicts = state.get("cross_subq_conflicts") or []
    critic_review = state.get("critic_review") or {}
    call_count = state.get("call_count", 0)
    token_count = state.get("token_count", 0)

    logger.info(f"[Report Node] Generating draft report for topic: '{topic}'...")

    critic_feedback = critic_review.get("feedback") if critic_review.get("status") == "revise" else None

    # 1. Synthesize Report via LLM
    prompt = build_report_prompt(topic, analysis_dict, conflicts, critic_feedback=critic_feedback)
    raw_output, tokens_used = call_report_llm(prompt)

    call_count += 1
    token_count += tokens_used

    try:
        parsed = parse_json_response(raw_output)
    except Exception as e:
        logger.error(f"[Report Node] Failed to parse LLM output: {e}")
        parsed = {
            "title": f"Research Synthesis: {topic}",
            "executive_summary": raw_output,
            "key_findings": ["Key finding synthesized from research."],
            "methodology_comparison": "Methodology comparison.",
            "disagreements_in_literature": "Literature disagreements.",
            "research_gaps": ["Identified research gap."],
            "future_directions": ["Future research direction."]
        }

    # 2. Extract Verified Citations from state["analysis"]
    verified_paper_ids: Set[str] = set()
    confidence_flags: List[str] = []

    for subq_id, item in analysis_dict.items():
        status = item.get("status")
        cits = item.get("citations") or []
        for c in cits:
            verified_paper_ids.add(c.lower())

        if status == "low_confidence":
            confidence_flags.append(f"Sub-question '{subq_id}' findings have LOW CONFIDENCE due to citation guardrail retries.")
        elif status == "insufficient_evidence":
            confidence_flags.append(f"Sub-question '{subq_id}' has INSUFFICIENT EVIDENCE from literature.")

    # 3. Report Citation-Integrity Guardrail (Set comparison)
    report_text_corpus = json.dumps(parsed)
    report_cited_ids = extract_cited_paper_ids(report_text_corpus)
    unverified_citations = list(report_cited_ids - verified_paper_ids)

    if unverified_citations:
        logger.warning(f"[Report Node] Citation-Integrity Guardrail flagged UNVERIFIED citations: {unverified_citations}")
        confidence_flags.append(f"WARNING: Report contains unverified citation(s): {unverified_citations}")

    # Build final verified citations list
    all_report_citations = sorted(list(report_cited_ids.intersection(verified_paper_ids)))

    report_obj = ResearchReport(
        title=parsed.get("title", f"Research Report: {topic}"),
        executive_summary=parsed.get("executive_summary", ""),
        key_findings=parsed.get("key_findings", []),
        methodology_comparison=parsed.get("methodology_comparison", ""),
        disagreements_in_literature=parsed.get("disagreements_in_literature", ""),
        research_gaps=parsed.get("research_gaps", []),
        future_directions=parsed.get("future_directions", []),
        unverified_citations=unverified_citations,
        citations=all_report_citations,
        confidence_flags=confidence_flags,
    )

    logger.info(f"[Report Node] Successfully synthesized report. Unverified citations count: {len(unverified_citations)}")

    return {
        "report": report_obj.model_dump(),
        "call_count": call_count,
        "token_count": token_count,
        "node_metrics": record_node_metrics(state, "report", tokens=tokens_used, calls=1),
    }
