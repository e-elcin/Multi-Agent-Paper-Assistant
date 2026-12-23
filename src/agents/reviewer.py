import logging

from src.graph.state import PaperState
from src.llm.client import text_call
from src.utils.tracing import logged_node

logger = logging.getLogger("paper_assistant")

# Paper text leads the prompt to stay in the shared KV-cache prefix.
_INSTRUCTION_TEMPLATE = """---
You are a senior research reviewer synthesizing multiple analyses of the paper above.
Using the analyses below, produce a well-structured final report.

ANALYSIS PLAN:
{plan}

SUMMARY:
{summary}

METHODOLOGY:
{methodology}

CRITIQUE:
{critique}

FIGURE ANALYSIS:
{figure_analysis}

RELATED WORK (retrieved from arXiv):
{related_work}

Write the final report with these sections:
## Overview
## Methodology
## Results & Figures
## Critical Assessment
## Related Work / How This Fits the Field
## Conclusion

For the Related Work section, write prose only — do NOT output a list of papers or
links; the list of related papers is appended automatically.

Be thorough, accurate, and cite specific details from the paper."""

def _append_sources(report: str, sources: str) -> str:
    """Append the related-paper list just before the Conclusion section.

    Handles both ## and ### heading levels since small LLMs are inconsistent.
    Falls back to end of report if no Conclusion heading is found.
    """
    if not sources:
        return report
    block = f"\n\n**Related papers (arXiv):**\n{sources}\n"
    # Match ## Conclusion or ### Conclusion (LLM heading level varies)
    for heading in ("## Conclusion", "### Conclusion"):
        idx = report.rfind(heading)
        if idx != -1:
            return f"{report[:idx].rstrip()}{block}\n{report[idx:]}"
    # No conclusion heading found — append at end
    return f"{report.rstrip()}{block}"


@logged_node("REVIEWER", "synthesizing final report", lambda r: f"{len(r['final_report']):,} chars")
def review(state: PaperState) -> dict:
    sources = state.get("related_work_sources") or ""
    logger.debug(
        "[REVIEWER    ] related_work_sources: %s",
        f"{len(sources)} chars, first 120: {sources[:120]!r}" if sources else "EMPTY — arXiv sources missing"
    )
    instruction = _INSTRUCTION_TEMPLATE.format(
        plan=state.get("plan") or "N/A",
        summary=state.get("summary") or "N/A",
        methodology=state.get("methodology") or "N/A",
        critique=state.get("critique") or "N/A",
        figure_analysis=state.get("figure_analysis") or "N/A",
        related_work=state.get("related_work") or "N/A",
    )
    prompt = f"{state['paper_text']}\n\n{instruction}"
    report = text_call(prompt)
    report = _append_sources(report, sources)
    return {"final_report": report}
