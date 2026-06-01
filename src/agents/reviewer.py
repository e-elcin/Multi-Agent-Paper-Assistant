from src.graph.state import PaperState
from src.llm.client import text_call
from src.utils.tracing import logged_node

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

_RELATED_HEADING = "## Related Work / How This Fits the Field"
_CONCLUSION_HEADING = "## Conclusion"


def _append_sources(report: str, sources: str) -> str:
    """Append the related-paper list at the end of the Related Work section.

    Inserted just before the Conclusion heading (Related Work precedes it in our
    layout); if that heading is missing, fall back to the end of the report.
    """
    if not sources:
        return report
    block = f"\n\n**Related papers (arXiv):**\n{sources}\n"
    idx = report.rfind(_CONCLUSION_HEADING)
    if idx != -1:
        return f"{report[:idx].rstrip()}{block}\n{report[idx:]}"
    return f"{report.rstrip()}{block}"


@logged_node("REVIEWER", "synthesizing final report", lambda r: f"{len(r['final_report']):,} chars")
def review(state: PaperState) -> dict:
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
    report = _append_sources(report, state.get("related_work_sources") or "")
    return {"final_report": report}
