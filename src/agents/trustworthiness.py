from src.graph.state import PaperState
from src.llm.client import text_call
from src.utils.tracing import logged_node

_INSTRUCTION = """---
You are a trustworthiness auditor. Five agents have each analysed the research
paper above. Your job is NOT to re-analyse the paper — it is to audit the
quality of those five analyses.

SUMMARY:
{summary}

METHODOLOGY ANALYSIS:
{methodology}

CRITIQUE:
{critique}

FIGURE ANALYSIS:
{figure_analysis}

RELATED WORK:
{related_work}

For each analysis, evaluate:
1. GROUNDING — are its claims traceable to specific content in the paper, or
   are they vague/generic statements that could apply to any paper?
2. CONTRADICTIONS — does it contradict any of the other analyses?
3. CONFIDENCE — rate Low / Medium / High based on how well the claims are
   supported by evidence in the paper text above.

Format your response exactly as:

### SUMMARY
Grounding: <one sentence>
Contradictions: <one sentence or "None">
Confidence: <Low / Medium / High>

### METHODOLOGY
Grounding: <one sentence>
Contradictions: <one sentence or "None">
Confidence: <Low / Medium / High>

### CRITIQUE
Grounding: <one sentence>
Contradictions: <one sentence or "None">
Confidence: <Low / Medium / High>

### FIGURES
Grounding: <one sentence>
Contradictions: <one sentence or "None">
Confidence: <Low / Medium / High>

### RELATED WORK
Grounding: <one sentence>
Contradictions: <one sentence or "None">
Confidence: <Low / Medium / High>

Be concise and specific. Reference the paper when flagging poor grounding."""


@logged_node(
    "TRUSTWORTHINESS",
    "auditing agent outputs for grounding & consistency",
    lambda r: f"{len(r['trust_assessment']):,} chars",
)
def assess_trustworthiness(state: PaperState) -> dict:
    instruction = _INSTRUCTION.format(
        summary=state.get("summary") or "N/A",
        methodology=state.get("methodology") or "N/A",
        critique=state.get("critique") or "N/A",
        figure_analysis=state.get("figure_analysis") or "N/A",
        related_work=state.get("related_work") or "N/A",
    )
    prompt = f"{state['paper_text']}\n\n{instruction}"
    return {"trust_assessment": text_call(prompt)}
