from src.graph.state import PaperState
from src.llm.client import text_call
from src.utils.tracing import logged_node

# Paper text leads every prompt so the shared prefix is KV-cache-eligible across agents.
_INSTRUCTION = """---
You are a research analysis planner. Based on the paper above, produce a brief analysis plan:
- Which aspects of the paper are most important to summarize
- Which methodological details deserve close attention
- Which claims or design choices warrant critical scrutiny
- Whether the figures are central or supplementary to the argument

Keep your plan to 4-6 bullet points."""


@logged_node("PLANNER", "drafting analysis plan", lambda r: f"{len(r['plan']):,} chars")
def plan(state: PaperState) -> dict:
    prompt = f"{state['paper_text']}\n\n{_INSTRUCTION}"
    return {"plan": text_call(prompt)}
