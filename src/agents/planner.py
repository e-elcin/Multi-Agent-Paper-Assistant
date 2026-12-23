from src.graph.state import PaperState
from src.llm.client import text_call
from src.utils.tracing import logged_node

# The planner only needs the abstract + introduction to draft a plan —
# sending the full paper (63K chars) for 4-6 bullet points wastes ~80s.
# The first 3000 chars reliably covers title, abstract, and introduction.
_HEAD_CHARS = 3000

_INSTRUCTION = """---
You are a research analysis planner. Based on the paper excerpt above, produce a brief analysis plan:
- Which aspects of the paper are most important to summarize
- Which methodological details deserve close attention
- Which claims or design choices warrant critical scrutiny
- Whether the figures are central or supplementary to the argument

Keep your plan to 4-6 bullet points."""


@logged_node("PLANNER", "drafting analysis plan", lambda r: f"{len(r['plan']):,} chars")
def plan(state: PaperState) -> dict:
    excerpt = state["paper_text"][:_HEAD_CHARS]
    prompt = f"{excerpt}\n\n{_INSTRUCTION}"
    return {"plan": text_call(prompt)}
