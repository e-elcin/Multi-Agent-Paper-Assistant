from src.graph.state import PaperState
from src.llm.client import text_call
from src.utils.tracing import logged_node

_INSTRUCTION = """---
You are a critical reviewer. Based on the paper above, identify:
1. Limitations the authors acknowledge vs. limitations they overlook
2. Potential weaknesses in the experimental design or evaluation
3. Claims that seem overstated given the evidence provided
4. Missing baselines, datasets, or ablations that would strengthen the work
5. Any reproducibility concerns

Be fair but rigorous. Ground every criticism in the paper's actual content."""


@logged_node("CRITIC", "identifying limitations & weaknesses", lambda r: f"{len(r['critique']):,} chars")
def critique(state: PaperState) -> dict:
    prompt = f"{state['paper_text']}\n\n{_INSTRUCTION}"
    return {"critique": text_call(prompt)}
