from src.graph.state import PaperState
from src.llm.client import text_call
from src.utils.tracing import logged_node

_INSTRUCTION = """---
You are a methodology analyst. Based on the paper above, produce a structured breakdown of:
1. Dataset(s) used — size, source, splits
2. Model architecture or algorithmic design
3. Training procedure, hyperparameters, and compute requirements
4. Evaluation metrics and baselines compared against
5. Any ablations or sensitivity analyses performed

Be precise and technical."""


@logged_node("METHODOLOGY", "breaking down methodology", lambda r: f"{len(r['methodology']):,} chars")
def analyze_methodology(state: PaperState) -> dict:
    prompt = f"{state['paper_text']}\n\n{_INSTRUCTION}"
    return {"methodology": text_call(prompt)}
