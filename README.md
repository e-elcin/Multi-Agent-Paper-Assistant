# Multi-Agent Paper Assistant

Turn a research paper PDF into a Markdown reading report. Seven agents coordinated by LangGraph analyze the paper’s claims, methods, and figures, then put the results in context with related work from arXiv.

The report includes an overview, a methods review, an interpretation of the figures, a critique, related work, and a conclusion. When the search finds papers, the assistant appends their titles and links directly from arXiv metadata so the model does not have to reconstruct citations.

## Quick start

Use Python 3.12 and a running [Ollama](https://ollama.com/) server. Start the Ollama app or run `ollama serve` in a separate terminal.

```bash
git clone https://github.com/e-elcin/Multi-Agent-Paper-Assistant.git
cd Multi-Agent-Paper-Assistant
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
ollama pull qwen2.5:3b
ollama pull gemma3:4b
```

On Windows, create the environment with `py -3.12 -m venv .venv` and activate it in PowerShell with `.\.venv\Scripts\Activate.ps1`.

Run the assistant from the repository root with a PDF you have permission to process. For example, to analyze [ReFT: Reasoning with Reinforced Fine-Tuning](https://arxiv.org/abs/2401.08967) on macOS or Linux, run

```bash
mkdir -p data/input_papers/ReasoningPapers
curl -fL https://arxiv.org/pdf/2401.08967 -o data/input_papers/ReasoningPapers/ReFT.pdf
python main.py data/input_papers/ReasoningPapers/ReFT.pdf --verbose
```

For your own paper, use `python main.py "path/to/paper.pdf"`. The PDF should have selectable text. The extractor does not perform OCR.

**Save the results you want to keep.** Each run overwrites `outputs/report.md` and clears old images from `data/extracted_figures/` before saving new ones.

## How the agents work together

| Stage | What happens |
| --- | --- |
| Extract and plan | PyMuPDF extracts the text and locates figures by their captions. The planner identifies claims and methods worth examining. |
| Analyze in parallel | Four agents summarize the paper, examine its methodology, critique its claims, and interpret up to 20 extracted images. |
| Find related work | The related work agent uses the summary to search arXiv, ranks candidates by relevance, and selects up to five papers. If the search fails, the rest of the analysis can still run. |
| Write the report | The reviewer combines the analyses into a Markdown report. The reference list is inserted programmatically. |

The agents share one Ollama server. Text tasks use `qwen2.5:3b` and figure analysis uses `gemma3:4b`. The model names and context lengths are set in [the Ollama client](src/llm/client.py).

[Workflow graph](src/graph/graph.py) · [Architecture diagram](docs/architecture.png) · [Agent prompts](src/agents)

### Comparing two execution strategies

On `main`, the related work search waits for the summary. This creates a longer path to the reviewer, which can cause the reviewer to run twice. The [fast-pipeline branch](https://github.com/e-elcin/Multi-Agent-Paper-Assistant/tree/fast-pipeline) starts the search from the paper text alongside the four other analyses. It also limits the planner to the first 3,000 characters. Use `--verbose` to compare agent timings and reviewer calls on the same paper.

## Data handling and limitations

- Inference runs locally by default. The related work agent sends a search query to arXiv that may include the paper title. Use public papers if the title or topic is sensitive.
- `--verbose` shows agent progress and elapsed time. `--debug` also prints prompt excerpts and full model responses, which can include paper text.
- Caption detection can miss figures, and models can misread plots. Verify important claims against the original PDF and check the relevance of retrieved papers.

## Tests

```bash
python -m pytest -q
```

The tests cover graph connections, PDF extraction, model calls, arXiv retrieval, report assembly, and tracing. Model and network calls are mocked. Four extraction tests use the ReFT PDF at the path in the quick start and skip automatically if it is absent.
