# Multi-Agent Paper Assistant

A multi-agent pipeline for extracting, analyzing, and summarizing academic papers using local LLMs via Ollama.

## Setup for Windows

```bash
pip install -r requirements.txt
cp .env.example .env
```

## Setup for Mac

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

## Usage

Place your PDF in `data/input_papers/`, then run:

for Windows:

```bash
python main.py data\input_papers\ReasoningPapers\ReFT.pdf --verbose
```

for Mac:

```bash
python main.py data/input_papers/hallucination_papers/paperFarSight.pdf --verbose
```

The final report will be written to `outputs/`.
