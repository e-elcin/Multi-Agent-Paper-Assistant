# Multi-Agent Paper Assistant

A multi-agent pipeline for extracting, analyzing, and summarizing academic papers using local LLMs via Ollama.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
```

## Usage

Place your PDF in `data/input_papers/`, then run:

```bash
python main.py
```

The final report will be written to `outputs/`.
