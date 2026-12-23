import logging
import os

import ollama

# Every agent funnels through this client, so logging the prompt + response here
# once gives reasoning visibility for all agents. Emitted at DEBUG
# (the --debug tier); the INFO trace from src/utils/tracing.py is unaffected.
logger = logging.getLogger("paper_assistant.llm")

# Prompts lead with the full paper text, which is identical across agents and
# huge (tens of KB); dumping it whole on every call buries the terminal. We log
# the head + tail so you still see the paper opening *and* the agent-specific
# instruction (which sits at the end of the prompt), with the middle elided.
# Set to 0 to log prompts in full. Responses are always logged whole — they are
# the reasoning you actually want to read.
_MAX_PROMPT_LOG_CHARS = 1600

# All agents share these two models — no agent loads its own. Override them in
# .env (main.py loads it before this module is imported).
TEXT_MODEL = os.getenv("OLLAMA_TEXT_MODEL") or "qwen2.5:3b"
VISION_MODEL = os.getenv("OLLAMA_VISION_MODEL") or "gemma3:4b"

# With no OLLAMA_BASE_URL, the ollama library picks its own default (OLLAMA_HOST
# if set, otherwise localhost:11434).
_client = ollama.Client(host=os.getenv("OLLAMA_BASE_URL") or None)

# Ollama's default num_ctx is 2048 — far too small for a research paper
# (typically 8-15K tokens) plus agent analyses. Without raising this, the
# paper gets silently truncated and downstream agents see only a fragment.
# Qwen2.5:3b supports up to 32K; Gemma3:4b supports far more but the vision
# path only sees a short prompt + one image, so 8K is plenty.
_TEXT_NUM_CTX = 32768
_VISION_NUM_CTX = 8192


def _preview(text: str) -> str:
    """Return text whole, or head + tail with the middle elided if it's long."""
    if _MAX_PROMPT_LOG_CHARS <= 0 or len(text) <= _MAX_PROMPT_LOG_CHARS:
        return text
    head = _MAX_PROMPT_LOG_CHARS // 3
    tail = _MAX_PROMPT_LOG_CHARS - head
    omitted = len(text) - head - tail
    return f"{text[:head]}\n... [{omitted:,} chars omitted] ...\n{text[-tail:]}"


def _log_call(model: str, prompt: str, response: str, image_path: str = None) -> None:
    """Log a model call's prompt and full response at DEBUG. Guarded so the
    preview string is only built when DEBUG output is actually enabled."""
    if not logger.isEnabledFor(logging.DEBUG):
        return
    img = f"\nIMAGE: {image_path}" if image_path else ""
    logger.debug(
        "\n--- %s call ---%s\nPROMPT:\n%s\nRESPONSE (%d chars):\n%s\n--- end ---",
        model, img, _preview(prompt), len(response), response,
    )


def text_call(prompt: str) -> str:
    response = _client.chat(
        model=TEXT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"num_ctx": _TEXT_NUM_CTX},
    )
    content = response.message.content
    _log_call(TEXT_MODEL, prompt, content)
    return content


def image_call(prompt: str, image_path: str) -> str:
    response = _client.chat(
        model=VISION_MODEL,
        messages=[{
            "role": "user",
            "content": prompt,
            "images": [image_path],
        }],
        options={"num_ctx": _VISION_NUM_CTX},
    )
    content = response.message.content
    _log_call(VISION_MODEL, prompt, content, image_path=image_path)
    return content
